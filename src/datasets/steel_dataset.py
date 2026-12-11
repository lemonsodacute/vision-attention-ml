"""PyTorch Dataset with RAM + atomic disk caching and standardized DataLoader builder."""

from __future__ import annotations

import hashlib
import os
import random
import tempfile
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, default_collate

from src.datasets.transforms import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    IMAGE_SIZE,
    VALID_INPUT_MODES,
    apply_input_mode,
    compute_channel_stats,
    load_grayscale_image,
    resolve_manifest_filepath,
)

_TRAIN_MANIFEST_MAP: dict[tuple[bool, bool], str] = {
    (True, True): "train_aug.csv",
    (True, False): "train_raw.csv",
    (False, True): "train_neu_aug.csv",
    (False, False): "train_neu_raw.csv",
}

_OPTIONAL_SPLITS: tuple[tuple[str, str], ...] = (
    ("val", "val.csv"),
    ("test_neu_clean", "test_neu_clean.csv"),
    ("test_enriched", "test_enriched.csv"),
    ("test_blur", "test_blur.csv"),
    ("test_glare", "test_glare.csv"),
)


def _parse_label(raw_label: Any) -> int:
    """Convert manifest label string or integer into a valid class index in [0, 5]."""
    if isinstance(raw_label, (int, np.integer)):
        idx = int(raw_label)
        if 0 <= idx < len(CLASS_NAMES):
            return idx
        raise ValueError(f"Label index out of range [0, {len(CLASS_NAMES) - 1}]: {idx}")

    text = str(raw_label).strip()
    if text in CLASS_TO_IDX:
        return CLASS_TO_IDX[text]

    if text.isdigit():
        idx = int(text)
        if 0 <= idx < len(CLASS_NAMES):
            return idx

    raise ValueError(f"Unknown defect label {raw_label!r}; expected one of {CLASS_NAMES}.")


def _validate_norm_stats(norm_stats: dict[str, Any]) -> dict[str, list[float]]:
    """Validate and coerce norm_stats into 3-element float lists for mean and std."""
    if not isinstance(norm_stats, dict) or "mean" not in norm_stats or "std" not in norm_stats:
        raise ValueError("norm_stats must be a dict containing 'mean' and 'std' keys.")
    mean = [float(x) for x in norm_stats["mean"]]
    std = [float(x) for x in norm_stats["std"]]
    if len(mean) != 3 or len(std) != 3:
        raise ValueError(
            f"norm_stats mean and std must each have length 3, got ({len(mean)}, {len(std)})."
        )
    return {"mean": mean, "std": std}


def _seed_worker(worker_id: int) -> None:
    """Seed NumPy and Python RNGs deterministically for multi-worker DataLoaders."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _resolve_split_csv_path(manifest_path: Path, split_key: str, filename: str) -> Path:
    """Locate split CSV in manifest_dir, with repo-convention fallback to data/stress_test."""
    direct = manifest_path / filename
    if direct.is_file():
        return direct

    resolved = manifest_path.resolve()
    if (
        split_key in ("test_blur", "test_glare")
        and resolved.name == "manifests"
        and resolved.parent.name == "processed"
    ):
        stress_candidate = resolved.parent.parent / "stress_test" / filename
        if stress_candidate.is_file():
            return stress_candidate

    return direct


_DEFAULT_CACHE_DIR = Path(tempfile.gettempdir()) / "steel_3ch_cache"
_DISK_CACHE_MIN_ITEMS = 100


def _resolve_cache_dir() -> Path:
    """Resolve the disk cache directory from STEEL_CACHE_DIR or system temp on C:."""
    override = os.environ.get("STEEL_CACHE_DIR", "").strip()
    if override:
        return Path(override)
    return _DEFAULT_CACHE_DIR


def _compute_cache_key(filepaths: Sequence[Path], input_mode: str) -> str:
    """Compute a deterministic SHA256 digest from resolved filepaths and input_mode."""
    digest = hashlib.sha256()
    digest.update(f"{input_mode}\n".encode("utf-8"))
    for fp in filepaths:
        digest.update(f"{fp.resolve().as_posix()}\n".encode("utf-8"))
    return digest.hexdigest()


def _load_cached_array(
    cache_path: Path,
    expected_shape: tuple[int, int, int, int],
) -> np.ndarray | None:
    """Load and validate a cached uint8 array from disk, returning None on miss/corruption."""
    if not cache_path.is_file():
        return None
    try:
        arr = np.load(cache_path, allow_pickle=False)
    except (OSError, ValueError, EOFError):
        return None
    if not isinstance(arr, np.ndarray) or arr.shape != expected_shape or arr.dtype != np.uint8:
        return None
    return arr


def _save_cached_array_atomic(cache_path: Path, array: np.ndarray) -> None:
    """Atomically persist array via unique .tmp.npy + os.replace to prevent torn reads."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(
        f"{cache_path.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.npy"
    )
    try:
        with tmp_path.open("wb") as handle:
            np.save(handle, array, allow_pickle=False)
        os.replace(tmp_path, cache_path)
    except PermissionError:
        if not cache_path.is_file():
            raise
    finally:
        tmp_path.unlink(missing_ok=True)


def _build_cached_images(filepaths: Sequence[Path], input_mode: str) -> np.ndarray:
    """Build or atomically load (N, H, W, 3) uint8 images for RAM caching."""
    expected_shape = (len(filepaths), IMAGE_SIZE, IMAGE_SIZE, 3)
    cache_path: Path | None = None
    if len(filepaths) >= _DISK_CACHE_MIN_ITEMS:
        cache_dir = _resolve_cache_dir()
        cache_key = _compute_cache_key(filepaths, input_mode)
        cache_path = cache_dir / f"{cache_key}.npy"
        cached = _load_cached_array(cache_path, expected_shape)
        if cached is not None:
            return cached

    buffer = np.empty(expected_shape, dtype=np.uint8)
    for idx, img_path in enumerate(filepaths):
        gray = load_grayscale_image(img_path, target_size=IMAGE_SIZE)
        buffer[idx] = apply_input_mode(gray, input_mode=input_mode)

    if cache_path is not None:
        _save_cached_array_atomic(cache_path, buffer)
    return buffer


class SteelDefectDataset(Dataset):
    """Dataset loading steel surface manifests with deterministic RAM caching of 3-ch uint8 arrays."""

    def __init__(
        self,
        manifest: str | Path | pd.DataFrame,
        input_mode: str = "fusion_3ch",
        norm_mean: Sequence[float] | None = None,
        norm_std: Sequence[float] | None = None,
        cache_in_ram: bool = True,
        root_dir: str | Path | None = None,
    ) -> None:
        if input_mode not in VALID_INPUT_MODES:
            raise ValueError(
                f"Unsupported input_mode {input_mode!r}. Expected one of {VALID_INPUT_MODES}."
            )

        manifest_dir: Path | None = None
        if isinstance(manifest, (str, Path)):
            csv_path = Path(manifest)
            if not csv_path.is_file():
                raise FileNotFoundError(f"Manifest CSV not found: {csv_path}")
            manifest_dir = csv_path.parent
            df = pd.read_csv(csv_path)
        elif isinstance(manifest, pd.DataFrame):
            df = manifest.copy()
        else:
            raise TypeError(
                f"manifest must be a CSV path or pandas.DataFrame, got {type(manifest).__name__}."
            )

        if df.empty:
            raise ValueError("Manifest contains zero rows.")
        if "filepath" not in df.columns or "label" not in df.columns:
            raise ValueError(
                f"Manifest must contain 'filepath' and 'label' columns; got {list(df.columns)}."
            )

        self.input_mode: str = input_mode
        self.cache_in_ram: bool = cache_in_ram
        self.filepaths: list[Path] = [
            resolve_manifest_filepath(fp, manifest_dir=manifest_dir, root_dir=root_dir)
            for fp in df["filepath"].tolist()
        ]
        self.labels: list[int] = [_parse_label(val) for val in df["label"].tolist()]
        self.origin_ids: list[str] = (
            df["origin_id"].astype(str).tolist()
            if "origin_id" in df.columns
            else [str(i) for i in range(len(df))]
        )
        self.sources: list[str] = (
            df["source"].astype(str).tolist()
            if "source" in df.columns
            else ["unknown"] * len(df)
        )

        self._mean_tensor: torch.Tensor | None = None
        self._std_tensor: torch.Tensor | None = None
        self.set_norm_stats(norm_mean, norm_std)

        self.cached_images: np.ndarray | None = None
        if self.cache_in_ram:
            self.cached_images = _build_cached_images(self.filepaths, self.input_mode)

    def set_norm_stats(
        self,
        norm_mean: Sequence[float] | None,
        norm_std: Sequence[float] | None,
    ) -> None:
        """Set or update per-channel [0, 1] normalization tensors for __getitem__."""
        if norm_mean is None and norm_std is None:
            self._mean_tensor = None
            self._std_tensor = None
            return
        if norm_mean is None or norm_std is None:
            raise ValueError("Both norm_mean and norm_std must be provided together.")
        if len(norm_mean) != 3 or len(norm_std) != 3:
            raise ValueError("norm_mean and norm_std must each contain exactly 3 values.")

        self._mean_tensor = torch.tensor(
            [float(m) for m in norm_mean], dtype=torch.float32
        ).view(3, 1, 1)
        # Guard near-zero std (e.g. synthetic constant test inputs) to avoid NaN/Inf tensors.
        safe_std = [float(s) if float(s) > 1e-6 else 1.0 for s in norm_std]
        self._std_tensor = torch.tensor(safe_std, dtype=torch.float32).view(3, 1, 1)

    def _normalize_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        """Apply channel-wise [0, 1] standardization while enforcing strict contiguous layout."""
        if self._mean_tensor is not None and self._std_tensor is not None:
            tensor = (tensor - self._mean_tensor) / self._std_tensor
        return tensor.contiguous()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        if self.cached_images is not None:
            img_3ch = self.cached_images[idx]
        else:
            gray = load_grayscale_image(self.filepaths[idx], target_size=IMAGE_SIZE)
            img_3ch = apply_input_mode(gray, input_mode=self.input_mode)

        tensor = (
            torch.from_numpy(img_3ch)
            .permute(2, 0, 1)
            .to(dtype=torch.float32, memory_format=torch.contiguous_format)
            .div_(255.0)
        )
        tensor = self._normalize_tensor(tensor)
        return tensor, self.labels[idx]

    def __getitems__(
        self, indices: Sequence[int]
    ) -> tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, int]]:
        """Vectorized batch fetch from RAM cache, falling back to per-item loading if uncached."""
        idx_list = list(indices)
        if self.cached_images is None:
            return [self[i] for i in idx_list]

        batch_np = self.cached_images[idx_list]
        tensor = (
            torch.from_numpy(batch_np)
            .permute(0, 3, 1, 2)
            .to(dtype=torch.float32, memory_format=torch.contiguous_format)
            .div_(255.0)
        )
        tensor = self._normalize_tensor(tensor)
        labels = torch.tensor([self.labels[i] for i in idx_list], dtype=torch.long)
        return tensor, labels


def _batch_collate(
    batch: tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, int]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pass through pre-batched __getitems__ tensors or collate uncached sample lists."""
    if (
        isinstance(batch, tuple)
        and len(batch) == 2
        and torch.is_tensor(batch[0])
        and torch.is_tensor(batch[1])
    ):
        return batch
    collated = default_collate(batch)
    return collated[0], collated[1]


def _make_dataloader(
    dataset: SteelDefectDataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    drop_last: bool,
    seed: int,
) -> DataLoader:
    """Create a DataLoader with deterministic seeding, batch collation, and device pinning."""
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=_batch_collate,
        pin_memory=torch.cuda.is_available(),
        drop_last=drop_last,
        generator=generator,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
    )


def build_dataloaders(
    manifest_dir: str,
    batch_size: int = 32,
    num_workers: int = 0,
    input_mode: str = "fusion_3ch",
    use_enriched_train: bool = True,
    use_offline_aug: bool = True,
    seed: int = 42,
    norm_stats: dict | None = None,
    cache_in_ram: bool = True,
) -> tuple[dict[str, DataLoader], dict[str, list[float]]]:
    """Build split DataLoaders and Train-only normalization statistics from manifest CSVs."""
    if input_mode not in VALID_INPUT_MODES:
        raise ValueError(
            f"Unsupported input_mode {input_mode!r}. Expected one of {VALID_INPUT_MODES}."
        )

    manifest_path = Path(manifest_dir)
    if not manifest_path.is_dir():
        raise FileNotFoundError(f"Manifest directory does not exist: {manifest_path}")

    loaders: dict[str, DataLoader] = {}
    train_csv_name = _TRAIN_MANIFEST_MAP[(bool(use_enriched_train), bool(use_offline_aug))]
    train_csv_path = manifest_path / train_csv_name

    if norm_stats is None:
        if not train_csv_path.is_file():
            raise FileNotFoundError(
                f"Required training manifest not found for norm_stats computation: {train_csv_path}"
            )
        train_ds = SteelDefectDataset(
            train_csv_path,
            input_mode=input_mode,
            cache_in_ram=cache_in_ram,
        )
        resolved_stats = compute_channel_stats(
            train_ds.cached_images if cache_in_ram else train_ds.filepaths,
            input_mode=input_mode,
            already_transformed=cache_in_ram,
        )
        train_ds.set_norm_stats(resolved_stats["mean"], resolved_stats["std"])
        # Drop trailing size-1 batch only when dataset exceeds batch_size to keep BatchNorm stable.
        drop_last = len(train_ds) > batch_size and (len(train_ds) % batch_size == 1)
        loaders["train"] = _make_dataloader(
            train_ds,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=True,
            drop_last=drop_last,
            seed=seed,
        )
    else:
        resolved_stats = _validate_norm_stats(norm_stats)
        if train_csv_path.is_file():
            train_ds = SteelDefectDataset(
                train_csv_path,
                input_mode=input_mode,
                norm_mean=resolved_stats["mean"],
                norm_std=resolved_stats["std"],
                cache_in_ram=cache_in_ram,
            )
            drop_last = len(train_ds) > batch_size and (len(train_ds) % batch_size == 1)
            loaders["train"] = _make_dataloader(
                train_ds,
                batch_size=batch_size,
                num_workers=num_workers,
                shuffle=True,
                drop_last=drop_last,
                seed=seed,
            )

    for split_key, csv_filename in _OPTIONAL_SPLITS:
        split_path = _resolve_split_csv_path(manifest_path, split_key, csv_filename)
        if not split_path.is_file():
            continue
        split_ds = SteelDefectDataset(
            split_path,
            input_mode=input_mode,
            norm_mean=resolved_stats["mean"],
            norm_std=resolved_stats["std"],
            cache_in_ram=cache_in_ram,
        )
        loaders[split_key] = _make_dataloader(
            split_ds,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
            drop_last=False,
            seed=seed,
        )

    return loaders, resolved_stats
