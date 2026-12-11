"""Standardized PyTorch training engine for fair multi-model comparison."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from src.datasets.steel_dataset import _TRAIN_MANIFEST_MAP, build_dataloaders
from src.datasets.transforms import CLASS_NAMES, IMAGE_SIZE
from src.models.factory import build_model


_RESUME_SCHEMA_VERSION = 1
_RESUME_CHECKPOINT_TYPE = "vision-attention-ml-training-state"
_HISTORY_KEYS = ("train_loss", "val_loss", "train_acc", "val_acc", "val_f1", "lrs")
_BEST_CHECKPOINT_KEYS = {
    "model_name", "model_kwargs", "input_mode", "norm_mean", "norm_std",
    "class_names", "seed", "best_epoch", "val_macro_f1", "model_state_dict",
}


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    """Replace a checkpoint only after its temporary file is fully written."""
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as handle:
            temporary_path = Path(handle.name)
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _atomic_json_save(payload: dict[str, Any], path: Path) -> None:
    """Write history atomically so an interrupted write preserves the previous epoch."""
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _clone_tensors_to_cpu(value: Any) -> Any:
    """Snapshot tensor state without retaining aliases to live CPU model weights."""
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _clone_tensors_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone_tensors_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_tensors_to_cpu(item) for item in value)
    return value


def _manifest_hashes(manifest_dir: str, use_enriched_train: bool, use_offline_aug: bool) -> dict[str, str]:
    """Identify the exact training and validation CSVs without binding to their directory."""
    train_name = _TRAIN_MANIFEST_MAP[(use_enriched_train, use_offline_aug)]
    hashes: dict[str, str] = {}
    for filename in (train_name, "val.csv"):
        path = Path(manifest_dir) / filename
        if not path.is_file():
            raise FileNotFoundError(f"Resumable training requires manifest: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        hashes[filename] = digest.hexdigest()
    return hashes


def _capture_rng_state() -> dict[str, Any]:
    """Encode RNGs using only tensors and primitive values supported by weights_only=True."""
    numpy_state = np.random.get_state()
    return {
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": [state.cpu().clone() for state in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available() else [],
        "python": random.getstate(),
        "numpy": {
            "algorithm": str(numpy_state[0]),
            "keys": numpy_state[1].tolist(),
            "position": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
    }


def _restore_rng_state(state: dict[str, Any]) -> None:
    """Restore CPU RNGs and CUDA RNGs when the saved device states are compatible."""
    torch.set_rng_state(state["torch_cpu"].cpu())
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((
        numpy_state["algorithm"],
        np.asarray(numpy_state["keys"], dtype=np.uint32),
        int(numpy_state["position"]),
        int(numpy_state["has_gauss"]),
        float(numpy_state["cached_gaussian"]),
    ))
    saved_cuda = state["torch_cuda"]
    if torch.cuda.is_available() and len(saved_cuda) == torch.cuda.device_count():
        current_cuda = torch.cuda.get_rng_state_all()
        if all(saved.shape == current.shape for saved, current in zip(saved_cuda, current_cuda)):
            torch.cuda.set_rng_state_all(saved_cuda)


def _load_resume_checkpoint(path: Path, target_epochs: int) -> dict[str, Any]:
    """Read this trainer's versioned last checkpoint without unsafe pickle fallback."""
    if not path.is_file():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or (
        checkpoint.get("schema_version") != _RESUME_SCHEMA_VERSION
        or checkpoint.get("checkpoint_type") != _RESUME_CHECKPOINT_TYPE
    ):
        raise ValueError("Resume requires a version-1 *_last.pth training checkpoint, not a *_best.pth file.")

    required = {
        "protocol_signature", "epoch", "model_state_dict", "optimizer_state_dict",
        "scheduler_state_dict", "scaler_state_dict", "history", "best_checkpoint",
        "best_val_macro_f1", "best_val_loss", "best_val_acc", "best_epoch",
        "epochs_without_improve", "rng_state", "train_loader_generator_state",
    }
    missing = required.difference(checkpoint)
    if missing:
        raise ValueError(f"Resume checkpoint is missing fields: {sorted(missing)}")
    epoch = checkpoint["epoch"]
    if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 1:
        raise ValueError("Resume checkpoint epoch must be a positive completed-epoch count.")
    if epoch > target_epochs:
        raise ValueError(f"Resume checkpoint has completed {epoch} epochs, exceeding target {target_epochs}.")
    history = checkpoint["history"]
    if not isinstance(history, dict) or set(history) != set(_HISTORY_KEYS) or any(
        not isinstance(history[key], list) or len(history[key]) != epoch for key in _HISTORY_KEYS
    ):
        raise ValueError("Resume history must contain one value per completed epoch in every series.")
    best = checkpoint["best_checkpoint"]
    best_epoch = checkpoint["best_epoch"]
    if not isinstance(best, dict) or set(best) != _BEST_CHECKPOINT_KEYS:
        raise ValueError("Resume checkpoint does not contain a valid embedded best checkpoint.")
    if not isinstance(best_epoch, int) or not 1 <= best_epoch <= epoch or best["best_epoch"] != best_epoch:
        raise ValueError("Resume best_epoch is inconsistent with the completed training history.")
    if checkpoint["epochs_without_improve"] != epoch - best_epoch:
        raise ValueError("Resume early-stopping counter is inconsistent with best_epoch.")
    return checkpoint


def seed_everything(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch CPU/CUDA backends."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs: int,
    warmup_epochs: int,
    learning_rate: float,
    eta_min: float,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Create linear warmup + cosine annealing LR scheduler without SequentialLR warnings."""
    min_ratio = eta_min / learning_rate if learning_rate > 0 else 0.0
    cosine_steps = max(1, epochs - warmup_epochs)

    def _lr_lambda(epoch_idx: int) -> float:
        if warmup_epochs > 0 and epoch_idx < warmup_epochs:
            return float(epoch_idx + 1) / float(warmup_epochs)
        if epochs <= warmup_epochs:
            return 1.0
        progress = min(max(float(epoch_idx - warmup_epochs) / float(cosine_steps), 0.0), 1.0)
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine_decay

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _resolve_model_kwargs(model_name: str, config: dict[str, Any]) -> dict[str, Any]:
    """Build explicit model_kwargs matching Contract 4.3 for checkpoint reproducibility."""
    num_classes = int(config.get("num_classes", len(CLASS_NAMES)))
    width_mult = float(config.get("width_mult", 1.0))
    dropout = float(config.get("dropout", 0.2))

    if model_name == "ca_ms_mobilenetv2":
        raw_ca_stages = config.get("ca_stages")
        ca_stages = [int(s) for s in raw_ca_stages] if raw_ca_stages is not None else [4, 5, 6]
        raw_ms = config.get("use_multiscale")
        use_multiscale = True if raw_ms is None else bool(raw_ms)
        raw_ca = config.get("use_ca")
        use_ca = True if raw_ca is None else bool(raw_ca)
    else:
        ca_stages = []
        use_multiscale = False
        use_ca = False

    return {
        "num_classes": num_classes,
        "width_mult": width_mult,
        "dropout": dropout,
        "ca_stages": ca_stages,
        "use_multiscale": use_multiscale,
        "use_ca": use_ca,
    }


def _train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    cuda_avail: bool,
    grad_clip_norm: float,
) -> tuple[float, float, bool]:
    """Run one training epoch with AMP autocast, grad clipping, and step tracking."""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    stepped_in_epoch = False

    for images, targets in loader:
        images = images.to(device, non_blocking=cuda_avail)
        targets = targets.to(device, non_blocking=cuda_avail)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=cuda_avail):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        if grad_clip_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scale_before = float(scaler.get_scale())
        scaler.step(optimizer)
        scaler.update()
        # GradScaler lowers its scale when overflow skips optimizer.step(). CPU
        # steps always run; optimizer._step_count is not a supported PyTorch API.
        if not cuda_avail or float(scaler.get_scale()) >= scale_before:
            stepped_in_epoch = True

        batch_size = images.size(0)
        total_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=1)
        total_correct += int((preds == targets).sum().item())
        total_samples += batch_size

    return total_loss / total_samples, total_correct / total_samples, stepped_in_epoch


@torch.no_grad()
def _evaluate_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    cuda_avail: bool,
) -> tuple[float, float, float]:
    """Evaluate one epoch on validation split returning (loss, accuracy, macro_f1)."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=cuda_avail)
        targets = targets.to(device, non_blocking=cuda_avail)

        with torch.amp.autocast("cuda", enabled=cuda_avail):
            logits = model(images)
            loss = criterion(logits, targets)

        batch_size = images.size(0)
        total_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=1)
        total_correct += int((preds == targets).sum().item())
        total_samples += batch_size

        all_preds.append(preds.cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return total_loss / total_samples, total_correct / total_samples, macro_f1


def run_experiment(
    model_name: str,
    seed: int,
    config: dict[str, Any],
    save_dir: str,
) -> dict[str, Any]:
    """Train from scratch or resume the same protocol from an epoch-boundary checkpoint."""
    if "manifest_dir" not in config or not config["manifest_dir"]:
        raise ValueError("config['manifest_dir'] is required and cannot be empty.")

    epochs = int(config.get("epochs", 80))
    if epochs <= 0:
        raise ValueError(f"epochs must be positive, got {epochs}")

    seed_everything(int(seed))

    manifest_dir = str(config["manifest_dir"])
    batch_size = int(config.get("batch_size", 32))
    num_workers = int(config.get("num_workers", 0))
    learning_rate = float(config.get("learning_rate", 1e-3))
    weight_decay = float(config.get("weight_decay", 1e-4))
    warmup_epochs = int(config.get("warmup_epochs", 5))
    eta_min = float(config.get("eta_min", 1e-5))
    label_smoothing = float(config.get("label_smoothing", 0.05))
    raw_patience = config.get("early_stopping_patience", 15)
    early_stopping_patience = 0 if raw_patience is None else int(raw_patience)
    grad_clip_norm = float(config.get("grad_clip_norm", 2.0))
    input_mode = str(config.get("input_mode", "fusion_3ch"))
    use_enriched_train = bool(config.get("use_enriched_train", True))
    use_offline_aug = bool(config.get("use_offline_aug", True))
    checkpoint_tag = config.get("checkpoint_tag")
    checkpoint_every_epoch = bool(config.get("checkpoint_every_epoch", False))
    verbose = bool(config.get("verbose", False))
    raw_resume_path = config.get("resume_path")
    if raw_resume_path is not None and not isinstance(raw_resume_path, (str, Path)):
        raise ValueError("config['resume_path'] must be a checkpoint path string.")
    resume_path = Path(raw_resume_path).expanduser() if raw_resume_path else None
    resume_checkpoint = _load_resume_checkpoint(resume_path, epochs) if resume_path is not None else None
    model_kwargs = _resolve_model_kwargs(model_name, config)

    manifest_hashes = None
    if checkpoint_every_epoch or resume_checkpoint is not None:
        manifest_hashes = _manifest_hashes(manifest_dir, use_enriched_train, use_offline_aug)

    loaders, norm_stats = build_dataloaders(
        manifest_dir=manifest_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        input_mode=input_mode,
        use_enriched_train=use_enriched_train,
        use_offline_aug=use_offline_aug,
        seed=int(seed),
    )
    if "train" not in loaders or len(loaders["train"]) == 0:
        raise ValueError("Training DataLoader 'train' is missing or empty.")
    if "val" not in loaders or len(loaders["val"]) == 0:
        raise ValueError("Validation DataLoader 'val' is missing or empty.")

    protocol_signature = {
        "model_name": model_name,
        "seed": int(seed),
        "model_kwargs": model_kwargs,
        "training": {
            "epochs": epochs,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "warmup_epochs": warmup_epochs,
            "eta_min": eta_min,
            "label_smoothing": label_smoothing,
            "early_stopping_patience": early_stopping_patience,
            "grad_clip_norm": grad_clip_norm,
            "input_mode": input_mode,
            "use_enriched_train": use_enriched_train,
            "use_offline_aug": use_offline_aug,
            "train_drop_last": bool(loaders["train"].drop_last),
        },
        "manifest_hashes": manifest_hashes,
        "norm_stats": {
            "mean": [float(value) for value in norm_stats["mean"]],
            "std": [float(value) for value in norm_stats["std"]],
        },
        "class_names": list(CLASS_NAMES),
        "image_size": int(IMAGE_SIZE),
    }
    if resume_checkpoint is not None:
        saved_signature = resume_checkpoint["protocol_signature"]
        if not isinstance(saved_signature, dict) or saved_signature != protocol_signature:
            differing = [
                key for key in protocol_signature
                if not isinstance(saved_signature, dict) or saved_signature.get(key) != protocol_signature[key]
            ]
            raise ValueError(
                "Resume protocol differs from the saved run in: " + ", ".join(differing)
                + ". Keep the original model, seed, total epochs, training settings, manifests, and normalization."
            )
        embedded_best = resume_checkpoint["best_checkpoint"]
        expected_metadata = {
            "model_name": model_name,
            "model_kwargs": model_kwargs,
            "input_mode": input_mode,
            "norm_mean": protocol_signature["norm_stats"]["mean"],
            "norm_std": protocol_signature["norm_stats"]["std"],
            "class_names": list(CLASS_NAMES),
            "seed": int(seed),
        }
        if any(embedded_best[key] != value for key, value in expected_metadata.items()):
            raise ValueError("Embedded best checkpoint metadata does not match the resume protocol.")
        best_idx = resume_checkpoint["best_epoch"] - 1
        for metric, series in (
            ("best_val_macro_f1", "val_f1"), ("best_val_loss", "val_loss"), ("best_val_acc", "val_acc")
        ):
            if resume_checkpoint[metric] != resume_checkpoint["history"][series][best_idx]:
                raise ValueError(f"Resume {metric} is inconsistent with its history.")
        if embedded_best["val_macro_f1"] != resume_checkpoint["best_val_macro_f1"]:
            raise ValueError("Embedded best checkpoint score is inconsistent with the resume state.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda_avail = device.type == "cuda"

    model = build_model(model_name, **model_kwargs).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = _build_lr_scheduler(
        optimizer=optimizer,
        epochs=epochs,
        warmup_epochs=warmup_epochs,
        learning_rate=learning_rate,
        eta_min=eta_min,
    )
    # Start at scale 1024 to avoid initial FP16 gradient overflow on Kaiming-initialized DWConvs.
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=cuda_avail)

    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    prefix = f"{checkpoint_tag}_" if checkpoint_tag else ""
    checkpoint_path = save_path / f"{prefix}{model_name}_seed{seed}_best.pth"
    last_checkpoint_path = save_path / f"{prefix}{model_name}_seed{seed}_last.pth"
    history_path = save_path / f"{prefix}{model_name}_seed{seed}_history.json"

    history: dict[str, list[float]] = {key: [] for key in _HISTORY_KEYS}

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    epochs_without_improve = 0
    best_checkpoint: dict[str, Any] | None = None
    start_epoch = 1
    last_saved_path = resume_path
    train_generator = getattr(loaders["train"], "generator", None)

    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(resume_checkpoint["scheduler_state_dict"])
        # An empty scaler state is valid for a CPU run. If changing device,
        # retain the new scaler's initial state rather than loading an empty one.
        if resume_checkpoint["scaler_state_dict"]:
            scaler.load_state_dict(resume_checkpoint["scaler_state_dict"])
        history = resume_checkpoint["history"]
        best_val_f1 = float(resume_checkpoint["best_val_macro_f1"])
        best_val_loss = float(resume_checkpoint["best_val_loss"])
        best_val_acc = float(resume_checkpoint["best_val_acc"])
        best_epoch = int(resume_checkpoint["best_epoch"])
        epochs_without_improve = int(resume_checkpoint["epochs_without_improve"])
        best_checkpoint = resume_checkpoint["best_checkpoint"]
        start_epoch = int(resume_checkpoint["epoch"]) + 1

        # The last file is self-contained even if the original best file was
        # lost or the checkpoint was moved to another output directory.
        _atomic_torch_save(best_checkpoint, checkpoint_path)
        stopped_early = early_stopping_patience > 0 and epochs_without_improve >= early_stopping_patience
        if start_epoch <= epochs and not stopped_early:
            # Persistent workers already exist between epochs in an uninterrupted
            # run. Prime them before restoring RNGs to avoid an extra base-seed
            # draw on restart. This dataset uses deterministic offline transforms.
            for split in ("train", "val"):
                if getattr(loaders[split], "persistent_workers", False):
                    iter(loaders[split])
        generator_state = resume_checkpoint["train_loader_generator_state"]
        if (train_generator is None) != (generator_state is None):
            raise ValueError("Resume training DataLoader generator does not match the saved run.")
        if train_generator is not None:
            train_generator.set_state(generator_state.cpu())
        _restore_rng_state(resume_checkpoint["rng_state"])
        if verbose:
            print(
                f"[{model_name} seed={seed}] Resumed after epoch {start_epoch - 1}/{epochs}; "
                f"best epoch={best_epoch}, val_macro_f1={best_val_f1:.6f}.",
                flush=True,
            )

    def _write_history() -> None:
        _atomic_json_save({
            "model_name": model_name,
            "seed": int(seed),
            "checkpoint_tag": checkpoint_tag,
            "best_epoch": int(best_epoch),
            "best_val_macro_f1": float(best_val_f1),
            "best_val_loss": float(best_val_loss),
            "best_val_acc": float(best_val_acc),
            "checkpoint_path": str(checkpoint_path),
            **history,
        }, history_path)

    stopped_early = early_stopping_patience > 0 and epochs_without_improve >= early_stopping_patience
    epoch_range = () if stopped_early else range(start_epoch, epochs + 1)
    for epoch in epoch_range:
        current_lr = float(optimizer.param_groups[0]["lr"])
        train_loss, train_acc, stepped_in_epoch = _train_one_epoch(
            model=model,
            loader=loaders["train"],
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            cuda_avail=cuda_avail,
            grad_clip_norm=grad_clip_norm,
        )
        val_loss, val_acc, val_f1 = _evaluate_epoch(
            model=model,
            loader=loaders["val"],
            criterion=criterion,
            device=device,
            cuda_avail=cuda_avail,
        )
        if stepped_in_epoch:
            scheduler.step()

        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["train_acc"].append(float(train_acc))
        history["val_acc"].append(float(val_acc))
        history["val_f1"].append(float(val_f1))
        history["lrs"].append(current_lr)

        # Break Macro-F1 ties (< 1e-5) using lower validation loss for better calibration.
        improved = (val_f1 > best_val_f1 + 1e-5) or (
            abs(val_f1 - best_val_f1) <= 1e-5 and val_loss < best_val_loss
        )
        if improved:
            best_val_f1 = float(val_f1)
            best_val_loss = float(val_loss)
            best_val_acc = float(val_acc)
            best_epoch = epoch
            epochs_without_improve = 0

            best_checkpoint = {
                "model_name": model_name,
                "model_kwargs": model_kwargs,
                "input_mode": input_mode,
                "norm_mean": [float(v) for v in norm_stats["mean"]],
                "norm_std": [float(v) for v in norm_stats["std"]],
                "class_names": list(CLASS_NAMES),
                "seed": int(seed),
                "best_epoch": int(best_epoch),
                "val_macro_f1": float(best_val_f1),
                "model_state_dict": _clone_tensors_to_cpu(model.state_dict()),
            }
            _atomic_torch_save(best_checkpoint, checkpoint_path)
        else:
            epochs_without_improve += 1

        stopped_early = early_stopping_patience > 0 and epochs_without_improve >= early_stopping_patience
        if checkpoint_every_epoch:
            if best_checkpoint is None:
                raise RuntimeError("Cannot save resumable training state without a valid best validation checkpoint.")
            last_payload = {
                "schema_version": _RESUME_SCHEMA_VERSION,
                "checkpoint_type": _RESUME_CHECKPOINT_TYPE,
                "protocol_signature": protocol_signature,
                "epoch": int(epoch),
                "model_state_dict": _clone_tensors_to_cpu(model.state_dict()),
                "optimizer_state_dict": _clone_tensors_to_cpu(optimizer.state_dict()),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "history": history,
                "best_checkpoint": best_checkpoint,
                "best_val_macro_f1": float(best_val_f1),
                "best_val_loss": float(best_val_loss),
                "best_val_acc": float(best_val_acc),
                "best_epoch": int(best_epoch),
                "epochs_without_improve": int(epochs_without_improve),
                "rng_state": _capture_rng_state(),
                "train_loader_generator_state": train_generator.get_state().clone()
                if train_generator is not None else None,
                "finished": bool(stopped_early or epoch == epochs),
                "torch_version": str(torch.__version__),
            }
            _atomic_torch_save(last_payload, last_checkpoint_path)
            last_saved_path = last_checkpoint_path
            _write_history()

        if verbose:
            print(
                f"[{model_name} seed={seed}] Epoch {epoch}/{epochs} "
                f"train_loss={train_loss:.6f} train_acc={train_acc:.4f} "
                f"val_loss={val_loss:.6f} val_acc={val_acc:.4f} "
                f"val_macro_f1={val_f1:.6f} lr={current_lr:.8g} best_epoch={best_epoch}",
                flush=True,
            )
        if stopped_early:
            break

    _write_history()

    return {
        "model_name": model_name,
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "val_macro_f1": float(best_val_f1),
        "best_val_macro_f1": float(best_val_f1),
        "best_val_loss": float(best_val_loss),
        "best_val_acc": float(best_val_acc),
        "checkpoint_path": str(checkpoint_path),
        "history_path": str(history_path),
        "norm_stats": norm_stats,
        "history": history,
        "last_checkpoint_path": str(last_saved_path) if last_saved_path is not None else None,
        "last_epoch": len(history["train_loss"]),
    }
