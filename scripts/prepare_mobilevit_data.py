"""Restore Kiên's released ROIs and materialize the existing locked split recipes.

The release contains raw ROIs, not the offline augmented or stress images.
This helper never samples a new split and never rewrites MANIFEST_LOCK.json.
Run from any directory; --archive can reuse an already downloaded release ZIP.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import stat
import sys
import tempfile
import zipfile
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any, Iterator
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RELEASE_URL = (
    "https://github.com/codebypython/vision-attention-ml/releases/download/"
    "v1.0.0/roi224-v1.0.0.zip"
)
RELEASE_SIZE = 79_932_136
RELEASE_SHA256 = "4e60994c52ab705aeecef66f155fba59148763d741621f993f6ff45a3f47237d"
LOCK_PATH = "data/processed/manifests/MANIFEST_LOCK.json"
MANIFEST_PREFIX = "data/processed/manifests/"
RAW_PREFIX = "data/processed/roi_224/"
AUG_PREFIX = "data/processed/train_aug_imgs/"
STRESS_PREFIX = "data/stress_test/"
RAW_SPLITS = ("train_raw", "val", "test_neu_clean", "test_enriched")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _lf(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n")


def _safe_path(root: Path, relative: str) -> Path:
    """Reject traversal, drive paths, symlinks, and paths outside root."""
    path = PurePosixPath(relative)
    parts = relative.split("/")
    if (
        path.is_absolute()
        or "\\" in relative
        or ":" in relative
        or any(part in ("", ".", "..") for part in parts)
    ):
        raise ValueError(f"Unsafe data path: {relative!r}")
    target = root.joinpath(*parts)
    for ancestor in (target, *target.parents):
        if ancestor == root.parent:
            break
        if ancestor.is_symlink():
            raise ValueError(f"Refusing a symlink in data path: {ancestor}")
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Data path escapes project: {relative!r}")
    return target


def _rows(data: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"), newline="")))


def _validate_csv(data: bytes, relative: str, lock: dict[str, Any]) -> None:
    expected = lock["files"][relative]
    if hashlib.sha256(data).hexdigest() != expected["sha256"]:
        raise ValueError(f"Released CSV does not match the existing lock: {relative}")
    if len(_rows(data)) != int(expected["rows"]):
        raise ValueError(f"Locked CSV row count differs: {relative}")


def _restore_csv(root: Path, relative: str, data: bytes) -> bool:
    """Restore original CRLF bytes only when an existing CSV has equal content."""
    target = _safe_path(root, relative)
    if target.exists():
        current = target.read_bytes()
        if current == data:
            return False
        if _lf(current) != _lf(data):
            raise ValueError(f"Existing CSV has modified content; refusing overwrite: {relative}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return True


def download_release(archive: Path) -> None:
    """Reuse or download the release, verifying GitHub's published size and digest."""
    if archive.exists():
        if archive.stat().st_size != RELEASE_SIZE or _sha256(archive) != RELEASE_SHA256:
            raise ValueError(f"Existing archive has the wrong size/SHA256: {archive}")
        print(f"[Download] Reusing verified release: {archive}", flush=True)
        return

    archive.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=archive.name + ".", suffix=".part", dir=archive.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            request = Request(RELEASE_URL, headers={"User-Agent": "vision-attention-ml-data-prep"})
            total = 0
            reported = 0
            digest = hashlib.sha256()
            with urlopen(request, timeout=60) as response:
                while block := response.read(1024 * 1024):
                    total += len(block)
                    if total > RELEASE_SIZE:
                        raise ValueError("Release download exceeds the pinned asset size")
                    handle.write(block)
                    digest.update(block)
                    if total - reported >= 16 * 1024 * 1024:
                        print(f"[Download] {total:,} / {RELEASE_SIZE:,} bytes", flush=True)
                        reported = total
        if total != RELEASE_SIZE or digest.hexdigest() != RELEASE_SHA256:
            raise ValueError("Downloaded release failed size/SHA256 verification")
        temporary.replace(archive)
        temporary = None
        print(f"[Download] Verified {RELEASE_SIZE:,} bytes; SHA256 {RELEASE_SHA256}", flush=True)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def restore_release(root: Path, archive: Path, lock: dict[str, Any]) -> dict[str, int]:
    """Extract only exact released ROI/manifest paths, preserving the existing lock."""
    with zipfile.ZipFile(archive) as bundle:
        entries = bundle.infolist()
        names = [entry.filename for entry in entries]
        if len(names) != len(set(names)):
            raise ValueError("Release contains duplicate ZIP members")
        released_lock = json.loads(bundle.read(LOCK_PATH))
        if released_lock != lock:
            raise ValueError("Release lock differs from this checkout; use the matching project revision")

        csv_data = {
            relative: bundle.read(relative)
            for relative in lock["files"]
            if relative.startswith(MANIFEST_PREFIX)
        }
        for relative, data in csv_data.items():
            _validate_csv(data, relative, lock)
            existing = _safe_path(root, relative)
            if existing.exists() and _lf(existing.read_bytes()) != _lf(data):
                raise ValueError(f"Existing manifest has modified content: {relative}")

        raw_paths: set[str] = set()
        for split in RAW_SPLITS:
            raw_paths.update(row["filepath"] for row in _rows(csv_data[f"{MANIFEST_PREFIX}{split}.csv"]))
        if len(raw_paths) != 2850 or any(not value.startswith(RAW_PREFIX) for value in raw_paths):
            raise ValueError("Unexpected raw ROI manifest inventory")
        allowed_files = raw_paths | set(csv_data) | {LOCK_PATH}
        allowed_dirs = {
            str(parent)
            for value in allowed_files
            for parent in PurePosixPath(value).parents
            if str(parent) != "."
        }
        actual_files: set[str] = set()
        for entry in entries:
            relative = entry.filename.rstrip("/") if entry.is_dir() else entry.filename
            _safe_path(root, relative)
            kind = stat.S_IFMT(entry.external_attr >> 16)
            if kind not in (0, stat.S_IFREG, stat.S_IFDIR):
                raise ValueError(f"Nonregular ZIP member: {relative}")
            if entry.is_dir():
                if relative not in allowed_dirs:
                    raise ValueError(f"Unexpected ZIP directory: {relative}")
            else:
                if relative not in allowed_files:
                    raise ValueError(f"Unexpected ZIP file: {relative}")
                actual_files.add(relative)
        if actual_files != allowed_files:
            raise ValueError("Release is missing expected ROI or manifest files")

        # Preflight existing raw images before writing anything to the checkout.
        for relative in sorted(raw_paths):
            target = _safe_path(root, relative)
            if target.exists() and target.read_bytes() != bundle.read(relative):
                raise ValueError(f"Existing raw ROI differs from the release: {relative}")

        restored_csvs = sum(_restore_csv(root, relative, data) for relative, data in csv_data.items())
        written = 0
        for index, relative in enumerate(sorted(raw_paths), start=1):
            target = _safe_path(root, relative)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as handle:
                    handle.write(bundle.read(relative))
                written += 1
            if index % 500 == 0:
                print(f"[Release] Checked/extracted {index:,} / {len(raw_paths):,} raw ROIs", flush=True)
        print(
            f"[Release] {len(raw_paths):,} raw ROIs ready; restored {restored_csvs} exact locked CSVs "
            "(the release uses CRLF line endings).",
            flush=True,
        )
        return {"raw_images": len(raw_paths), "new_raw_images": written, "restored_csvs": restored_csvs}


def materialize_augmentation(root: Path) -> int:
    """Use the transform tag already recorded in each locked training row."""
    import cv2
    import numpy as np

    from src.datasets.roi_extractor import _AUG_CATALOG, _save_gray_png
    from src.datasets.transforms import rotate_and_flip_reflect

    raw_rows = _rows((root / f"{MANIFEST_PREFIX}train_raw.csv").read_bytes())
    raw_by_origin = {row["origin_id"]: row for row in raw_rows}
    if len(raw_by_origin) != len(raw_rows):
        raise ValueError("Duplicate raw training origin_id")
    transforms = {tag: (angle, flip_h, flip_v) for tag, angle, flip_h, flip_v in _AUG_CATALOG}
    recipes: dict[str, dict[str, str]] = {}
    for split in ("train_aug", "train_neu_aug"):
        for row in _rows((root / f"{MANIFEST_PREFIX}{split}.csv").read_bytes()):
            original = raw_by_origin.get(row["origin_id"])
            if original is None:
                raise ValueError(f"Augmented image has a nontraining origin: {row['origin_id']}")
            for field in ("label", "class_name", "source"):
                if row[field] != original[field]:
                    raise ValueError(f"Augmentation metadata differs for {row['origin_id']}: {field}")
            if split == "train_neu_aug" and row["source"] != "neu_det":
                raise ValueError("Non-NEU sample in train_neu_aug")
            if row["aug_tag"] == "raw":
                if row["filepath"] != original["filepath"]:
                    raise ValueError("Raw augmentation row points to a different image")
                continue
            if row["aug_tag"] not in transforms:
                raise ValueError(f"Unknown locked augmentation tag: {row['aug_tag']}")
            expected = f"{AUG_PREFIX}{row['class_name']}/{row['origin_id']}__{row['aug_tag']}.png"
            if row["filepath"] != expected:
                raise ValueError(f"Unexpected augmented image path: {row['filepath']}")
            _safe_path(root, expected)
            if expected in recipes and recipes[expected] != row:
                raise ValueError(f"Conflicting augmentation recipes: {expected}")
            recipes[expected] = row

    @lru_cache(maxsize=32)
    def source_image(origin: str) -> np.ndarray:
        path = _safe_path(root, raw_by_origin[origin]["filepath"])
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None or image.shape != (224, 224) or image.dtype != np.uint8:
            raise ValueError(f"Raw ROI is not 224x224 uint8 grayscale: {path}")
        return image

    written = 0
    for index, (relative, row) in enumerate(sorted(recipes.items()), start=1):
        target = _safe_path(root, relative)
        angle, flip_h, flip_v = transforms[row["aug_tag"]]
        expected_image = rotate_and_flip_reflect(
            source_image(row["origin_id"]), angle=angle, flip_h=flip_h, flip_v=flip_v
        )
        if target.exists():
            existing = cv2.imread(str(target), cv2.IMREAD_UNCHANGED)
            if existing is None or not np.array_equal(existing, expected_image):
                raise ValueError(f"Existing augmented image differs from its locked recipe: {relative}")
        else:
            _save_gray_png(expected_image, target)
            written += 1
        if index % 1000 == 0:
            print(f"[Augment] Verified/materialized {index:,} / {len(recipes):,} images", flush=True)
    print(f"[Augment] {len(recipes):,} unique augmented images ready ({written:,} new)", flush=True)
    return len(recipes)


@contextmanager
def _working_directory(path: Path) -> Iterator[None]:
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def materialize_stress(root: Path, lock: dict[str, Any]) -> int:
    """Stage deterministic test derivatives, then require the existing locked hashes."""
    import cv2
    import numpy as np

    from src.engine.stress_generator import generate_stress_sets

    expected_csvs = {relative for relative in lock["files"] if relative.startswith(STRESS_PREFIX)}
    if len(expected_csvs) != 4:
        raise ValueError("Expected four locked stress manifests")
    with tempfile.TemporaryDirectory(prefix="tmp_mobilevit_data_", dir=root) as temporary:
        staging = Path(temporary)
        # Relative out_dir is essential: absolute filepaths would change the locked CSV bytes.
        with _working_directory(staging):
            generated = generate_stress_sets(
                root / f"{MANIFEST_PREFIX}test_neu_clean.csv",
                Path("data/stress_test"),
                seed=int(lock["seed"]),
            )
        if {path.as_posix() for path in generated.values()} != expected_csvs:
            raise ValueError("Stress generator produced an unexpected manifest inventory")
        locked_data: dict[str, bytes] = {}
        image_paths: set[str] = set()
        for relative in sorted(expected_csvs):
            staged = _safe_path(staging, relative)
            data = _lf(staged.read_bytes()).replace(b"\n", b"\r\n")
            _validate_csv(data, relative, lock)
            locked_data[relative] = data
            for row in _rows(data):
                if not row["filepath"].startswith(STRESS_PREFIX):
                    raise ValueError("Stress image path is outside data/stress_test")
                image_paths.add(row["filepath"])
            existing = _safe_path(root, relative)
            if existing.exists() and _lf(existing.read_bytes()) != _lf(data):
                raise ValueError(f"Existing stress manifest has modified content: {relative}")

        for relative in sorted(image_paths):
            source = _safe_path(staging, relative)
            target = _safe_path(root, relative)
            if target.exists():
                current = cv2.imread(str(target), cv2.IMREAD_UNCHANGED)
                expected = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
                if current is None or not np.array_equal(current, expected):
                    raise ValueError(f"Existing stress image differs from the fixed seed recipe: {relative}")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
        for relative, data in locked_data.items():
            _restore_csv(root, relative, data)
    print(f"[Stress] {len(image_paths):,} images and four exact locked manifests ready", flush=True)
    return len(image_paths)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=PROJECT_ROOT / "data/raw/releases/roi224-v1.0.0.zip",
        help="Release ZIP cache path; download the pinned release if it does not exist.",
    )
    args = parser.parse_args()
    root = PROJECT_ROOT
    lock_file = _safe_path(root, LOCK_PATH)
    lock_bytes = lock_file.read_bytes()
    lock = json.loads(lock_bytes)
    download_release(args.archive.resolve())
    restore_release(root, args.archive.resolve(), lock)
    sys.path.insert(0, str(root))
    with _working_directory(root):
        materialize_augmentation(root)
        materialize_stress(root, lock)
        if lock_file.read_bytes() != lock_bytes:
            raise RuntimeError("MANIFEST_LOCK.json changed during preparation")
        from src.datasets.roi_extractor import verify_all

        verify_all(project_root=root)
    print("[Prepare] PASS: released data ready; existing split and manifest lock preserved.", flush=True)


if __name__ == "__main__":
    main()
