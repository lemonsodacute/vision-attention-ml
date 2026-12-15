"""Restore the release ROIs and reproduce the locked offline augmentation locally."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.datasets.roi_extractor import _build_offline_aug_split, verify_all
from src.engine.stress_generator import generate_stress_sets


RELEASE_SHA256 = "4e60994c52ab705aeecef66f155fba59148763d741621f993f6ff45a3f47237d"
RELEASE_URL = (
    "https://github.com/codebypython/vision-attention-ml/releases/download/"
    "v1.0.0/roi224-v1.0.0.zip"
)


def verified_release(archive: Path, *, offline: bool = False) -> None:
    """Use the same pinned ZIP for cached, manual and automatic downloads."""
    archive.parent.mkdir(parents=True, exist_ok=True)
    source = archive
    if not archive.is_file():
        if offline:
            raise FileNotFoundError(f"Offline mode requires the original ROI ZIP at {archive}")
        print(f"Downloading {RELEASE_URL}", flush=True)
        source = archive.with_suffix(".download")
        with urllib.request.urlopen(RELEASE_URL, timeout=90) as response, source.open("wb") as out:
            while block := response.read(1024 * 1024):
                out.write(block)
    with source.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != RELEASE_SHA256:
            raise ValueError(f"Wrong ROI SHA256 at {source}. Download the original {RELEASE_URL}")
    if source != archive:
        source.replace(archive)


def restore_manifests(root: Path, bundle: zipfile.ZipFile, lock: dict) -> None:
    """Linux Git uses LF. Restore only the locked release bytes for identical rows."""
    if json.loads(bundle.read("data/processed/manifests/MANIFEST_LOCK.json")) != lock:
        raise ValueError("ROI release and MANIFEST_LOCK.json differ")
    for name, meta in lock["files"].items():
        if not name.startswith("data/processed/manifests/"):
            continue
        original = bundle.read(name)
        if hashlib.sha256(original).hexdigest() != meta["sha256"]:
            raise ValueError(f"Release manifest differs from lock: {name}")
        target = root / name
        current = target.read_bytes()
        if current.replace(b"\r\n", b"\n") != original.replace(b"\r\n", b"\n"):
            raise ValueError(f"Refusing to replace modified manifest: {name}")
        if current != original:
            target.write_bytes(original)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Fail if the local ZIP is absent")
    parser.add_argument("--archive", type=Path, default=PROJECT_ROOT / "data/raw/roi224-v1.0.0.zip")
    args = parser.parse_args()
    manifest_dir = PROJECT_ROOT / "data/processed/manifests"
    lock = json.loads((manifest_dir / "MANIFEST_LOCK.json").read_text(encoding="utf-8"))
    archive = args.archive.resolve()
    verified_release(archive, offline=args.offline)
    with zipfile.ZipFile(archive) as bundle:
        restore_manifests(PROJECT_ROOT, bundle, lock)
        for entry in bundle.infolist():
            target = (PROJECT_ROOT / entry.filename).resolve()
            if not target.is_relative_to(PROJECT_ROOT):
                raise ValueError(f"Archive member outside project: {entry.filename}")
            if entry.filename.startswith("data/processed/roi_224/"):
                bundle.extract(entry, PROJECT_ROOT)
    for raw_name, augmented_name, target_count in (
        ("train_raw", "train_aug", 1100),
        ("train_neu_raw", "train_neu_aug", 750),
    ):
        generated = _build_offline_aug_split(
            pd.read_csv(manifest_dir / f"{raw_name}.csv"), target_count,
            PROJECT_ROOT, PROJECT_ROOT / "data/processed/train_aug_imgs", int(lock["seed"]),
        )
        expected = pd.read_csv(manifest_dir / f"{augmented_name}.csv")
        pd.testing.assert_frame_equal(generated, expected)
        print(f"Restored {augmented_name}: {len(generated)} samples", flush=True)
    # Relative paths reproduce the CSV content in the upstream manifest lock.
    os.chdir(PROJECT_ROOT)
    stress_paths = generate_stress_sets(
        Path("data/processed/manifests/test_neu_clean.csv"), Path("data/stress_test"),
        seed=int(lock["seed"]),
    )
    # The upstream lock was produced with Windows CSV newlines.
    for csv_path in stress_paths.values():
        content = csv_path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        csv_path.write_bytes(content)
    verify_all(PROJECT_ROOT)


if __name__ == "__main__":
    main()
