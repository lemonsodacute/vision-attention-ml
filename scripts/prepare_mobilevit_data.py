"""Restore the release ROIs and reproduce the locked offline augmentation locally."""

from __future__ import annotations

import json
import sys
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.datasets.roi_extractor import _build_offline_aug_split, verify_all
from src.engine.stress_generator import generate_stress_sets


def main() -> None:
    manifest_dir = PROJECT_ROOT / "data/processed/manifests"
    lock = json.loads((manifest_dir / "MANIFEST_LOCK.json").read_text(encoding="utf-8"))
    archive = PROJECT_ROOT / "data/raw/roi224-v1.0.0.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.is_file():
        print("Downloading the upstream v1.0.0 ROI release", flush=True)
        temporary = archive.with_suffix(".download")
        urllib.request.urlretrieve(
            "https://github.com/codebypython/vision-attention-ml/releases/download/"
            "v1.0.0/roi224-v1.0.0.zip", temporary,
        )
        temporary.replace(archive)
    with zipfile.ZipFile(archive) as bundle:
        # Restore images only. Use the manifests from the checked-out repository.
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
    import os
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
