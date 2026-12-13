"""Multi-source dataset acquisition, ROI extraction, zero-leakage splits, and manifest lock."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import shutil
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.model_selection import train_test_split

from src.datasets.transforms import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    IDX_TO_CLASS,
    IMAGE_SIZE,
    rotate_and_flip_reflect,
)
from src.engine.stress_generator import generate_stress_sets
from src.evaluation.plots import plot_class_distribution, plot_preprocessing_grid

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

MANIFEST_COLUMNS: list[str] = [
    "filepath",
    "label",
    "class_name",
    "origin_id",
    "source",
    "aug_tag",
]

NEU_HF_REPO = "newguyme/neu_cls"
SEVERSTAL_HF_REPO = "Voxel51/severstal_steel_defects"
XSDD_HF_REPO = "Zhaosxian/SteelDefectX"

SEVERSTAL_CLASS_MAP: dict[int, str] = {
    1: "pitted_surface",
    2: "crazing",
    3: "scratches",
    4: "patches",
}

NEU_FILENAME_PREFIXES: tuple[str, ...] = ("in_", "rs_", "cr_", "pa_", "ps_", "sc_")

_AUG_CATALOG: tuple[tuple[str, float, bool, bool], ...] = (
    ("rot_m30", -30.0, False, False),
    ("rot_p30", 30.0, False, False),
    ("rot_m15", -15.0, False, False),
    ("rot_p15", 15.0, False, False),
    ("rot_90", 90.0, False, False),
    ("rot_180", 180.0, False, False),
    ("rot_270", 270.0, False, False),
    ("flip_h", 0.0, True, False),
    ("flip_v", 0.0, False, True),
    ("rot_p15_fliph", 15.0, True, False),
    ("rot_m15_flipv", -15.0, False, True),
    ("rot_90_fliph", 90.0, True, False),
)


def _normalize_class_label(raw_name: str) -> str:
    """Normalize dataset class name variations into canonical CLASS_NAMES keys."""
    key = raw_name.strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "crazing": "crazing",
        "inclusion": "inclusion",
        "patches": "patches",
        "pitted_surface": "pitted_surface",
        "rolled_in_scale": "rolled-in_scale",
        "scratches": "scratches",
    }
    if key not in aliases:
        raise ValueError(f"Unrecognized class label name {raw_name!r}")
    return aliases[key]


def _save_gray_png(gray_224: np.ndarray, path: Path) -> None:
    """Save a (224, 224) uint8 grayscale array as lossless PNG."""
    if gray_224.shape != (IMAGE_SIZE, IMAGE_SIZE) or gray_224.dtype != np.uint8:
        raise ValueError(
            f"Expected ({IMAGE_SIZE}, {IMAGE_SIZE}) uint8 image, got {gray_224.shape} {gray_224.dtype}."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), gray_224):
        raise IOError(f"Failed to write image to {path}")


def _sha256_file(path: Path) -> str:
    """Compute hex SHA256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _to_rel_posix(path: Path, project_root: Path) -> str:
    """Convert path under project_root to a clean relative POSIX string."""
    return path.resolve().relative_to(project_root.resolve()).as_posix()


def _resolve_neu_label_mapping(ds_neu: Any) -> dict[int, str]:
    """Resolve and cross-verify integer labels in newguyme/neu_cls against class names."""
    train_split = ds_neu["train"]
    label_feat = train_split.features.get("label")
    if label_feat is not None and hasattr(label_feat, "names") and label_feat.names:
        mapping = {
            idx: _normalize_class_label(name) for idx, name in enumerate(label_feat.names)
        }
        if set(mapping.values()) != set(CLASS_NAMES):
            raise ValueError(f"NEU feature names mismatch canonical CLASS_NAMES: {mapping}")
        print(f"[NEU] Resolved label mapping from HF ClassLabel metadata: {mapping}")
        return mapping

    # Cross-check against named classes in Zhaosxian/SteelDefectX when label is Value('int64').
    sdx_lookup: dict[str, str] = {}
    for split_dir, json_name in (("train", "train-text.json"), ("val", "val-text.json")):
        jp = hf_hub_download(XSDD_HF_REPO, json_name, repo_type="dataset")
        for item in json.loads(Path(jp).read_text(encoding="utf-8")):
            cname = item["class_name"]
            if cname in ("Crazing", "Patches", "Pitted surface", "Rolled in scale"):
                sdx_lookup.setdefault(cname, f"{split_dir}/{item['image_name']}")

    neu_imgs: list[np.ndarray] = []
    neu_lbls: list[int] = []
    for split_name in ("train", "test"):
        for row in ds_neu[split_name]:
            neu_imgs.append(np.asarray(row["image"].convert("L"), dtype=np.float32))
            neu_lbls.append(int(row["label"]))
    neu_stack = np.stack(neu_imgs, axis=0)
    neu_lbl_arr = np.asarray(neu_lbls, dtype=np.int64)

    verified: dict[int, str] = {}
    for sdx_name, repo_path in sdx_lookup.items():
        local_p = hf_hub_download(XSDD_HF_REPO, repo_path, repo_type="dataset")
        ref = cv2.imread(local_p, cv2.IMREAD_GRAYSCALE)
        if ref is None:
            raise IOError(f"Failed to read SteelDefectX reference image {repo_path}")
        ref_200 = cv2.resize(ref, (200, 200), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        maes = np.abs(neu_stack - ref_200[None, :, :]).mean(axis=(1, 2))
        best_idx = int(np.argmin(maes))
        best_lbl = int(neu_lbl_arr[best_idx])
        best_mae = float(maes[best_idx])
        canon = _normalize_class_label(sdx_name)
        if best_mae > 12.0:
            raise RuntimeError(
                f"Cross-check MAE too high for {sdx_name} -> label {best_lbl}: {best_mae:.2f}"
            )
        verified[best_lbl] = canon
        print(f"[NEU] Cross-checked SteelDefectX '{sdx_name}' -> label {best_lbl} ({canon}, MAE={best_mae:.2f})")

    # Remaining two classes: verify 1 ('inclusion') vs 5 ('scratches') via in_* and edge orientation.
    if set(verified.keys()) != {0, 2, 3, 4}:
        raise RuntimeError(f"Unexpected verified NEU label subset: {verified}")

    remaining_stats: dict[int, float] = {}
    for lbl in (1, 5):
        subset = neu_stack[neu_lbl_arr == lbl]
        # Scratches have sharp high-contrast linear edges (high 99th percentile gradient); inclusions are smooth blobs.
        gx = np.abs(np.diff(subset, axis=2))
        gy = np.abs(np.diff(subset, axis=1))
        remaining_stats[lbl] = float(np.percentile(gx, 99.5) + np.percentile(gy, 99.5))

    scratch_lbl = max(remaining_stats, key=remaining_stats.get)
    inclusion_lbl = 1 if scratch_lbl == 5 else 5
    verified[inclusion_lbl] = "inclusion"
    verified[scratch_lbl] = "scratches"

    if verified != IDX_TO_CLASS:
        raise RuntimeError(
            f"Resolved NEU mapping {verified} diverges from canonical IDX_TO_CLASS {IDX_TO_CLASS}"
        )
    print(f"[NEU] Verified full 6-class mapping: {verified}")
    return verified


def _extract_neu_det(project_root: Path, max_per_class: int = 300) -> list[dict[str, Any]]:
    """Download newguyme/neu_cls, resize 200x200 -> 224x224, and save 300/class PNGs."""
    # The released ROI archive and verification do not require datasets or PyArrow.
    from datasets import load_dataset

    ds_neu = load_dataset(NEU_HF_REPO)
    label_map = _resolve_neu_label_mapping(ds_neu)

    out_base = project_root / "data" / "processed" / "roi_224" / "neu_det"
    records: list[dict[str, Any]] = []
    class_counters: Counter[str] = Counter()

    for split_name in ("train", "test"):
        for row in ds_neu[split_name]:
            cls_name = label_map[int(row["label"])]
            if class_counters[cls_name] >= max_per_class:
                continue
            seq_idx = class_counters[cls_name]
            class_counters[cls_name] += 1

            gray = np.asarray(row["image"].convert("L"), dtype=np.uint8)
            resized = cv2.resize(gray, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
            origin_id = f"neu_{cls_name}_{seq_idx:04d}"
            out_path = out_base / cls_name / f"{origin_id}.png"
            _save_gray_png(resized, out_path)

            records.append(
                {
                    "filepath": _to_rel_posix(out_path, project_root),
                    "label": CLASS_TO_IDX[cls_name],
                    "class_name": cls_name,
                    "origin_id": origin_id,
                    "source": "neu_det",
                    "aug_tag": "raw",
                }
            )

    for cls_name in CLASS_NAMES:
        if class_counters[cls_name] != max_per_class:
            raise RuntimeError(
                f"Expected {max_per_class} NEU samples for {cls_name}, got {class_counters[cls_name]}"
            )
    print(f"[NEU] Saved {len(records)} images (300/class) to {out_base}")
    return records


def _decode_severstal_mask(mask_b64: str) -> np.ndarray:
    """Decode FiftyOne base64+zlib serialized NPY mask array."""
    raw = zlib.decompress(base64.b64decode(mask_b64))
    return np.load(io.BytesIO(raw))


def _crop_square_reflect(gray: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
    """Crop a square >=224x224 window centered on bbox (x, y, w, h) with BORDER_REFLECT_101."""
    img_h, img_w = gray.shape[:2]
    side = max(IMAGE_SIZE, int(w), int(h))
    cx = float(x) + float(w) / 2.0
    cy = float(y) + float(h) / 2.0

    x0 = int(round(cx - side / 2.0))
    y0 = int(round(cy - side / 2.0))
    x1 = x0 + side
    y1 = y0 + side

    pad_l = max(0, -x0)
    pad_t = max(0, -y0)
    pad_r = max(0, x1 - img_w)
    pad_b = max(0, y1 - img_h)

    if pad_l or pad_t or pad_r or pad_b:
        padded = cv2.copyMakeBorder(
            gray,
            pad_t,
            pad_b,
            pad_l,
            pad_r,
            borderType=cv2.BORDER_REFLECT_101,
        )
        crop = padded[y0 + pad_t : y1 + pad_t, x0 + pad_l : x1 + pad_l]
    else:
        crop = gray[y0:y1, x0:x1]

    return cv2.resize(crop, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)


def _extract_severstal(
    project_root: Path,
    seed: int = 42,
    max_per_class: int = 175,
    min_area_px: int = 256,
    max_bbox_side: int = 384,
) -> list[dict[str, Any]]:
    """Fetch Voxel51/severstal_steel_defects single-label ROIs and crop 224x224 patches."""
    samples_json = hf_hub_download(SEVERSTAL_HF_REPO, "samples.json", repo_type="dataset")
    with open(samples_json, "r", encoding="utf-8") as handle:
        samples = json.load(handle)["samples"]

    inspected_first = False
    candidates_by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for sample in samples:
        dcs = sample.get("defect_classes") or []
        if len(dcs) != 1 or dcs[0] not in SEVERSTAL_CLASS_MAP:
            continue
        gt = sample.get("ground_truth") or {}
        mask_doc = gt.get("mask") or {}
        b64_val = (mask_doc.get("$binary") or {}).get("base64")
        if not b64_val:
            continue

        mask = _decode_severstal_mask(b64_val)
        if not inspected_first:
            uniq = np.unique(mask).tolist()
            if mask.shape != (256, 1600):
                raise RuntimeError(f"Unexpected Severstal mask shape: {mask.shape}")
            if not set(uniq).issubset({0, 1, 2, 3, 4}):
                raise RuntimeError(f"Unexpected Severstal mask values: {uniq}")
            print(
                f"[Severstal] Verified first decoded mask: shape={mask.shape}, "
                f"dtype={mask.dtype}, unique={uniq}"
            )
            inspected_first = True

        binary = (mask > 0).astype(np.uint8)
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if num_labels <= 1:
            continue

        best_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        bx, by, bw, bh, area = [int(v) for v in stats[best_idx]]
        if area < min_area_px or max(bw, bh) > max_bbox_side:
            continue

        cls_name = SEVERSTAL_CLASS_MAP[dcs[0]]
        candidates_by_class[cls_name].append(
            {
                "image_id": str(sample["image_id"]),
                "repo_path": str(sample["filepath"]),
                "bbox": (bx, by, bw, bh),
                "area": area,
            }
        )

    rng = np.random.default_rng(seed)
    selected: list[tuple[str, dict[str, Any]]] = []
    for cls_name in sorted(SEVERSTAL_CLASS_MAP.values()):
        pool = sorted(candidates_by_class[cls_name], key=lambda item: item["image_id"])
        perm = rng.permutation(len(pool))
        chosen = [pool[int(i)] for i in perm[:max_per_class]]
        for item in chosen:
            selected.append((cls_name, item))
        print(
            f"[Severstal] Selected {len(chosen)}/{len(pool)} single-label ROIs for '{cls_name}'"
        )

    def _download_one(entry: tuple[str, dict[str, Any]]) -> tuple[str, dict[str, Any], str]:
        cls_name, item = entry
        local_path = hf_hub_download(
            SEVERSTAL_HF_REPO, item["repo_path"], repo_type="dataset"
        )
        return cls_name, item, local_path

    with ThreadPoolExecutor(max_workers=8) as executor:
        downloaded = list(executor.map(_download_one, selected))

    out_base = project_root / "data" / "processed" / "roi_224" / "severstal"
    records: list[dict[str, Any]] = []
    for cls_name, item, local_path in downloaded:
        gray = cv2.imread(local_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise IOError(f"Failed to read Severstal image {local_path}")
        bx, by, bw, bh = item["bbox"]
        roi_224 = _crop_square_reflect(gray, bx, by, bw, bh)
        stem = Path(item["image_id"]).stem
        origin_id = f"sev_{stem}"
        out_path = out_base / cls_name / f"{origin_id}.png"
        _save_gray_png(roi_224, out_path)

        records.append(
            {
                "filepath": _to_rel_posix(out_path, project_root),
                "label": CLASS_TO_IDX[cls_name],
                "class_name": cls_name,
                "origin_id": origin_id,
                "source": "severstal",
                "aug_tag": "raw",
            }
        )

    print(f"[Severstal] Saved {len(records)} ROI images to {out_base}")
    return records


def _square_pad_reflect_resize(gray: np.ndarray) -> np.ndarray:
    """Square-pad a grayscale image with BORDER_REFLECT_101 and resize to 224x224."""
    h, w = gray.shape[:2]
    if h != w:
        side = max(h, w)
        pad_t = (side - h) // 2
        pad_b = side - h - pad_t
        pad_l = (side - w) // 2
        pad_r = side - w - pad_l
        gray = cv2.copyMakeBorder(
            gray,
            pad_t,
            pad_b,
            pad_l,
            pad_r,
            borderType=cv2.BORDER_REFLECT_101,
        )
    return cv2.resize(gray, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)


def _extract_xsdd(
    project_root: Path,
    seed: int = 42,
    max_per_class: int = 175,
) -> list[dict[str, Any]]:
    """Fetch X-SDD Slag inclusion and Oxide scale images from Zhaosxian/SteelDefectX."""
    by_raw_class: dict[str, list[dict[str, str]]] = defaultdict(list)
    for split_dir, json_name in (("train", "train-text.json"), ("val", "val-text.json")):
        jp = hf_hub_download(XSDD_HF_REPO, json_name, repo_type="dataset")
        for item in json.loads(Path(jp).read_text(encoding="utf-8")):
            cname = item["class_name"]
            if cname in (
                "Slag inclusion",
                "Oxide scale of plate system",
                "Oxide scale of temperature system",
            ):
                img_name = str(item["image_name"])
                if img_name.lower().startswith(NEU_FILENAME_PREFIXES):
                    raise RuntimeError(
                        f"Filename overlaps NEU-DET naming prefix: {img_name} ({cname})"
                    )
                by_raw_class[cname].append(
                    {
                        "image_name": img_name,
                        "repo_path": f"{split_dir}/{img_name}",
                        "raw_class": cname,
                    }
                )

    rng = np.random.default_rng(seed)

    def _sample_pool(pool: list[dict[str, str]], k: int) -> list[dict[str, str]]:
        ordered = sorted(pool, key=lambda item: item["image_name"])
        if len(ordered) <= k:
            return ordered
        perm = rng.permutation(len(ordered))[:k]
        return [ordered[int(i)] for i in perm]

    inclusion_selected = _sample_pool(by_raw_class["Slag inclusion"], max_per_class)

    ops_pool = sorted(by_raw_class["Oxide scale of plate system"], key=lambda x: x["image_name"])
    ots_needed = max(0, max_per_class - len(ops_pool))
    ots_selected = _sample_pool(by_raw_class["Oxide scale of temperature system"], ots_needed)
    scale_selected = (ops_pool + ots_selected)[:max_per_class]

    selected_pairs: list[tuple[str, dict[str, str]]] = [
        ("inclusion", item) for item in inclusion_selected
    ] + [("rolled-in_scale", item) for item in scale_selected]

    seen_names = [item["image_name"] for _, item in selected_pairs]
    if len(seen_names) != len(set(seen_names)):
        raise RuntimeError("Duplicate X-SDD image_name values detected.")

    print(
        f"[X-SDD] Selected {len(inclusion_selected)} inclusion ('Slag inclusion') and "
        f"{len(scale_selected)} rolled-in_scale ({len(ops_pool)} Ops + {len(ots_selected)} Ots)"
    )

    def _download_one(entry: tuple[str, dict[str, str]]) -> tuple[str, dict[str, str], str]:
        cls_name, item = entry
        local_path = hf_hub_download(XSDD_HF_REPO, item["repo_path"], repo_type="dataset")
        return cls_name, item, local_path

    with ThreadPoolExecutor(max_workers=8) as executor:
        downloaded = list(executor.map(_download_one, selected_pairs))

    out_base = project_root / "data" / "processed" / "roi_224" / "xsdd"
    records: list[dict[str, Any]] = []
    for cls_name, item, local_path in downloaded:
        gray = cv2.imread(local_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise IOError(f"Failed to read X-SDD image {local_path}")
        roi_224 = _square_pad_reflect_resize(gray)
        stem = Path(item["image_name"]).stem
        origin_id = f"xsdd_{stem}"
        out_path = out_base / cls_name / f"{origin_id}.png"
        _save_gray_png(roi_224, out_path)

        records.append(
            {
                "filepath": _to_rel_posix(out_path, project_root),
                "label": CLASS_TO_IDX[cls_name],
                "class_name": cls_name,
                "origin_id": origin_id,
                "source": "xsdd",
                "aug_tag": "raw",
            }
        )

    print(f"[X-SDD] Saved {len(records)} ROI images to {out_base}")
    return records


def _build_offline_aug_split(
    raw_df: pd.DataFrame,
    target_per_class: int,
    project_root: Path,
    aug_img_root: Path,
    seed: int,
) -> pd.DataFrame:
    """Create balanced offline reflect-augmented dataset strictly from a train_raw DataFrame."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = raw_df.to_dict(orient="records")

    by_class: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in raw_df.to_dict(orient="records"):
        by_class[int(row["label"])].append(row)

    for label_idx in range(len(CLASS_NAMES)):
        cls_rows = sorted(by_class[label_idx], key=lambda r: str(r["origin_id"]))
        needed = target_per_class - len(cls_rows)
        if needed <= 0:
            continue

        # Assign unique augmentation transforms round-robin without repeating aug_tag per origin_id.
        used_tags: dict[str, set[str]] = defaultdict(set)
        order = rng.permutation(len(cls_rows))
        generated = 0
        cursor = 0
        while generated < needed:
            base_row = cls_rows[int(order[cursor % len(order)])]
            origin_id = str(base_row["origin_id"])
            available = [spec for spec in _AUG_CATALOG if spec[0] not in used_tags[origin_id]]
            if not available:
                raise RuntimeError(f"Exhausted augmentation catalog for {origin_id}")
            spec = available[int(rng.integers(0, len(available)))]
            aug_tag, angle, flip_h, flip_v = spec
            used_tags[origin_id].add(aug_tag)

            cls_name = str(base_row["class_name"])
            dst_path = aug_img_root / cls_name / f"{origin_id}__{aug_tag}.png"
            if not dst_path.is_file():
                src_path = project_root / str(base_row["filepath"])
                gray = cv2.imread(str(src_path), cv2.IMREAD_GRAYSCALE)
                if gray is None:
                    raise IOError(f"Failed to read train_raw source image {src_path}")
                aug_img = rotate_and_flip_reflect(
                    gray, angle=angle, flip_h=flip_h, flip_v=flip_v
                )
                _save_gray_png(aug_img, dst_path)

            rows.append(
                {
                    "filepath": _to_rel_posix(dst_path, project_root),
                    "label": int(base_row["label"]),
                    "class_name": cls_name,
                    "origin_id": origin_id,
                    "source": str(base_row["source"]),
                    "aug_tag": aug_tag,
                }
            )
            generated += 1
            cursor += 1

    out_df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    return out_df.sort_values(["label", "origin_id", "aug_tag"]).reset_index(drop=True)


def _split_and_augment(
    all_records: list[dict[str, Any]],
    project_root: Path,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Execute the 5-step zero-leakage stratified split and offline train augmentation."""
    df_all = pd.DataFrame(all_records, columns=MANIFEST_COLUMNS)
    if df_all["origin_id"].nunique() != len(df_all):
        raise RuntimeError("Duplicate origin_id found in unified raw pool.")

    neu_df = df_all[df_all["source"] == "neu_det"].reset_index(drop=True)
    supp_df = df_all[df_all["source"] != "neu_det"].reset_index(drop=True)

    # Step 1: Stratified 20% of NEU-DET = 360 images (60/class).
    neu_rem_df, test_neu_df = train_test_split(
        neu_df,
        test_size=0.20,
        stratify=neu_df["label"],
        random_state=seed,
    )

    # Step 2: Stratified 20% of Severstal + X-SDD (~210 images across 6 classes).
    supp_strata = supp_df["label"].astype(str) + "__" + supp_df["source"].astype(str)
    supp_rem_df, test_enriched_df = train_test_split(
        supp_df,
        test_size=0.20,
        stratify=supp_strata,
        random_state=seed,
    )

    # Step 3: Split remaining raw pool 85% train_raw / 15% val stratified by (label, source).
    rem_pool = pd.concat([neu_rem_df, supp_rem_df], ignore_index=True)
    rem_strata = rem_pool["label"].astype(str) + "__" + rem_pool["source"].astype(str)
    train_raw_df, val_df = train_test_split(
        rem_pool,
        test_size=0.15,
        stratify=rem_strata,
        random_state=seed,
    )

    train_neu_raw_df = train_raw_df[train_raw_df["source"] == "neu_det"].reset_index(drop=True)

    # Step 4: Offline augmentation strictly on train_raw and train_neu_raw.
    aug_img_root = project_root / "data" / "processed" / "train_aug_imgs"
    train_aug_df = _build_offline_aug_split(
        train_raw_df,
        target_per_class=1100,
        project_root=project_root,
        aug_img_root=aug_img_root,
        seed=seed,
    )
    train_neu_aug_df = _build_offline_aug_split(
        train_neu_raw_df,
        target_per_class=750,
        project_root=project_root,
        aug_img_root=aug_img_root,
        seed=seed,
    )

    manifests: dict[str, pd.DataFrame] = {
        "test_neu_clean": test_neu_df.sort_values(["label", "origin_id"]).reset_index(drop=True),
        "test_enriched": test_enriched_df.sort_values(["label", "origin_id"]).reset_index(drop=True),
        "val": val_df.sort_values(["label", "origin_id"]).reset_index(drop=True),
        "train_raw": train_raw_df.sort_values(["label", "origin_id"]).reset_index(drop=True),
        "train_neu_raw": train_neu_raw_df.sort_values(["label", "origin_id"]).reset_index(drop=True),
        "train_aug": train_aug_df,
        "train_neu_aug": train_neu_aug_df,
    }

    manifest_dir = project_root / "data" / "processed" / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in manifests.items():
        frame[MANIFEST_COLUMNS].to_csv(manifest_dir / f"{name}.csv", index=False, encoding="utf-8")

    return manifests


def _generate_figures_and_verify_sheet(
    project_root: Path,
    raw_df: pd.DataFrame,
    manifests: dict[str, pd.DataFrame],
) -> None:
    """Generate Fig 1, Fig 2, and temporary visual class verification sheet."""
    figures_dir = project_root / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: Class distribution across NEU-DET, Supplementary (Severstal+X-SDD), and Train Augmented.
    neu_counts = Counter(raw_df[raw_df["source"] == "neu_det"]["class_name"].tolist())
    supp_counts = Counter(raw_df[raw_df["source"] != "neu_det"]["class_name"].tolist())
    aug_counts = Counter(manifests["train_aug"]["class_name"].tolist())
    counts_by_source = {
        "NEU-DET (Original)": {c: int(neu_counts.get(c, 0)) for c in CLASS_NAMES},
        "Severstal + X-SDD (Enriched)": {c: int(supp_counts.get(c, 0)) for c in CLASS_NAMES},
        "Train Augmented (Reflect-101)": {c: int(aug_counts.get(c, 0)) for c in CLASS_NAMES},
    }
    plot_class_distribution(
        counts_by_source=counts_by_source,
        save_path=figures_dir / "fig03_dataset_distribution_enrichment.png",
        class_names=CLASS_NAMES,
        dpi=300,
    )

    # Fig 2: Preprocessing grid for scratches, crazing, pitted_surface from NEU-DET test_neu_clean.
    test_neu_df = manifests["test_neu_clean"]
    fig2_samples: list[dict[str, Any]] = []
    for cls_name in ("scratches", "crazing", "pitted_surface"):
        cls_sub = test_neu_df[test_neu_df["class_name"] == cls_name]
        pick_row = cls_sub.iloc[min(5, len(cls_sub) - 1)]
        gray = cv2.imread(str(project_root / str(pick_row["filepath"])), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise IOError(f"Failed to read Fig 2 sample {pick_row['filepath']}")
        fig2_samples.append({"image": gray, "class_name": cls_name})

    plot_preprocessing_grid(
        samples=fig2_samples,
        save_path=figures_dir / "fig02_preprocessing_fusion_grid.png",
        angle=30.0,
        dpi=300,
    )

    # Temporary _class_verify_sheet.png: 6 rows (classes 0..5) x 7 cols (3 NEU + 3 Supp + 1 Rot+30).
    tile_w, tile_h = 160, 160
    label_w = 185
    header_h = 34
    col_titles = [
        "NEU #1",
        "NEU #2",
        "NEU #3",
        "Supp #1",
        "Supp #2",
        "Supp #3",
        "NEU Rot +30",
    ]

    canvas = np.full(
        (header_h + len(CLASS_NAMES) * tile_h, label_w + len(col_titles) * tile_w, 3),
        245,
        dtype=np.uint8,
    )
    for col_idx, header in enumerate(col_titles):
        x0 = label_w + col_idx * tile_w + 10
        cv2.putText(
            canvas,
            header,
            (x0, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (15, 23, 42),
            1,
            cv2.LINE_AA,
        )

    for row_idx, cls_name in enumerate(CLASS_NAMES):
        y0 = header_h + row_idx * tile_h
        cv2.putText(
            canvas,
            f"{row_idx}: {cls_name}",
            (8, y0 + tile_h // 2 + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (15, 23, 42),
            1,
            cv2.LINE_AA,
        )

        neu_sub = raw_df[(raw_df["class_name"] == cls_name) & (raw_df["source"] == "neu_det")]
        supp_sub = raw_df[(raw_df["class_name"] == cls_name) & (raw_df["source"] != "neu_det")]

        neu_paths = [project_root / str(p) for p in neu_sub["filepath"].iloc[:3].tolist()]
        supp_paths = [project_root / str(p) for p in supp_sub["filepath"].iloc[:3].tolist()]
        supp_src = str(supp_sub["source"].iloc[0]) if not supp_sub.empty else "supp"

        first_neu_gray = cv2.imread(str(neu_paths[0]), cv2.IMREAD_GRAYSCALE)
        rot_sample = rotate_and_flip_reflect(first_neu_gray, angle=30.0)

        tile_sources: list[tuple[np.ndarray, str]] = []
        for idx, p in enumerate(neu_paths):
            g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            tile_sources.append((g, f"NEU #{idx + 1}"))
        for idx, p in enumerate(supp_paths):
            g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            tile_sources.append((g, f"{supp_src.upper()} #{idx + 1}"))
        tile_sources.append((rot_sample, "Reflect +30"))

        for col_idx, (tile_gray, tag) in enumerate(tile_sources):
            resized = cv2.resize(tile_gray, (tile_w, tile_h), interpolation=cv2.INTER_LINEAR)
            tile_bgr = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
            cv2.rectangle(tile_bgr, (0, 0), (tile_w - 1, tile_h - 1), (203, 213, 225), 1)
            cv2.putText(
                tile_bgr,
                tag,
                (6, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 220, 255),
                1,
                cv2.LINE_AA,
            )
            x0 = label_w + col_idx * tile_w
            canvas[y0 : y0 + tile_h, x0 : x0 + tile_w] = tile_bgr

    sheet_path = figures_dir / "_class_verify_sheet.png"
    if not cv2.imwrite(str(sheet_path), canvas):
        raise IOError(f"Failed to write verification sheet to {sheet_path}")
    print(f"[Plots] Saved fig1, fig2, and {sheet_path}")


def _write_manifest_lock(
    project_root: Path,
    seed: int,
    raw_df: pd.DataFrame,
    manifests: dict[str, pd.DataFrame],
    stress_paths: dict[str, Path],
) -> Path:
    """Compute SHA256 hashes and split counts and save MANIFEST_LOCK.json."""
    manifest_dir = project_root / "data" / "processed" / "manifests"
    lock_path = manifest_dir / "MANIFEST_LOCK.json"

    csv_files = sorted(manifest_dir.glob("*.csv")) + sorted(
        (project_root / "data" / "stress_test").glob("*.csv")
    )
    files_meta: dict[str, dict[str, Any]] = {}
    for csv_file in csv_files:
        rel = _to_rel_posix(csv_file, project_root)
        df = pd.read_csv(csv_file)
        files_meta[rel] = {
            "sha256": _sha256_file(csv_file),
            "rows": int(len(df)),
            "bytes": int(csv_file.stat().st_size),
        }

    split_summary: dict[str, dict[str, Any]] = {}
    all_frames: dict[str, pd.DataFrame] = dict(manifests)
    for key in ("test_blur_7px", "test_blur_11px", "test_blur", "test_glare"):
        if key in stress_paths:
            sp = stress_paths[key]
            sp_abs = sp if sp.is_absolute() else (project_root / sp)
            if sp_abs.is_file():
                all_frames[key] = pd.read_csv(sp_abs)

    for split_name, frame in all_frames.items():
        by_class = {
            cls_name: int((frame["class_name"] == cls_name).sum())
            if "class_name" in frame.columns
            else int((frame["label"] == idx).sum())
            for idx, cls_name in enumerate(CLASS_NAMES)
        }
        by_source = {
            str(src): int(cnt) for src, cnt in frame["source"].value_counts().sort_index().items()
        }
        split_summary[split_name] = {
            "total": int(len(frame)),
            "unique_origin_ids": int(frame["origin_id"].nunique()),
            "by_class": by_class,
            "by_source": by_source,
        }

    raw_by_source = {
        str(src): {
            cls_name: int(
                ((raw_df["source"] == src) & (raw_df["class_name"] == cls_name)).sum()
            )
            for cls_name in CLASS_NAMES
        }
        for src in sorted(raw_df["source"].unique().tolist())
    }

    lock_payload = {
        "schema_version": "1.0",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": int(seed),
        "class_names": list(CLASS_NAMES),
        "raw_source_counts": raw_by_source,
        "splits": split_summary,
        "files": files_meta,
    }
    lock_path.write_text(json.dumps(lock_payload, indent=2), encoding="utf-8")
    print(f"[Lock] Wrote {lock_path} covering {len(files_meta)} CSV manifests")
    return lock_path


def _clean_generated_dirs(project_root: Path) -> None:
    """Safely remove previously generated data artifacts before a clean --build."""
    targets = [
        project_root / "data" / "processed" / "roi_224",
        project_root / "data" / "processed" / "train_aug_imgs",
        project_root / "data" / "processed" / "manifests",
        project_root / "data" / "stress_test",
    ]
    for target in targets:
        if target.exists():
            shutil.rmtree(target)


def build_all(project_root: Path, seed: int = 42) -> dict[str, Any]:
    """Execute full Wave 2 dataset acquisition, ROI extraction, split, stress test, and plots."""
    _clean_generated_dirs(project_root)

    neu_records = _extract_neu_det(project_root, max_per_class=300)
    sev_records = _extract_severstal(project_root, seed=seed, max_per_class=175)
    xsdd_records = _extract_xsdd(project_root, seed=seed, max_per_class=175)

    all_records = neu_records + sev_records + xsdd_records
    raw_df = pd.DataFrame(all_records, columns=MANIFEST_COLUMNS)

    manifests = _split_and_augment(all_records, project_root=project_root, seed=seed)

    prev_cwd = Path.cwd()
    try:
        os.chdir(project_root)
        stress_paths = generate_stress_sets(
            test_neu_csv=Path("data/processed/manifests/test_neu_clean.csv"),
            out_dir=Path("data/stress_test"),
            seed=seed,
        )
    finally:
        os.chdir(prev_cwd)

    lock_path = _write_manifest_lock(
        project_root=project_root,
        seed=seed,
        raw_df=raw_df,
        manifests=manifests,
        stress_paths=stress_paths,
    )
    _generate_figures_and_verify_sheet(
        project_root=project_root, raw_df=raw_df, manifests=manifests
    )

    return {
        "raw_total": len(raw_df),
        "lock_path": str(lock_path),
        "manifests": {k: len(v) for k, v in manifests.items()},
    }


def verify_all(project_root: Path) -> dict[str, Any]:
    """Verify NEU counts, split disjointness, zero origin_id leakage, image readability, and SHA256."""
    manifest_dir = project_root / "data" / "processed" / "manifests"
    lock_path = manifest_dir / "MANIFEST_LOCK.json"
    if not lock_path.is_file():
        raise FileNotFoundError(f"MANIFEST_LOCK.json not found at {lock_path}")

    lock_data = json.loads(lock_path.read_text(encoding="utf-8"))

    # 1. Verify SHA256 hashes and row counts for every locked CSV.
    for rel_path, meta in lock_data["files"].items():
        csv_path = project_root / rel_path
        if not csv_path.is_file():
            raise FileNotFoundError(f"Locked CSV missing: {csv_path}")
        actual_hash = _sha256_file(csv_path)
        if actual_hash != meta["sha256"]:
            raise ValueError(
                f"SHA256 mismatch for {rel_path}: expected {meta['sha256']}, got {actual_hash}"
            )
        df = pd.read_csv(csv_path)
        if len(df) != int(meta["rows"]):
            raise ValueError(
                f"Row count mismatch for {rel_path}: expected {meta['rows']}, got {len(df)}"
            )

    # 2. Verify NEU-DET ROI directory count == 1,800 (300/class).
    neu_dir = project_root / "data" / "processed" / "roi_224" / "neu_det"
    neu_pngs = list(neu_dir.rglob("*.png"))
    if len(neu_pngs) != 1800:
        raise ValueError(f"Expected 1800 NEU-DET ROI PNGs, found {len(neu_pngs)}")
    for cls_name in CLASS_NAMES:
        cls_cnt = len(list((neu_dir / cls_name).glob("*.png")))
        if cls_cnt != 300:
            raise ValueError(f"Expected 300 NEU PNGs for {cls_name}, found {cls_cnt}")

    # 3. Load all split manifests and check strict counts and zero origin_id overlap.
    required_splits = (
        "train_raw",
        "train_neu_raw",
        "train_aug",
        "train_neu_aug",
        "val",
        "test_neu_clean",
        "test_enriched",
    )
    dfs: dict[str, pd.DataFrame] = {}
    for split_name in required_splits:
        p = manifest_dir / f"{split_name}.csv"
        if not p.is_file():
            raise FileNotFoundError(f"Missing required manifest: {p}")
        df = pd.read_csv(p)
        if list(df.columns) != MANIFEST_COLUMNS:
            raise ValueError(
                f"Manifest {split_name}.csv columns mismatch: {list(df.columns)} vs {MANIFEST_COLUMNS}"
            )
        dfs[split_name] = df

    if len(dfs["test_neu_clean"]) != 360:
        raise ValueError(
            f"Expected test_neu_clean == 360 rows, found {len(dfs['test_neu_clean'])}"
        )
    for cls_idx in range(len(CLASS_NAMES)):
        cnt = int((dfs["test_neu_clean"]["label"] == cls_idx).sum())
        if cnt != 60:
            raise ValueError(f"Expected 60 test_neu_clean samples for class {cls_idx}, found {cnt}")

    if not set(dfs["train_neu_raw"]["origin_id"]).issubset(set(dfs["train_raw"]["origin_id"])):
        raise ValueError("train_neu_raw is not a strict subset of train_raw")
    if set(dfs["train_aug"]["origin_id"]) != set(dfs["train_raw"]["origin_id"]):
        raise ValueError("train_aug origin_ids do not match train_raw origin_ids")
    if set(dfs["train_neu_aug"]["origin_id"]) != set(dfs["train_neu_raw"]["origin_id"]):
        raise ValueError("train_neu_aug origin_ids do not match train_neu_raw origin_ids")

    train_ids = set(dfs["train_aug"]["origin_id"]).union(set(dfs["train_raw"]["origin_id"]))
    val_ids = set(dfs["val"]["origin_id"])
    test_neu_ids = set(dfs["test_neu_clean"]["origin_id"])
    test_enr_ids = set(dfs["test_enriched"]["origin_id"])

    disjoint_groups = [
        ("train*", train_ids),
        ("val", val_ids),
        ("test_neu_clean", test_neu_ids),
        ("test_enriched", test_enr_ids),
    ]
    for i in range(len(disjoint_groups)):
        for j in range(i + 1, len(disjoint_groups)):
            name_a, ids_a = disjoint_groups[i]
            name_b, ids_b = disjoint_groups[j]
            overlap = ids_a.intersection(ids_b)
            if overlap:
                raise ValueError(
                    f"Data leakage detected: {len(overlap)} shared origin_ids between {name_a} and {name_b}"
                )

    # 4. Verify stress test manifests derive strictly from test_neu_clean.
    stress_dir = project_root / "data" / "stress_test"
    for stress_name in ("test_blur_7px.csv", "test_blur_11px.csv", "test_blur.csv", "test_glare.csv"):
        sp = stress_dir / stress_name
        if not sp.is_file():
            raise FileNotFoundError(f"Missing stress manifest: {sp}")
        sdf = pd.read_csv(sp)
        if not set(sdf["origin_id"]).issubset(test_neu_ids):
            raise ValueError(f"Stress manifest {stress_name} has origin_id outside test_neu_clean")
        dfs[stress_name] = sdf

    # 5. Verify every unique referenced image path exists and is readable at shape (224, 224).
    all_filepaths: set[str] = set()
    for df in dfs.values():
        all_filepaths.update(df["filepath"].astype(str).tolist())

    for rel_fp in sorted(all_filepaths):
        img_path = project_root / rel_fp
        if not img_path.is_file():
            raise FileNotFoundError(f"Referenced image file missing: {img_path}")
        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Unreadable image file: {img_path}")
        if img.shape != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(
                f"Unexpected image shape for {rel_fp}: expected ({IMAGE_SIZE}, {IMAGE_SIZE}), got {img.shape}"
            )

    # 6. Verify required report figures exist.
    for fig_name in ("fig03_dataset_distribution_enrichment.png", "fig02_preprocessing_fusion_grid.png"):
        fig_path = project_root / "reports" / "figures" / fig_name
        if not fig_path.is_file() or fig_path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty figure: {fig_path}")

    summary = {
        "status": "PASS",
        "neu_roi_count": len(neu_pngs),
        "unique_images_verified": len(all_filepaths),
        "locked_csv_files": len(lock_data["files"]),
        "zero_leakage_overlap": 0,
        "split_counts": {k: int(len(v)) for k, v in dfs.items()},
    }
    print("[Verify] PASS:", json.dumps(summary, indent=2))
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and verify Wave 2 multi-source steel defect ROIs and manifests."
    )
    parser.add_argument("--build", action="store_true", help="Acquire data, build splits, stress sets, and figures.")
    parser.add_argument("--verify", action="store_true", help="Verify ROI counts, zero leakage, image shapes, and SHA256 lock.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible selection and splits.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Project root directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if not args.build and not args.verify:
        raise SystemExit("Specify at least one of --build or --verify.")
    root = args.project_root.resolve()
    if args.build:
        build_all(project_root=root, seed=args.seed)
    if args.verify:
        verify_all(project_root=root)


if __name__ == "__main__":
    main()
