"""Verify the benchmark contract and package only the three final validation winners."""

from __future__ import annotations

import hashlib
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.engine.epoch_checkpoint import atomic_file, load_last, save_json, save_torch
from src.models.factory import build_model
from src.models.mobilevit_s_variants import VARIANTS

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {
    "test_neu_clean": "NEU sạch", "test_enriched": "Enriched",
    "test_blur_7px": "Nhòe 7 px", "test_blur_11px": "Nhòe 11 px",
    "test_blur": "Nhòe gộp", "test_glare": "Chói",
}


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


@torch.inference_mode()
def verify_model(path: Path, seed: int, model_name: str = "mobilevit_s") -> None:
    best = torch.load(path, weights_only=True, map_location="cpu")
    if best["seed"] != seed or best["model_name"] != model_name or model_name not in VARIANTS.values():
        raise ValueError(f"Checkpoint seed/model mismatch: {path}")
    model = build_model(model_name, **best.get("model_kwargs", {})).eval()
    model.load_state_dict(best["model_state_dict"], strict=True)
    inputs = torch.linspace(-1, 1, 2 * 3 * 224 * 224).reshape(2, 3, 224, 224)
    for output, shape in ((model(inputs), (2, 6)), (model.extract_features(inputs), (2, 640))):
        if output.shape != shape or not torch.isfinite(output).all():
            raise ValueError(f"Invalid model output, expected {shape} in {path}")


def check_history(history: dict, best: dict) -> None:
    for key in ("train_loss", "val_loss", "val_f1", "lrs"):
        if len(history[key]) != 80 or not all(map(math.isfinite, history[key])):
            raise ValueError(f"Expected 80 finite values in {key}")
    winner = 0
    for i, lr in enumerate(history["lrs"]):
        expected = (0.001 * (i + 1) / 5 if i < 5 else
                    1e-5 + 0.00099 * (1 + math.cos(math.pi * (i - 5) / 75)) / 2)
        if not math.isclose(lr, expected, abs_tol=1e-12):
            raise ValueError(f"Unexpected LR at epoch {i + 1}")
        diff = history["val_f1"][i] - history["val_f1"][winner]
        if diff > 1e-5 or (abs(diff) <= 1e-5 and history["val_loss"][i] < history["val_loss"][winner]):
            winner = i
    if winner + 1 != best["best_epoch"] or history["val_f1"][winner] != best["val_macro_f1"]:
        raise ValueError("Validation winner does not match history")


def stage_seed(root: Path, cfg: dict) -> None:
    seed = cfg["seed"]
    folder = root / f"seed{seed}"
    state = load_last(folder, cfg)
    best = state["best_checkpoint"]
    if (cfg["run_type"] != "full" or cfg["batch_size"] != 32 or state["epoch"] != 80
            or best["seed"] != seed or not state["scaler_state_dict"]):
        raise ValueError("Expected a complete 80-epoch AMP run for this seed at batch 32")
    check_history(state["history"], best)
    out = root / "handoff"
    out.mkdir(exist_ok=True)
    model_name = cfg["model_name"]
    name = f"{model_name}_seed{seed}"
    path = out / f"{name}.pth"
    save_torch(path, best)
    verify_model(path, seed, model_name)
    save_json(out / f"{name}_history.json", {
        "model_name": model_name, "seed": seed, "epoch": 80, "best_epoch": best["best_epoch"],
        "best_val_macro_f1": best["val_macro_f1"], **state["history"],
    })
    print(f"{name} verified | 80 epochs | strict=True | logits (2,6) | features (2,640)", flush=True)


def analysis(reports: list[dict], runs: list[dict]) -> str:
    def values(split, key="macro_f1"):
        return np.array([r["splits"][split][key] for r in reports])

    def score(split, key):
        data = values(split, key)
        return f"{data.mean():.2f} ± {data.std(ddof=1):.2f}"

    rows = ["| Tập test | Accuracy (%) | Macro-F1 (%) |", "|---|---:|---:|"]
    for name, label in SPLITS.items():
        rows.append(f"| {label} | {score(name, 'accuracy')} | {score(name, 'macro_f1')} |")
    clean = values("test_neu_clean").mean()
    blur = values("test_blur").mean()
    difference = values("test_blur_11px").mean() - values("test_blur_7px").mean()
    strengths = max(SPLITS, key=lambda k: values(k).mean())
    weakness = min(SPLITS, key=lambda k: values(k).mean())
    classes = reports[0]["class_names"]
    cm = sum(np.asarray(r["splits"][weakness]["confusion_matrix"]) for r in reports)
    errors = ["| Lớp thật | F1 trung bình (%) | Nhầm nhiều nhất | Lượt nhầm / tổng lượt |",
              "|---|---:|---|---:|"]
    for i, label in enumerate(classes):
        row = cm[i].copy()
        n = row.sum()
        row[i] = 0
        j = int(row.argmax())
        f1 = np.mean([r["splits"][weakness]["per_class_f1"][label] for r in reports])
        target = classes[j] if row[j] else "Không có"
        errors.append(f"| {label} | {f1:.2f} | {target} | {row[j]} / {n} |")
    epochs = ", ".join(f"{r['seed']} → {r['best_epoch']}" for r in reports)
    fallback = [str(r["seed"]) for r in runs if r["oom_fallback"]]
    batch = ("Sau lỗi CUDA OOM, seed " + ", ".join(fallback) +
             " dùng hai vi lô 16. BatchNorm khi đó tính thống kê riêng trên 16 ảnh."
             if fallback else "Cả ba lượt dùng batch vật lý 32.")
    name = reports[0].get("model_name", "mobilevit_s")
    architecture = {
        VARIANTS["v1"]: "V1 · Kiến trúc gốc.",
        VARIANTS["v2"]: "V2 · SE sau ba khối MobileViT.",
        VARIANTS["v3"]: "V3 · Nhánh dư đa tỉ lệ 3 × 3 và 5 × 5 sau ba khối MobileViT.",
        VARIANTS["v4"]: "V4 · Nhánh dư đa tỉ lệ 3 × 3 và 5 × 5 rồi SE sau ba khối MobileViT.",
    }[name]
    return f"""# MobileViT-S trên sáu lớp khuyết tật bề mặt thép

{architecture}

Các khối MV2 mở rộng số kênh, dùng tích chập theo từng kênh để nhận dạng kết cấu cục bộ
rồi chiếu về số kênh thấp hơn. Trong khối MobileViT, tích chập 3 × 3 và 1 × 1 tạo bản đồ
đặc trưng. Unfold gom các vị trí có cùng tọa độ tương đối trong các mảnh 2 × 2 thành
chuỗi. Transformer dùng self-attention trên từng chuỗi để liên hệ các vùng xa nhau.
Fold khôi phục bố cục không gian. Khối ghép kết quả với đặc trưng đầu vào và dùng
tích chập để kết hợp thông tin cục bộ với ngữ cảnh toàn ảnh. Sau pooling, vector
640 chiều đi vào bộ phân loại sáu lớp.

Mỗi seed khởi tạo ngẫu nhiên và học 80 epoch trên 6.600 ảnh sau tăng cường từ 1.938 ROI
gốc. Ba kênh gồm ảnh xám, CLAHE và độ lớn gradient Sobel. {batch} Các cặp seed → epoch
được chọn theo Macro-F1 validation là {epochs}. Bảng ghi trung bình ± độ lệch chuẩn mẫu
trên cùng các tập ảnh qua ba seed. Độ lệch chuẩn phản ánh biến thiên giữa lần huấn luyện.

{chr(10).join(rows)}

Macro-F1 cao nhất trên **{SPLITS[strengths]}**, thấp nhất trên **{SPLITS[weakness]}**.
Chênh lệch giữa nhòe gộp và NEU sạch là {blur-clean:+.2f} điểm phần trăm.
Khi độ dài nhòe chuyển từ 7 lên 11 px, mức thay đổi là {difference:+.2f} điểm.
Nhòe có thể làm mất biên nhỏ trong kênh Sobel. Cần thí nghiệm loại bỏ từng kênh để
xác định mức đóng góp của chúng. Enriched gồm 140 ROI Severstal và 70 ảnh X-SDD.
Nhòe và chói được tạo từ cùng 360 ảnh NEU sạch. Nhòe gộp chứa cả hai mức nhòe,
nên không lấy trung bình chung sáu dòng để xếp hạng.

## Lỗi từng lớp trên tập {SPLITS[weakness]}

Cột cuối đếm số dự đoán sai sang lớp phổ biến nhất trên tổng lượt dự đoán của lớp thật
qua cả ba seed. Mỗi ảnh được đánh giá ba lần.

{chr(10).join(errors)}
"""


def comparison(frame: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Compare a completed run to V1 using matched seeds and percentage points."""
    folder = ROOT / "reports/mobilevit_s/full_bs32_3seeds_v1"
    original = read(folder / "environment.json")
    for key in ("seeds", "epochs", "batch_size", "pretrained", "input_mode", "manifest_lock_sha256",
                "optimizer", "learning_rate", "weight_decay", "scheduler", "eta_min", "warmup_epochs",
                "amp", "label_smoothing", "early_stopping_patience", "image_size", "timm"):
        if cfg[key] != original[key]:
            raise ValueError(f"Cannot compare runs with different {key}")
    base = pd.read_csv(folder / "metrics.csv")
    keys = ["seed", "split", "num_samples"]
    pairs = frame.merge(base, on=keys, suffixes=("_new", "_v1"), validate="one_to_one")
    if len(pairs) != len(frame) or len(pairs) != len(base) or len(pairs) != 21:
        raise ValueError("Incomplete V1 pairing")
    for field in ("macro_f1", "accuracy"):
        pairs[field + "_delta_pp"] = pairs[field + "_new"] - pairs[field + "_v1"]
    return pairs


def package_results(root: Path, cfg: dict, sizes: dict) -> None:
    out = root / "handoff"
    model_name = cfg["model_name"]
    reports, runs, rows, files = [], [], [], []
    for seed in cfg["seeds"]:
        folder = root / f"seed{seed}"
        report, run = read(folder / "evaluation.json"), read(folder / "run.json")
        base = f"{model_name}_seed{seed}"
        history = read(out / f"{base}_history.json")
        if (report.get("model_name", "mobilevit_s") != model_name
                or history.get("model_name", "mobilevit_s") != model_name
                or report["seed"] != seed or run["seed"] != seed or run["epoch"] != 80
                or report["best_epoch"] != history["best_epoch"] or run["best_epoch"] != history["best_epoch"]
                or report["val_macro_f1_ckpt"] != history["best_val_macro_f1"]
                or {k: v["num_samples"] for k, v in report["splits"].items()} != sizes):
            raise ValueError(f"Inconsistent benchmark results for seed {seed}")
        reports.append(report)
        runs.append(run)
        files.extend([f"{base}.pth", f"{base}_history.json", f"{base}_evaluation.json"])
        report["checkpoint_path"] = f"{base}.pth"
        save_json(out / files[-1], report)
        for split, scores in report["splits"].items():
            rows.append({"seed": seed, "split": split, **{k: scores[k] for k in
                         ("num_samples", "accuracy", "macro_f1", "macro_precision", "macro_recall")}})
    save_json(out / "environment.json", {**cfg, "runs": runs})
    source = Path("src/models/mobilevit_s.py")
    (out / source).parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    summary = frame.groupby("split", sort=False)[["accuracy", "macro_f1", "macro_precision", "macro_recall"]]
    stats = summary.agg(["mean", "std"])
    stats.columns = ["_".join(col) for col in stats.columns]
    exports = {
        source.as_posix(): (ROOT / source).read_bytes(),
        "analysis.md": analysis(reports, runs).encode(),
        "metrics.csv": frame.to_csv(index=False).encode(),
        "summary.csv": stats.to_csv().encode(),
    }
    if model_name != VARIANTS["v1"]:
        variant_source = Path("src/models/mobilevit_s_variants.py")
        exports[variant_source.as_posix()] = (ROOT / variant_source).read_bytes()
        paired = comparison(frame, cfg)
        exports["vs_v1.csv"] = paired.to_csv(index=False).encode()
        print("Mean changes from V1 (percentage points)")
        print(paired.groupby("split")[["macro_f1_delta_pp", "accuracy_delta_pp"]].mean().round(3))
    for name, data in exports.items():
        with atomic_file(out / name) as handle:
            handle.write(data)
        files.append(name)
    files.append("environment.json")
    with atomic_file(out / "SHA256SUMS") as handle:
        for name in files:
            digest = hashlib.sha256((out / name).read_bytes()).hexdigest()
            handle.write(f"{digest}  {name}\n".encode())
    destination = root / f"{model_name}_bs32.zip"
    with atomic_file(destination) as handle:
        with zipfile.ZipFile(handle, "w", zipfile.ZIP_STORED) as archive:
            for name in files + ["SHA256SUMS"]:
                archive.write(out / name, name)
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise IOError("Invalid handoff ZIP")
    print(stats.round(3).to_string())
