"""GPU-only entry point for the pinned MobileViT-S Colab notebook."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import yaml

from src.datasets.roi_extractor import verify_all
from src.datasets.steel_dataset import build_dataloaders
from src.engine.epoch_checkpoint import atomic_file, export_epoch, load_last, save_json
from src.engine.trainer import run_experiment
from src.evaluation.metrics import evaluate_checkpoint
from src.evaluation.plots import plot_confusion_matrices, plot_learning_curves

SIZES = {"val": 342, "test_neu_clean": 360, "test_enriched": 210,
         "test_blur": 720, "test_glare": 360}


def experiment_config(smoke: bool) -> dict:
    cfg = yaml.safe_load((ROOT / "configs/mobilevit_s.yaml").read_text(encoding="utf-8"))
    # Refuse to silently inherit the other branch's defaults or a local CLI override.
    expected = {
        "pretrained": False, "epochs": 80, "batch_size": 16, "seeds": [42],
        "input_mode": "fusion_3ch", "num_classes": 6, "image_size": 224,
        "use_enriched_train": True, "use_offline_aug": True,
        "cache_in_ram": False, "num_workers": 0, "early_stopping_patience": 0,
        "manifest_dir": "data/processed/manifests", "learning_rate": 0.001,
        "weight_decay": 0.0005, "warmup_epochs": 5, "eta_min": 0.00001,
        "dropout": 0.2, "label_smoothing": 0.05, "grad_clip_norm": 2.0,
    }
    if cfg != expected:
        raise ValueError("Unexpected MobileViT-S recipe. Restore the notebook's pinned checkout.")
    lock = ROOT / cfg["manifest_dir"] / "MANIFEST_LOCK.json"
    cfg.update(
        model_name="mobilevit_s", run_type="smoke" if smoke else "full",
        checkpoint_every_epoch=True, optimizer="AdamW", scheduler="LambdaLR-warmup-cosine",
        loss="CrossEntropyLoss", amp="float16", initial_scale=1024.0,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        manifest_lock_sha256=hashlib.sha256(lock.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        torch=str(torch.__version__), timm=str(timm.__version__), opencv=cv2.__version__,
    )
    if smoke:
        cfg.update(epochs=2, smoke_batches=2)
    return cfg


def export_report(report: dict, history: dict, directory: Path) -> None:
    """Export percentages, full per-class metrics and plots with the repository's helpers."""
    splits = report["splits"]
    if {k: v["num_samples"] for k, v in splits.items()} != SIZES:
        raise ValueError("Evaluation split inventory differs from the locked benchmark")
    rows = []
    for name, metrics in splits.items():
        rows.append({"split": name, **{key: metrics[key] for key in (
            "num_samples", "accuracy", "macro_f1", "macro_precision", "macro_recall",
        )}})
        for field in ("labels", "preds", "logits", "embeddings"):
            metrics.pop(field, None)
        for key, value in list(metrics.items()):
            if isinstance(value, np.ndarray):
                metrics[key] = value.tolist()
    report["units"] = "Split metrics in percent. Checkpoint val_macro_f1_ckpt is a fraction."
    report["evaluation_device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    save_json(directory / "evaluation.json", report)
    frame = pd.DataFrame(rows)
    with atomic_file(directory / "metrics.csv") as handle:
        handle.write(frame.to_csv(index=False).encode())
    print(frame.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    plot_learning_curves({"MobileViT-S": [history]}, directory / "curves.png",
                         title="MobileViT-S | Training and validation | Seed 42", dpi=160)
    for group, left, right in (
        ("clean", "test_neu_clean", "test_enriched"), ("stress", "test_blur", "test_glare"),
    ):
        plot_confusion_matrices(
            np.asarray(splits[left]["confusion_matrix"]), np.asarray(splits[right]["confusion_matrix"]),
            directory / f"confusion_{group}.png", class_names=report["class_names"],
            left_title=left, right_title=right, title="MobileViT-S | Row-normalized confusion matrices",
            highlight_pairs=[], dpi=160,
        )


def evaluate(directory: Path, cfg: dict) -> None:
    state = load_last(directory, cfg)
    if cfg["run_type"] != "full" or state["epoch"] != cfg["epochs"] or state["epoch"] != 80:
        raise ValueError("Test evaluation requires the completed 80-epoch run.")
    # Use the validation winner embedded in last even after an interrupted export.
    export_epoch(directory, state, write_best=True)
    best = state["best_checkpoint"]
    loaders, _ = build_dataloaders(
        manifest_dir=cfg["manifest_dir"], batch_size=cfg["batch_size"],
        input_mode=best["input_mode"], cache_in_ram=False,
        norm_stats={"mean": best["norm_mean"], "std": best["norm_std"]},
    )
    loaders.pop("train", None)
    print(f"Evaluating validation winner from epoch {best['best_epoch']}", flush=True)
    report = evaluate_checkpoint(str(directory / "best.pth"), loaders, device="cuda")
    export_report(report, state["history"], directory)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "start", "resume", "evaluate"))
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    os.chdir(ROOT)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Select a GPU runtime in Colab and reconnect.")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    smoke = args.action == "smoke"
    cfg = experiment_config(smoke)
    if args.action in ("start", "smoke") and directory.exists() and any(directory.iterdir()):
        raise FileExistsError("Output exists. Use resume for the full run or choose a fresh directory.")
    if args.action in ("resume", "evaluate") and not (directory / "last.pth").is_file():
        raise FileNotFoundError(f"Missing {directory / 'last.pth'}. Check Drive and the run name.")
    print(f"MobileViT-S | {args.action} | {torch.cuda.get_device_name(0)} | {directory}", flush=True)
    verification = verify_all(ROOT)
    if args.action == "evaluate":
        evaluate(directory, cfg)
        return
    arguments = ("mobilevit_s", 42, cfg, str(directory))
    if smoke:
        # Deliberately interrupt after the first short epoch, then reconstruct all objects.
        run_experiment(*arguments, stop_after_epoch=1)
        if load_last(directory, cfg)["epoch"] != 1:
            raise RuntimeError("First smoke checkpoint was not saved")
        run_experiment(*arguments, resume=True)
    else:
        run_experiment(*arguments, resume=args.action == "resume")
    state = load_last(directory, cfg)
    if state["epoch"] != cfg["epochs"] or not state["scaler_state_dict"]:
        raise RuntimeError("Final epoch or CUDA AMP state missing")
    best = torch.load(directory / "best.pth", weights_only=True, map_location="cpu")
    embedded = state["best_checkpoint"]
    if best["best_epoch"] != embedded["best_epoch"] or any(
        not torch.equal(best["model_state_dict"][key], value)
        for key, value in embedded["model_state_dict"].items()
    ):
        raise RuntimeError("Inconsistent best epoch")
    if smoke and state["history"]["lrs"] != [0.0002, 0.0004]:
        raise RuntimeError("Scheduler did not resume at the expected warmup step")
    info = {
        "action": args.action, "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
        "python": sys.version, "pandas": pd.__version__, "numpy": np.__version__,
        "verified_data": verification, "epoch": state["epoch"], "best_epoch": best["best_epoch"],
    }
    save_json(directory / "run.json", info)
    print(f"PASS | {state['epoch']} epochs | best epoch {best['best_epoch']} | {directory}", flush=True)


if __name__ == "__main__":
    main()
