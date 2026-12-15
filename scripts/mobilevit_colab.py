"""Run the locked, three-seed MobileViT-S benchmark on a Colab T4."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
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
from src.datasets.steel_dataset import SteelDefectDataset, build_dataloaders
from src.engine.epoch_checkpoint import atomic_file, export_epoch, load_last, save_json
from src.engine.trainer import run_experiment
from src.evaluation.metrics import evaluate_checkpoint
from src.evaluation.plots import plot_confusion_matrices, plot_learning_curves
from src.models.mobilevit_s_variants import VARIANTS

SEEDS = (42, 123, 2026)
SIZES = {"val": 342, "test_neu_clean": 360, "test_enriched": 210,
         "test_blur_7px": 360, "test_blur_11px": 360, "test_blur": 720, "test_glare": 360}


def source_commit() -> str:
    """A cached git archive has the same revision as the source checkout."""
    if (ROOT / ".git").exists():
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    commit = (ROOT / "SOURCE_COMMIT").read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Invalid cached revision")
    return commit


def experiment_config(smoke: bool, variant: str = "v1") -> dict:
    cfg = yaml.safe_load((ROOT / "configs/mobilevit_s.yaml").read_text(encoding="utf-8"))
    # Refuse to silently inherit the other branch's defaults or a local CLI override.
    expected = {
        "pretrained": False, "epochs": 80, "batch_size": 32, "seeds": list(SEEDS),
        "input_mode": "fusion_3ch", "num_classes": 6, "image_size": 224,
        "use_enriched_train": True, "use_offline_aug": True,
        "cache_in_ram": False, "num_workers": 0, "early_stopping_patience": 0,
        "manifest_dir": "data/processed/manifests", "learning_rate": 0.001,
        "weight_decay": 0.0005, "warmup_epochs": 5, "eta_min": 0.00001,
        "dropout": 0.2, "label_smoothing": 0.05, "grad_clip_norm": 2.0,
    }
    if cfg != expected:
        raise ValueError("Unexpected MobileViT-S recipe. Check the branch and YAML.")
    lock = ROOT / cfg["manifest_dir"] / "MANIFEST_LOCK.json"
    cfg.update(
        model_name=VARIANTS[variant], run_type="smoke" if smoke else "full",
        checkpoint_every_epoch=True, optimizer="AdamW", scheduler="LambdaLR-warmup-cosine",
        loss="CrossEntropyLoss", amp="float16", initial_scale=1024.0,
        commit=source_commit(),
        manifest_lock_sha256=hashlib.sha256(lock.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        torch=str(torch.__version__), timm=str(timm.__version__), opencv=cv2.__version__,
    )
    # Cache uint8 inputs in host RAM only on Colab, reusing the same train-only statistics.
    cfg["cache_in_ram"] = True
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
    title = report["model_name"].replace("mobilevit_s", "MobileViT-S").replace("_", " + ")
    plot_learning_curves({title: [history]}, directory / "curves.png",
                         title=f"{title} | Training and validation | Seed {report['seed']}", dpi=160)
    for group, left, right in (
        ("clean", "test_neu_clean", "test_enriched"), ("stress", "test_blur", "test_glare"),
    ):
        plot_confusion_matrices(
            np.asarray(splits[left]["confusion_matrix"]), np.asarray(splits[right]["confusion_matrix"]),
            directory / f"confusion_{group}.png", class_names=report["class_names"],
            left_title=left, right_title=right, title=f"{title} | Row-normalized confusion matrices",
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
    for name in ("test_blur_7px", "test_blur_11px"):
        dataset = SteelDefectDataset(
            ROOT / "data/stress_test" / f"{name}.csv", input_mode=best["input_mode"],
            norm_mean=best["norm_mean"], norm_std=best["norm_std"], cache_in_ram=False,
        )
        loaders[name] = torch.utils.data.DataLoader(dataset, batch_size=cfg["batch_size"])
    print(f"Evaluating validation winner from epoch {best['best_epoch']}", flush=True)
    report = evaluate_checkpoint(str(directory / "best.pth"), loaders, device="cuda")
    if cfg["model_name"] != VARIANTS["v1"]:
        # The existing metrics interface names THOP's unscaled MACs / 1e9 flops_g.
        report["macs_g"] = report.pop("flops_g")
    export_report(report, state["history"], directory)


def train_seed(directory: Path, cfg: dict, seed: int, verification: dict) -> None:
    """Restart only the unfinished epoch after a real CUDA OOM or a disconnected runtime."""
    smoke = cfg["run_type"] == "smoke"
    args = (cfg.get("model_name", VARIANTS["v1"]), seed, cfg, str(directory))
    marker = directory.with_name(directory.name + "_oom.json")
    last = directory / "last.pth"
    fallback = json.loads(marker.read_text()) if marker.exists() else None
    if last.exists():
        state = load_last(directory, cfg)
        if state["metadata"]["seed"] != seed:
            raise ValueError("Wrong seed in checkpoint")
        if state["epoch"] == cfg["epochs"]:
            export_epoch(directory, state, write_best=True)
            print(f"Seed {seed} already complete. Verified last.pth.", flush=True)
        del state
    else:
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Non-empty folder without last.pth: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)

    def attempt(chunk):
        if smoke and not last.exists():
            run_experiment(*args, stop_after_epoch=1, microbatch_size=chunk)
            if load_last(directory, cfg)["epoch"] != 1:
                raise RuntimeError("First smoke checkpoint was not saved")
        if not last.exists() or load_last(directory, cfg)["epoch"] < cfg["epochs"]:
            run_experiment(*args, resume=last.exists(), microbatch_size=chunk)

    try:
        attempt(16 if fallback else None)
    except torch.cuda.OutOfMemoryError:
        if fallback:
            raise
        fallback = {"seed": seed, "reason": "CUDA OOM at batch 32", "microbatch": 16,
                    "from_epoch": 1 + (load_last(directory, cfg)["epoch"] if last.exists() else 0)}
        save_json(marker, fallback)
    else:
        fallback = fallback or {}
    if fallback and (not last.exists() or load_last(directory, cfg)["epoch"] < cfg["epochs"]):
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Retry with effective batch 32 (16 x 2): {fallback}", flush=True)
        attempt(16)
    state = load_last(directory, cfg)
    cpu_check = smoke and cfg.get("amp") == "off" and not torch.cuda.is_available()
    if state["epoch"] != cfg["epochs"] or (not cpu_check and not state["scaler_state_dict"]):
        raise RuntimeError("Final epoch or CUDA AMP state missing")
    if smoke and state["history"]["lrs"] != [0.0002, 0.0004]:
        raise RuntimeError("Scheduler did not resume at the expected warmup step")
    best = torch.load(directory / "best.pth", weights_only=True, map_location="cpu")
    embedded = state["best_checkpoint"]
    if best["best_epoch"] != embedded["best_epoch"] or best["seed"] != seed:
        raise RuntimeError("Inconsistent seed or best epoch")
    torch.testing.assert_close(best["model_state_dict"], embedded["model_state_dict"], atol=0, rtol=0)
    info = {
        "seed": seed, "gpu": "cpu" if cpu_check else torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
        "python": sys.version, "pandas": pd.__version__, "numpy": np.__version__,
        "verified_data": verification, "epoch": state["epoch"], "best_epoch": best["best_epoch"],
        "oom_fallback": fallback or None,
    }
    save_json(directory / "run.json", info)
    print(f"Saved seed {seed} | {state['epoch']} epochs | best {best['best_epoch']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "sweep", "evaluate"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--variant", default="v1", choices=tuple(VARIANTS))
    parser.add_argument("--cpu-smoke", action="store_true", help="Local two-batch check only")
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    os.chdir(ROOT)
    smoke = args.action == "smoke"
    if args.cpu_smoke:
        if not smoke:
            parser.error("--cpu-smoke is only for smoke")
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        if torch.cuda.is_available():
            raise RuntimeError("Set CUDA_VISIBLE_DEVICES=-1 before launching CPU smoke")
    elif not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Select a Tesla T4 GPU runtime in Colab.")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cfg = experiment_config(smoke, args.variant)
    if args.cpu_smoke:
        cfg.update(cache_in_ram=False, batch_size=2, amp="off")
    verification = verify_all(ROOT)
    if smoke:
        if directory.exists():
            raise FileExistsError("Use a fresh smoke directory")
        train_seed(directory, cfg, SEEDS[0], verification)
        print(f"Smoke PASS | {cfg['model_name']} | batch {cfg['batch_size']} | save + resume", flush=True)
        return

    from scripts.mobilevit_handoff import package_results, stage_seed

    if (directory / "last.pth").exists():
        raise ValueError("Use a new parent folder for the three-seed benchmark")
    for seed in SEEDS:
        folder = directory / f"seed{seed}"
        config = {**cfg, "seed": seed}
        print(f"Seed {seed} | {folder}", flush=True)
        if args.action == "sweep":
            train_seed(folder, config, seed, verification)
        stage_seed(directory, config)
    # No test set is scored until all three validation winners are final.
    for seed in SEEDS:
        evaluate(directory / f"seed{seed}", {**cfg, "seed": seed})
    package_results(directory, cfg, SIZES)
    archive = directory / (cfg["model_name"] + "_bs32.zip")
    print(f"PASS | 3 x 80 epochs | {archive}", flush=True)


if __name__ == "__main__":
    main()
