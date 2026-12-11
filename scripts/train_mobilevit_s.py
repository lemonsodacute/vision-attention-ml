"""Train MobileViT-S on the repository's locked six-class benchmark.

Examples (from the repository root)::

    python scripts/train_mobilevit_s.py --epochs 2 --save-dir runs/mobilevit_smoke --skip-eval
    python scripts/train_mobilevit_s.py --epochs 80 --save-dir runs/mobilevit_main
    python scripts/train_mobilevit_s.py --epochs 80 --save-dir runs/mobilevit_main --resume

The two-epoch smoke run uses real data and a separate output directory. It is
not a continuation of, or a replacement for, the full 80-epoch experiment.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODEL_NAME = "mobilevit_s"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/mobilevit_s.yaml")
    parser.add_argument("--epochs", type=int, help="Total planned epochs, unchanged when resuming.")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seeds", type=int, nargs="+", help="Model seeds; dataset splits stay locked.")
    parser.add_argument("--save-dir", type=Path, default=PROJECT_ROOT / "runs/mobilevit_s")
    parser.add_argument("--resume", action="store_true", help="Continue each existing *_last.pth checkpoint.")
    parser.add_argument("--skip-eval", action="store_true", help="Skip post-training test metrics and profiling.")
    return parser.parse_args()


def _write_json(path: Path, value: Any) -> None:
    """Replace JSON only after the complete new payload has been written."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def _software_versions() -> dict[str, str]:
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for package in (
        "torch", "torchvision", "timm", "numpy", "pandas", "scikit-learn",
        "opencv-python-headless", "PyYAML", "datasets", "huggingface-hub", "thop",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _validate_config(config: dict[str, Any]) -> None:
    if int(config.get("image_size", 224)) != 224:
        raise ValueError("This benchmark loader uses 224x224 images. Keep image_size: 224.")
    if int(config.get("num_classes", 6)) != 6:
        raise ValueError("This benchmark uses the repository's six defect classes. Keep num_classes: 6.")
    if config.get("pretrained", False):
        raise ValueError("This comparison is trained from scratch. Keep pretrained: false.")
    if config.get("input_mode", "fusion_3ch") != "fusion_3ch":
        raise ValueError("Use input_mode: fusion_3ch for this comparison with Kien's pipeline.")
    if not config.get("use_enriched_train", True) or not config.get("use_offline_aug", True):
        raise ValueError("This runner expects the enriched, augmented training manifests.")
    if int(config.get("epochs", 0)) <= 0 or int(config.get("batch_size", 0)) <= 0:
        raise ValueError("epochs and batch_size must be positive integers.")
    if int(config.get("num_workers", 0)) < 0:
        raise ValueError("num_workers must not be negative.")
    manifest_dir = Path(str(config.get("manifest_dir", "data/processed/manifests")))
    if not manifest_dir.is_absolute():
        manifest_dir = PROJECT_ROOT / manifest_dir
    expected = PROJECT_ROOT / "data/processed/manifests"
    if manifest_dir.resolve() != expected.resolve():
        raise ValueError("Use the repository's locked data/processed/manifests directory for this benchmark.")
    config["manifest_dir"] = str(manifest_dir.resolve())
    config.pop("resume_path", None)
    config["checkpoint_every_epoch"] = True
    config["verbose"] = True


def _save_evaluation(evaluation: dict[str, Any], destination: Path, stem: str) -> dict[str, Any]:
    """Keep readable metrics in JSON and numerical predictions/features in NPZ."""
    import numpy as np

    arrays: dict[str, Any] = {}
    summary = {key: value for key, value in evaluation.items() if key != "splits"}
    summary["metric_units"] = "accuracy, precision, recall and F1 are percentages (0-100)"
    summary["profiling_note"] = (
        "flops_g is the existing repository THOP MAC estimate; attention operators may be undercounted. "
        "Latency is specific to the recorded runtime hardware."
    )
    summary["splits"] = {}
    for split, values in evaluation["splits"].items():
        metrics: dict[str, Any] = {}
        for key, value in values.items():
            if key in ("logits", "preds", "labels", "embeddings"):
                arrays[f"{split}__{key}"] = value
            else:
                metrics[key] = value.tolist() if isinstance(value, np.ndarray) else value
        summary["splits"][split] = metrics
    array_path = destination / f"{stem}_evaluation_arrays.npz"
    with array_path.with_suffix(".npz.tmp").open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(array_path.with_suffix(".npz.tmp"), array_path)
    summary["arrays_path"] = str(array_path)
    _write_json(destination / f"{stem}_evaluation.json", summary)
    return summary


def main() -> None:
    args = parse_args()
    import torch
    import yaml

    from src.datasets.roi_extractor import verify_all
    from src.datasets.steel_dataset import build_dataloaders
    from src.engine.trainer import run_experiment
    from src.evaluation.metrics import aggregate_seed_results, evaluate_checkpoint

    # Resolve user paths before moving to the repository root (manifest paths are relative to it).
    config_path = args.config.expanduser().resolve()
    save_dir = args.save_dir.expanduser().resolve()
    os.chdir(PROJECT_ROOT)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("The configuration must be a YAML mapping.")
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    seeds = args.seeds if args.seeds is not None else config.get("seeds", [42])
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("Provide one or more distinct seeds.")
    seeds = [int(seed) for seed in seeds]
    if len(set(seeds)) != len(seeds) or any(seed < 0 or seed >= 2**32 for seed in seeds):
        raise ValueError("Seeds must be distinct integers in [0, 2**32).")
    config["seeds"] = seeds
    _validate_config(config)

    prefix = f"{config['checkpoint_tag']}_" if config.get("checkpoint_tag") else ""
    stems = {seed: f"{prefix}{MODEL_NAME}_seed{seed}" for seed in seeds}
    found_resume = False
    for seed, stem in stems.items():
        existing = list(save_dir.glob(f"{stem}_*")) if save_dir.exists() else []
        last_path = save_dir / f"{stem}_last.pth"
        if existing and not args.resume:
            raise FileExistsError(
                f"Artifacts for seed {seed} already exist in {save_dir}. "
                "Use --resume with the same configuration, or choose a new --save-dir."
            )
        if args.resume and existing and not last_path.is_file():
            raise FileNotFoundError(
                f"No resumable checkpoint at {last_path}. A best checkpoint alone cannot resume training. "
                "Keep these files and use a new --save-dir to restart."
            )
        found_resume = found_resume or last_path.is_file()
    if args.resume and not found_resume:
        raise FileNotFoundError("--resume was requested, but none of the selected seeds has a *_last.pth checkpoint.")

    print("[Data] Verifying locked manifests, source separation and every real image...", flush=True)
    data_verification = verify_all(PROJECT_ROOT)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hardware = torch.cuda.get_device_name(0) if device == "cuda" else platform.processor() or "CPU"
    print(f"[Model] MobileViT-S | from scratch | six classes | 224x224 | fusion_3ch", flush=True)
    print(f"[Run] {config['epochs']} total epochs | batch {config['batch_size']} | seeds {seeds}", flush=True)
    print(f"[Device] {device}: {hardware}", flush=True)
    if device == "cpu":
        print("[Info] CPU training can be slow. The supplied Colab notebook requires a GPU.", flush=True)
    print(f"[Output] {save_dir}", flush=True)
    save_dir.mkdir(parents=True, exist_ok=True)
    versions = _software_versions()
    lock_path = PROJECT_ROOT / "data/processed/manifests/MANIFEST_LOCK.json"
    lock_sha256 = hashlib.sha256(lock_path.read_bytes()).hexdigest()
    evaluations: list[dict[str, Any]] = []

    for seed in seeds:
        stem = stems[seed]
        run_config = dict(config)
        last_path = save_dir / f"{stem}_last.pth"
        if args.resume and last_path.is_file():
            run_config["resume_path"] = str(last_path)
            print(f"[Resume] seed {seed}: {last_path}", flush=True)
        else:
            print(f"[Start] seed {seed}: new training run", flush=True)

        metadata = {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "model_name": MODEL_NAME,
            "seed": seed,
            "config": run_config,
            "config_source": str(config_path),
            "git_commit": _git_commit(),
            "software_versions": versions,
            "device": device,
            "hardware": hardware,
            "manifest_lock_sha256": lock_sha256,
            "data_verification": data_verification,
            "resume_requested": bool(args.resume),
        }
        # Each invocation retains a distinct record, including resumed invocations.
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        _write_json(save_dir / f"{stem}_run_{stamp}.json", metadata)
        result = run_experiment(MODEL_NAME, seed, run_config, str(save_dir))
        _write_json(save_dir / f"{stem}_result.json", result)
        print(
            f"[Saved] best epoch {result['best_epoch']}; "
            f"validation Macro-F1 = {100.0 * result['val_macro_f1']:.2f}%", flush=True,
        )
        print(f"[Saved] best weights: {result['checkpoint_path']}", flush=True)
        print(f"[Saved] resume checkpoint: {last_path}", flush=True)

        if not args.skip_eval:
            print("[Evaluate] Loading best weights; test metrics and hardware profiling follow...", flush=True)
            loaders, _ = build_dataloaders(
                manifest_dir=config["manifest_dir"],
                batch_size=int(config["batch_size"]),
                num_workers=int(config.get("num_workers", 0)),
                input_mode=config["input_mode"],
                use_enriched_train=True,
                use_offline_aug=True,
                seed=seed,
                norm_stats=result["norm_stats"],
            )
            loaders.pop("train", None)
            gc.collect()
            evaluation = evaluate_checkpoint(result["checkpoint_path"], loaders, device=device)
            summary = _save_evaluation(evaluation, save_dir, stem)
            evaluations.append(summary)
            for split, metrics in summary["splits"].items():
                print(
                    f"  {split}: accuracy {metrics['accuracy']:.2f}% | "
                    f"Macro-F1 {metrics['macro_f1']:.2f}% | n={metrics['num_samples']}", flush=True,
                )
            del loaders, evaluation
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if evaluations:
        split_names = sorted(set.intersection(*(set(item["splits"]) for item in evaluations)))
        aggregation = {
            "seeds": seeds,
            "note": "Sample standard deviation is zero for a single seed; use all three seeds for a variability estimate.",
            "splits": {split: aggregate_seed_results(evaluations, split_name=split) for split in split_names},
        }
        seed_tag = "_".join(str(seed) for seed in seeds)
        _write_json(save_dir / f"mobilevit_s_seeds_{seed_tag}_summary.json", aggregation)
    print("[Done] Training artifacts have been saved. Smoke-run metrics are not final benchmark results.", flush=True)


if __name__ == "__main__":
    main()
