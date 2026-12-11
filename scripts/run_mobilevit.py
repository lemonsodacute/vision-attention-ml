"""Train MobileViT-S with the project's locked multi-source manifests and evaluate it."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import yaml

from src.datasets.steel_dataset import build_dataloaders
from src.engine.trainer import run_experiment
from src.evaluation.metrics import evaluate_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/mobilevit_s.yaml")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--evaluate-only", type=Path, metavar="CHECKPOINT")
    parser.add_argument("--save-dir", type=Path, default=PROJECT_ROOT / "checkpoints/mobilevit_s")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    config["manifest_dir"] = str(PROJECT_ROOT / config["manifest_dir"])
    if args.epochs is not None:
        config["epochs"] = args.epochs
    seeds = [args.seed] if args.seed is not None else config["seeds"]
    torch.set_num_threads(4)
    print(f"PyTorch {torch.__version__}, CUDA available={torch.cuda.is_available()}", flush=True)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        checkpoint = args.evaluate_only
        if checkpoint is None:
            result = run_experiment("mobilevit_s", seed, config, str(args.save_dir))
            checkpoint = Path(result["checkpoint_path"])
        metadata = torch.load(checkpoint, map_location="cpu", weights_only=True)
        loaders, _ = build_dataloaders(
            manifest_dir=config["manifest_dir"],
            batch_size=int(config["batch_size"]),
            num_workers=int(config["num_workers"]),
            input_mode=metadata["input_mode"],
            use_enriched_train=bool(config["use_enriched_train"]),
            use_offline_aug=bool(config["use_offline_aug"]),
            norm_stats={"mean": metadata["norm_mean"], "std": metadata["norm_std"]},
            cache_in_ram=bool(config.get("cache_in_ram", True)),
        )
        evaluation = evaluate_checkpoint(str(checkpoint), loaders)
        # The existing evaluator also returns arrays for plots and embeddings.
        # Store scalar metrics and confusion matrices in a portable JSON report.
        for split in evaluation["splits"].values():
            for key in ("logits", "preds", "labels", "embeddings"):
                split.pop(key, None)
            for key, value in list(split.items()):
                if isinstance(value, np.ndarray):
                    split[key] = value.tolist()
        report_path = checkpoint.with_name(checkpoint.stem + "_evaluation.json")
        report_path.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
        print(json.dumps({
            "checkpoint": str(checkpoint),
            "evaluation": str(report_path),
            "metrics": {name: {key: values[key] for key in ("accuracy", "macro_f1")}
                        for name, values in evaluation["splits"].items()},
        }, indent=2), flush=True)
        if args.evaluate_only:
            break


if __name__ == "__main__":
    main()
