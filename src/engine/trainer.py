"""Standardized PyTorch training engine for fair multi-model comparison."""

from __future__ import annotations

import json
import math
import os
import random
from collections.abc import Iterable
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from src.datasets.steel_dataset import build_dataloaders
from src.datasets.transforms import CLASS_NAMES
from src.engine.epoch_checkpoint import (
    FORMAT, HISTORY_KEYS, capture_rng, export_epoch, load_last, restore_rng, save_torch,
)
from src.models.factory import build_model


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
    if model_name.startswith("mobilevit_s_"):
        return {"num_classes": num_classes, "dropout": dropout}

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
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    cuda_avail: bool,
    grad_clip_norm: float,
    microbatch_size: int | None = None,
) -> tuple[float, float, bool]:
    """Run one training epoch with AMP autocast, grad clipping, and step tracking."""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    stepped_in_epoch = False

    for images, targets in loader:
        optimizer.zero_grad(set_to_none=True)
        # Keep the original shuffled batch and update once, even for a short final batch.
        count = images.size(0)
        chunk = microbatch_size or count
        for start in range(0, count, chunk):
            x = images[start:start + chunk].to(device, non_blocking=cuda_avail)
            y = targets[start:start + chunk].to(device, non_blocking=cuda_avail)
            with torch.amp.autocast("cuda", enabled=cuda_avail):
                logits = model(x)
                loss = criterion(logits, y)
            scaled_loss = loss if len(y) == count else loss * (len(y) / count)
            scaler.scale(scaled_loss).backward()
            total_loss += float(loss.item()) * len(y)
            total_correct += int((logits.argmax(dim=1) == y).sum().item())
            total_samples += len(y)
        if grad_clip_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale_before:
            stepped_in_epoch = True

    return total_loss / total_samples, total_correct / total_samples, stepped_in_epoch


@torch.no_grad()
def _evaluate_epoch(
    model: nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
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
    *,
    resume: bool = False,
    stop_after_epoch: int | None = None,
    microbatch_size: int | None = None,
) -> dict[str, Any]:
    """Optionally persist each epoch. A pause never changes the planned LR schedule."""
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
    persistent = bool(config.get("checkpoint_every_epoch", False))
    save_path = Path(save_dir)
    if resume and not persistent:
        raise ValueError("Resume requires checkpoint_every_epoch")
    if stop_after_epoch is not None and (not persistent or not 1 <= stop_after_epoch <= epochs):
        raise ValueError("A planned pause requires epoch recovery and a valid epoch number")
    if persistent and (num_workers != 0 or early_stopping_patience != 0):
        raise ValueError("Epoch recovery requires num_workers=0 and disabled early stopping")
    if persistent and not resume and save_path.exists() and any(save_path.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {save_path}. Resume or choose a new directory.")
    state = load_last(save_path, config) if resume else None
    limit = config.get("smoke_batches")
    if limit is not None and (config.get("run_type") != "smoke" or limit < 1):
        raise ValueError("Only a smoke run may limit batches")

    loaders, norm_stats = build_dataloaders(
        manifest_dir=manifest_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        input_mode=input_mode,
        use_enriched_train=use_enriched_train,
        use_offline_aug=use_offline_aug,
        seed=int(seed),
        cache_in_ram=bool(config.get("cache_in_ram", True)),
    )
    if "train" not in loaders or len(loaders["train"]) == 0:
        raise ValueError("Training DataLoader 'train' is missing or empty.")
    if "val" not in loaders or len(loaders["val"]) == 0:
        raise ValueError("Validation DataLoader 'val' is missing or empty.")

    if state is not None:
        # Colab can vary the Sobel channel's statistics by ~1e-9 between passes.
        # Still verify the recomputed train statistics, then reuse the original
        # values for every split and all later checkpoints, without accumulating drift.
        saved_stats = {key: state["metadata"]["norm_" + key] for key in ("mean", "std")}
        for key, values in saved_stats.items():
            if len(values) != 3 or not np.allclose(
                values, norm_stats[key], rtol=0, atol=np.finfo(np.float32).eps
            ):
                raise ValueError(f"Train normalization changed beyond float32 tolerance: {key}")
        if saved_stats != norm_stats:
            for loader in loaders.values():
                loader.dataset.set_norm_stats(saved_stats["mean"], saved_stats["std"])
            norm_stats = saved_stats

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda_avail = device.type == "cuda"

    model_kwargs = _resolve_model_kwargs(model_name, config)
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

    save_path.mkdir(parents=True, exist_ok=True)
    prefix = f"{checkpoint_tag}_" if checkpoint_tag else ""
    checkpoint_path = save_path / f"{prefix}{model_name}_seed{seed}_best.pth"
    history_path = save_path / f"{prefix}{model_name}_seed{seed}_history.json"

    metadata = {
        "model_name": model_name, "model_kwargs": model_kwargs,
        "input_mode": input_mode, "seed": int(seed), "class_names": list(CLASS_NAMES),
        "norm_mean": [float(v) for v in norm_stats["mean"]],
        "norm_std": [float(v) for v in norm_stats["std"]],
    }
    history: dict[str, list[float]] = {key: [] for key in HISTORY_KEYS}
    best_checkpoint = None
    if persistent:
        checkpoint_path = save_path / "best.pth"
        history_path = save_path / "history.json"
        generator = loaders["train"].generator
        if generator is None:
            raise ValueError("Epoch recovery requires a seeded training DataLoader")

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    epochs_without_improve = 0

    if state is not None:
        if state["metadata"] != metadata:
            raise ValueError("Model, class order, seed or train normalization changed")
        model.load_state_dict(state["model_state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        if cuda_avail:
            scaler.load_state_dict(state["scaler_state_dict"])
        history = state["history"]
        best_checkpoint = state["best_checkpoint"]
        best_epoch = best_checkpoint["best_epoch"]
        best_val_f1 = best_checkpoint["val_macro_f1"]
        best_val_loss = history["val_loss"][best_epoch - 1]
        best_val_acc = history["val_acc"][best_epoch - 1]
        # Restore after initialization. The unshuffled validation loader uses torch's CPU RNG.
        restore_rng(state["rng_state"], generator, cuda_avail)
        export_epoch(save_path, state, write_best=True)
        print(f"Restored {state['epoch']}/{epochs} completed epochs (best {best_epoch})", flush=True)
        del state

    end_epoch = epochs if stop_after_epoch is None else min(stop_after_epoch, epochs)
    for epoch in range(len(history["lrs"]) + 1, end_epoch + 1):
        current_lr = float(optimizer.param_groups[0]["lr"])
        train_loss, train_acc, stepped_in_epoch = _train_one_epoch(
            model=model,
            loader=loaders["train"] if limit is None else islice(loaders["train"], limit),
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            cuda_avail=cuda_avail,
            grad_clip_norm=grad_clip_norm,
            microbatch_size=microbatch_size,
        )
        val_loss, val_acc, val_f1 = _evaluate_epoch(
            model=model,
            loader=loaders["val"] if limit is None else islice(loaders["val"], limit),
            criterion=criterion,
            device=device,
            cuda_avail=cuda_avail,
        )
        if stepped_in_epoch:
            scheduler.step()
        finite_metrics = all(map(math.isfinite, (train_loss, val_loss, val_f1)))
        if persistent and (not stepped_in_epoch or not finite_metrics):
            raise RuntimeError("No optimizer update or non-finite metrics. Last completed epoch preserved.")

        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["train_acc"].append(float(train_acc))
        history["val_acc"].append(float(val_acc))
        history["val_f1"].append(float(val_f1))
        history["lrs"].append(current_lr)
        print(
            f"{model_name} seed={seed} epoch={epoch}/{epochs} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_acc={val_acc:.4f} val_f1={val_f1:.4f} lr={current_lr:.6g}",
            flush=True,
        )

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
                **metadata,
                "best_epoch": int(best_epoch),
                "val_macro_f1": float(best_val_f1),
                "model_state_dict": {
                    k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()
                },
            }
            if not persistent:
                torch.save(best_checkpoint, checkpoint_path)
        else:
            epochs_without_improve += 1

        if persistent:
            # Commit last first. It is self-contained if a later export is interrupted.
            payload = {
                "format": FORMAT, "config": config, "metadata": metadata, "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "rng_state": capture_rng(generator, cuda_avail),
                "history": history, "best_checkpoint": best_checkpoint,
            }
            save_torch(save_path / "last.pth", payload)
            export_epoch(save_path, payload, write_best=improved)
            del payload
            print(f"Saved last.pth at epoch {epoch}/{epochs}, best epoch {best_epoch}", flush=True)

        if early_stopping_patience > 0 and epochs_without_improve >= early_stopping_patience:
            break

    history_payload = {
        "model_name": model_name,
        "seed": int(seed),
        "checkpoint_tag": checkpoint_tag,
        "best_epoch": int(best_epoch),
        "best_val_macro_f1": float(best_val_f1),
        "best_val_loss": float(best_val_loss),
        "best_val_acc": float(best_val_acc),
        "checkpoint_path": str(checkpoint_path),
        **history,
    }
    if not persistent:
        history_path.write_text(json.dumps(history_payload, indent=2), encoding="utf-8")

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
    }
