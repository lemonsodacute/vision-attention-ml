"""Epoch-boundary recovery for the single-process, shuffled steel DataLoader."""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

FORMAT = "steel-training-v2"
HISTORY_KEYS = ("train_loss", "val_loss", "train_acc", "val_acc", "val_f1", "lrs")


@contextmanager
def atomic_file(path: Path):
    """Stage next to the destination so the rename stays on one filesystem."""
    temporary = tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False,
    )
    temp = Path(temporary.name)
    try:
        with temporary as file:
            yield file
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def save_json(path: Path, data: dict) -> None:
    with atomic_file(path) as file:
        file.write(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False).encode("utf-8"))


def save_torch(path: Path, data: dict) -> None:
    with atomic_file(path) as file:
        torch.save(data, file)


def capture_rng(generator: torch.Generator, cuda: bool) -> dict:
    # Use primitives instead of pickling NumPy objects to allow weights_only=True.
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), int(pos), int(has_gauss), float(cached)),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if cuda else [],
        "train_generator": generator.get_state(),
    }


def restore_rng(state: dict, generator: torch.Generator, cuda: bool) -> None:
    saved = state["torch_cuda"]
    current = torch.cuda.get_rng_state_all() if cuda else []
    if [s.shape for s in saved] != [s.shape for s in current]:
        raise ValueError("CUDA RNG mismatch. Reconnect a compatible GPU runtime.")
    if cuda:
        torch.cuda.set_rng_state_all(saved)
    random.setstate(state["python"])
    name, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["torch_cpu"])
    generator.set_state(state["train_generator"])


def load_last(directory: Path, config: dict) -> dict:
    """Validate a completed epoch before trusting it or writing any side files."""
    path = directory / "last.pth"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Only a full last.pth can resume training.")
    state = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "epoch", "config", "metadata", "model_state_dict", "optimizer_state_dict",
        "scheduler_state_dict", "scaler_state_dict", "rng_state", "history", "best_checkpoint",
    }
    if not isinstance(state, dict) or state.get("format") != FORMAT or required - state.keys():
        raise ValueError("Expected a full steel-training-v2 last.pth. Cannot resume best.pth.")
    if state["config"] != config:
        old = state["config"]
        diff = {key: (old.get(key), config.get(key)) for key in old.keys() | config.keys()
                if old.get(key) != config.get(key)}
        raise ValueError(f"Resume config mismatch (saved, current): {diff}")
    epoch, history, best = state["epoch"], state["history"], state["best_checkpoint"]
    if type(epoch) is not int or not 1 <= epoch <= config["epochs"]:
        raise ValueError("Invalid completed epoch")
    if set(history) != set(HISTORY_KEYS) or any(
        len(values) != epoch or not all(map(math.isfinite, values)) for values in history.values()
    ):
        raise ValueError("History does not match the completed epoch")
    if (not 1 <= best["best_epoch"] <= epoch
            or best["val_macro_f1"] != history["val_f1"][best["best_epoch"] - 1]
            or any(best.get(key) != value for key, value in state["metadata"].items())):
        raise ValueError("Best checkpoint is inconsistent with history or model metadata")
    optimizer = state["optimizer_state_dict"]
    scheduler = state["scheduler_state_dict"]
    if not optimizer["state"] or not scheduler:
        raise ValueError("Missing AdamW or scheduler state")
    if (scheduler.get("last_epoch") != epoch or
            scheduler.get("_last_lr") != [group["lr"] for group in optimizer["param_groups"]]):
        raise ValueError("Scheduler step or optimizer LR does not match the completed epoch")
    if bool(state["scaler_state_dict"]) != bool(state["rng_state"]["torch_cuda"]):
        raise ValueError("Inconsistent AMP scaler and CUDA state")
    return state


def export_epoch(directory: Path, state: dict, write_best: bool) -> None:
    """Derive the other files from last.pth, also repairing interrupted exports on resume."""
    best = state["best_checkpoint"]
    idx = best["best_epoch"] - 1
    if write_best or not (directory / "best.pth").is_file():
        save_torch(directory / "best.pth", best)
    save_json(directory / "config.json", {"config": state["config"], **state["metadata"]})
    save_json(directory / "history.json", {
        "epoch": state["epoch"], "best_epoch": best["best_epoch"],
        "best_val_macro_f1": best["val_macro_f1"],
        "best_val_loss": state["history"]["val_loss"][idx],
        "best_val_acc": state["history"]["val_acc"][idx],
        **state["history"],
    })
