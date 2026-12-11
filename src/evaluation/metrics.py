"""Model checkpoint loading, complexity profiling, latency benchmarking, and test evaluation."""

from __future__ import annotations

import copy
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from thop import profile as thop_profile
from torch.utils.data import DataLoader

from src.models.factory import build_model

DEFAULT_CLASS_NAMES: tuple[str, ...] = (
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
)


def resolve_device(device: str | torch.device = "cuda") -> torch.device:
    """Resolve requested compute device with safe CPU fallback when CUDA is unavailable."""
    requested = torch.device(device) if not isinstance(device, torch.device) else device
    if requested.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return requested


def _torch_load_checkpoint(checkpoint_path: str | Path) -> dict[str, Any]:
    """Load checkpoint dictionary safely across PyTorch versions."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location="cpu")

    if not isinstance(ckpt, dict):
        raise ValueError(f"Expected checkpoint dict in {path}, got {type(ckpt).__name__}")
    for required_key in ("model_name", "model_state_dict"):
        if required_key not in ckpt:
            raise KeyError(f"Checkpoint {path} missing required key: '{required_key}'")
    return ckpt


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild architecture from Contract 4.3 checkpoint, load weights, and set eval mode."""
    resolved_device = resolve_device(device)
    ckpt = _torch_load_checkpoint(checkpoint_path)

    model_name = str(ckpt["model_name"])
    model_kwargs = dict(ckpt.get("model_kwargs") or {})
    if "ca_stages" in model_kwargs and model_kwargs["ca_stages"] is not None:
        model_kwargs["ca_stages"] = tuple(int(s) for s in model_kwargs["ca_stages"])

    model = build_model(model_name, **model_kwargs)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(resolved_device)
    model.eval()
    return model, ckpt


def profile_model_complexity(
    model: nn.Module,
    input_size: tuple[int, int, int, int] = (1, 3, 224, 224),
) -> tuple[float, float]:
    """Profile Params (M) and FLOPs/MACs (G) on an isolated CPU deepcopy without mutating live model."""
    model_cpu = copy.deepcopy(model).cpu().eval()
    dummy_input = torch.randn(*input_size, device="cpu")
    try:
        with torch.no_grad():
            macs, params = thop_profile(model_cpu, inputs=(dummy_input,), verbose=False)
    finally:
        del model_cpu, dummy_input
    return float(params) / 1e6, float(macs) / 1e9


def _run_latency_loop(
    model: nn.Module,
    sample_input: torch.Tensor,
    warmup_runs: int,
    timed_runs: int,
    use_cuda_sync: bool,
) -> tuple[float, float]:
    """Measure average inference latency (ms/image) and throughput (FPS)."""
    with torch.inference_mode():
        for _ in range(warmup_runs):
            _ = model(sample_input)
        if use_cuda_sync:
            torch.cuda.synchronize()

        start_t = time.perf_counter()
        for _ in range(timed_runs):
            _ = model(sample_input)
        if use_cuda_sync:
            torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - start_t

    latency_ms = (elapsed_s * 1000.0) / float(timed_runs)
    fps = 1000.0 / latency_ms if latency_ms > 0.0 else 0.0
    return float(latency_ms), float(fps)


def benchmark_latency(
    model: nn.Module,
    input_size: tuple[int, int, int, int] = (1, 3, 224, 224),
    gpu_warmup: int = 100,
    gpu_runs: int = 300,
    cpu_warmup: int = 10,
    cpu_runs: int = 50,
) -> dict[str, float | None]:
    """Benchmark batch-1 latency (ms/img) and FPS on GPU (if available) and CPU."""
    gpu_latency_ms: float | None = None
    gpu_fps: float | None = None

    if torch.cuda.is_available():
        gpu_model = copy.deepcopy(model).to("cuda").eval()
        gpu_input = torch.randn(*input_size, device="cuda")
        try:
            gpu_latency_ms, gpu_fps = _run_latency_loop(
                gpu_model,
                gpu_input,
                warmup_runs=gpu_warmup,
                timed_runs=gpu_runs,
                use_cuda_sync=True,
            )
        finally:
            del gpu_model, gpu_input

    cpu_model = copy.deepcopy(model).cpu().eval()
    cpu_input = torch.randn(*input_size, device="cpu")
    try:
        cpu_latency_ms, cpu_fps = _run_latency_loop(
            cpu_model,
            cpu_input,
            warmup_runs=cpu_warmup,
            timed_runs=cpu_runs,
            use_cuda_sync=False,
        )
    finally:
        del cpu_model, cpu_input

    return {
        "gpu_latency_ms": gpu_latency_ms,
        "gpu_fps": gpu_fps,
        "cpu_latency_ms": cpu_latency_ms,
        "cpu_fps": cpu_fps,
    }


def _evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: list[str],
) -> dict[str, Any]:
    """Run inference on one DataLoader split and compute metrics, confusion matrices, and pooled embeddings."""
    all_logits: list[np.ndarray] = []
    all_embeddings: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    non_blocking = device.type == "cuda"
    model.eval()

    with torch.inference_mode():
        for batch in loader:
            if not isinstance(batch, (list, tuple)) or len(batch) < 2:
                raise ValueError("DataLoader batch must yield at least (images, labels).")
            images = batch[0].to(device, non_blocking=non_blocking)
            targets = batch[1]

            logits = model(images)
            embeddings = model.extract_features(images)

            all_logits.append(logits.detach().cpu().numpy().astype(np.float32, copy=False))
            all_embeddings.append(embeddings.detach().cpu().numpy().astype(np.float32, copy=False))
            if torch.is_tensor(targets):
                all_labels.append(targets.detach().cpu().numpy().astype(np.int64, copy=False))
            else:
                all_labels.append(np.asarray(targets, dtype=np.int64))

    logits_np = np.concatenate(all_logits, axis=0)
    embeddings_np = np.concatenate(all_embeddings, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    preds_np = logits_np.argmax(axis=1).astype(np.int64, copy=False)

    num_classes = len(class_names)
    label_indices = list(range(num_classes))

    accuracy_pct = float(accuracy_score(labels_np, preds_np) * 100.0)
    per_f1 = f1_score(labels_np, preds_np, labels=label_indices, average=None, zero_division=0) * 100.0
    per_prec = (
        precision_score(labels_np, preds_np, labels=label_indices, average=None, zero_division=0)
        * 100.0
    )
    per_rec = (
        recall_score(labels_np, preds_np, labels=label_indices, average=None, zero_division=0)
        * 100.0
    )

    macro_f1_pct = float(
        f1_score(labels_np, preds_np, labels=label_indices, average="macro", zero_division=0) * 100.0
    )
    macro_prec_pct = float(
        precision_score(labels_np, preds_np, labels=label_indices, average="macro", zero_division=0)
        * 100.0
    )
    macro_rec_pct = float(
        recall_score(labels_np, preds_np, labels=label_indices, average="macro", zero_division=0)
        * 100.0
    )

    cm_raw = confusion_matrix(labels_np, preds_np, labels=label_indices)
    row_sums = cm_raw.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm_raw.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm_raw, dtype=np.float64),
        where=row_sums > 0,
    )

    return {
        "num_samples": int(labels_np.shape[0]),
        "accuracy": accuracy_pct,
        "macro_f1": macro_f1_pct,
        "macro_precision": macro_prec_pct,
        "macro_recall": macro_rec_pct,
        "per_class_f1": {name: float(per_f1[i]) for i, name in enumerate(class_names)},
        "per_class_precision": {name: float(per_prec[i]) for i, name in enumerate(class_names)},
        "per_class_recall": {name: float(per_rec[i]) for i, name in enumerate(class_names)},
        "confusion_matrix": cm_raw,
        "confusion_matrix_normalized": cm_norm,
        "logits": logits_np,
        "preds": preds_np,
        "labels": labels_np,
        "embeddings": embeddings_np,
    }


def evaluate_checkpoint(
    checkpoint_path: str,
    loaders: dict[str, DataLoader],
    device: str = "cuda",
) -> dict:
    """Evaluate a saved checkpoint across test DataLoaders, hardware latency, Params, and FLOPs."""
    resolved_device = resolve_device(device)
    model, ckpt = load_model_from_checkpoint(checkpoint_path, device=resolved_device)

    class_names = list(ckpt.get("class_names") or DEFAULT_CLASS_NAMES)
    params_m, flops_g = profile_model_complexity(model, input_size=(1, 3, 224, 224))
    file_size_mb = float(os.path.getsize(checkpoint_path) / (1024.0 * 1024.0))
    latency = benchmark_latency(model, input_size=(1, 3, 224, 224))

    splits: dict[str, dict[str, Any]] = {}
    for split_name, loader in loaders.items():
        if split_name == "train" or loader is None:
            continue
        if hasattr(loader, "dataset") and len(loader.dataset) == 0:
            continue
        splits[split_name] = _evaluate_split(
            model=model,
            loader=loader,
            device=resolved_device,
            class_names=class_names,
        )

    return {
        "checkpoint_path": str(checkpoint_path),
        "model_name": str(ckpt["model_name"]),
        "seed": ckpt.get("seed"),
        "best_epoch": ckpt.get("best_epoch"),
        "val_macro_f1_ckpt": ckpt.get("val_macro_f1"),
        "input_mode": str(ckpt.get("input_mode", "fusion_3ch")),
        "class_names": class_names,
        "params_m": params_m,
        "flops_g": flops_g,
        "file_size_mb": file_size_mb,
        "gpu_latency_ms": latency["gpu_latency_ms"],
        "gpu_fps": latency["gpu_fps"],
        "cpu_latency_ms": latency["cpu_latency_ms"],
        "cpu_fps": latency["cpu_fps"],
        "splits": splits,
    }


def _mean_std(values: list[float]) -> tuple[float, float]:
    """Compute sample mean and sample std (ddof=1 when n > 1)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return float(np.mean(arr)), std


def aggregate_seed_results(
    results: list[dict[str, Any]],
    split_name: str = "test_neu_clean",
) -> dict[str, Any]:
    """Aggregate evaluation metrics across multiple random seeds as Mean and Std."""
    if not results:
        raise ValueError("Cannot aggregate empty evaluation results list.")

    split_records = [r["splits"][split_name] for r in results if split_name in r.get("splits", {})]
    if not split_records:
        raise KeyError(f"Split '{split_name}' not found in provided evaluation results.")

    metric_keys = ("accuracy", "macro_f1", "macro_precision", "macro_recall")
    summary: dict[str, Any] = {
        "model_name": results[0].get("model_name"),
        "split_name": split_name,
        "num_seeds": len(split_records),
        "params_m": float(np.mean([r["params_m"] for r in results])),
        "flops_g": float(np.mean([r["flops_g"] for r in results])),
        "file_size_mb": float(np.mean([r["file_size_mb"] for r in results])),
        "cpu_latency_ms": float(np.mean([r["cpu_latency_ms"] for r in results])),
    }

    gpu_vals = [r["gpu_latency_ms"] for r in results if r.get("gpu_latency_ms") is not None]
    summary["gpu_latency_ms"] = float(np.mean(gpu_vals)) if gpu_vals else None

    for key in metric_keys:
        mean_val, std_val = _mean_std([float(rec[key]) for rec in split_records])
        summary[f"{key}_mean"] = mean_val
        summary[f"{key}_std"] = std_val

    return summary
