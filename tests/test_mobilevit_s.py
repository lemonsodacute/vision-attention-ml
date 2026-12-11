"""Integration checks for the MobileViT adapter and interrupted training.

Generated fixtures test software behavior only; their metrics are not benchmarks.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn

from src.datasets.transforms import CLASS_NAMES
from src.engine import trainer
from src.evaluation.gradcam import GradCAM
from src.evaluation.metrics import load_model_from_checkpoint
from src.models.factory import build_model


class _TinyClassifier(nn.Module):
    """Small stochastic model to check exact resume without expensive training."""

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3, 4, 3, stride=8),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(4, 6),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images)


class MobileViTIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.previous_threads)

    def test_adapter_backward_gradcam_and_checkpoint_reload(self) -> None:
        torch.manual_seed(12)
        model = build_model("mobilevit_s", num_classes=6)
        images = torch.randn(2, 3, 224, 224)
        logits = model(images)
        self.assertEqual(tuple(logits.shape), (2, 6))
        loss = nn.functional.cross_entropy(logits, torch.tensor([0, 5]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))
        model.eval()
        with torch.no_grad():
            reference = model(images)
            self.assertEqual(tuple(model.extract_features(images).shape), (2, 640))
        with GradCAM(model) as cam:
            heatmap = cam(images[0])
            self.assertEqual(heatmap.shape, (224, 224))
            self.assertTrue(np.isfinite(heatmap).all())
        self.assertFalse(model.conv_head._forward_hooks)
        self.assertFalse(model.conv_head._backward_hooks)

        checkpoint = {
            "model_name": "mobilevit_s",
            "model_kwargs": {
                "num_classes": 6,
                "width_mult": 1.0,
                "dropout": 0.2,
                "ca_stages": [],
                "use_multiscale": False,
                "use_ca": False,
            },
            "input_mode": "fusion_3ch",
            "norm_mean": [0.0, 0.0, 0.0],
            "norm_std": [1.0, 1.0, 1.0],
            "class_names": list(CLASS_NAMES),
            "seed": 12,
            "best_epoch": 1,
            "val_macro_f1": 0.0,
            "model_state_dict": model.state_dict(),
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "adapter_best.pth"
            torch.save(checkpoint, path)
            restored, _ = load_model_from_checkpoint(path, device="cpu")
            with torch.no_grad():
                torch.testing.assert_close(restored(images), reference, rtol=0, atol=0)

    def test_resume_matches_uninterrupted_training_and_rejects_new_schedule(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifests = root / "manifests"
            manifests.mkdir()
            rng = np.random.default_rng(123)
            for split, size in (("train_raw", 12), ("val", 6)):
                records = []
                for index in range(size):
                    path = root / f"{split}_{index}.png"
                    image = rng.integers(0, 256, (224, 224), dtype=np.uint8)
                    self.assertTrue(cv2.imwrite(str(path), image))
                    records.append({"filepath": str(path), "label": index % 6})
                pd.DataFrame(records).to_csv(manifests / f"{split}.csv", index=False)
            config = {
                "manifest_dir": str(manifests),
                "epochs": 2,
                "batch_size": 3,
                "num_workers": 0,
                "num_classes": 6,
                "input_mode": "gray_3ch",
                "use_enriched_train": True,
                "use_offline_aug": False,
                "learning_rate": 0.001,
                "warmup_epochs": 1,
                "early_stopping_patience": 0,
                "checkpoint_every_epoch": True,
            }
            uninterrupted_dir = root / "uninterrupted"
            resumed_dir = root / "resumed"
            with mock.patch.object(trainer, "build_model", side_effect=lambda *args, **kwargs: _TinyClassifier()):
                with mock.patch("torch.cuda.is_available", return_value=False):
                    uninterrupted = trainer.run_experiment("mobilenetv2", 42, config, str(uninterrupted_dir))
                    original_train_epoch = trainer._train_one_epoch
                    calls = 0

                    def stop_before_second_epoch(**kwargs):
                        nonlocal calls
                        calls += 1
                        if calls == 2:
                            raise RuntimeError("simulated runtime interruption")
                        return original_train_epoch(**kwargs)

                    with mock.patch.object(trainer, "_train_one_epoch", side_effect=stop_before_second_epoch):
                        with self.assertRaisesRegex(RuntimeError, "simulated runtime interruption"):
                            trainer.run_experiment("mobilenetv2", 42, config, str(resumed_dir))

                    last = resumed_dir / "mobilenetv2_seed42_last.pth"
                    self.assertTrue(last.is_file())
                    resume_config = {**config, "resume_path": str(last)}
                    resumed = trainer.run_experiment("mobilenetv2", 42, resume_config, str(resumed_dir))
                    self.assertEqual(resumed["history"], uninterrupted["history"])
                    self.assertEqual(resumed["best_epoch"], uninterrupted["best_epoch"])
                    first = torch.load(uninterrupted["checkpoint_path"], weights_only=True)
                    second = torch.load(resumed["checkpoint_path"], weights_only=True)
                    for key in first["model_state_dict"]:
                        torch.testing.assert_close(
                            first["model_state_dict"][key], second["model_state_dict"][key], rtol=0, atol=0
                        )
                    self.assertNotEqual(
                        torch.load(last, weights_only=True)["optimizer_state_dict"]["param_groups"][0]["lr"],
                        config["learning_rate"],
                    )
                    with self.assertRaises(ValueError):
                        trainer.run_experiment(
                            "mobilenetv2", 42, {**resume_config, "epochs": 3}, str(resumed_dir)
                        )


if __name__ == "__main__":
    unittest.main()
