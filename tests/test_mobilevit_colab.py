"""Small CPU tests for recovery, including dropout and the real shuffled sampler."""

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.engine import trainer
from src.engine.epoch_checkpoint import load_last, save_torch


def toy_loaders(**kwargs):
    data = TensorDataset(torch.arange(48, dtype=torch.float32).view(12, 4) / 48, torch.arange(12) % 6)
    generator = torch.Generator().manual_seed(kwargs["seed"])
    return {
        "train": DataLoader(data, batch_size=3, shuffle=True, generator=generator),
        "val": DataLoader(data, batch_size=3),
    }, {"mean": [0.0] * 3, "std": [1.0] * 3}


def toy_model(*args, **kwargs):
    return nn.Sequential(nn.Linear(4, 8), nn.Dropout(0.35), nn.Linear(8, 6))


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.cfg = {
            "epochs": 4, "seeds": [42], "manifest_dir": "mock", "batch_size": 3,
            "early_stopping_patience": 0, "warmup_epochs": 2, "learning_rate": 0.001,
            "checkpoint_every_epoch": True, "run_type": "smoke",
        }
        for context in (
            patch("torch.cuda.is_available", return_value=False),
            patch.object(trainer, "build_model", side_effect=toy_model),
            patch.object(trainer, "build_dataloaders", side_effect=toy_loaders),
        ):
            context.start()
            self.addCleanup(context.stop)

    def train(self, folder, **kwargs):
        return trainer.run_experiment("mobilevit_s", 42, self.cfg, str(folder), **kwargs)

    def test_recovery_matches_uninterrupted_even_after_partial_export(self):
        direct, resumed = self.root / "direct", self.root / "resumed"
        reference = self.train(direct)
        expected = load_last(direct, self.cfg)
        self.assertEqual(reference["history"]["lrs"][:3], [0.0005, 0.001, 0.001])
        self.assertLess(reference["history"]["lrs"][3], 0.001)
        with patch.object(trainer, "export_epoch", side_effect=OSError("lost connection")):
            with self.assertRaisesRegex(OSError, "lost connection"):
                self.train(resumed)
        self.assertEqual(load_last(resumed, self.cfg)["epoch"], 1)
        self.assertFalse((resumed / "best.pth").exists())
        actual = self.train(resumed, resume=True)
        saved = load_last(resumed, self.cfg)
        self.assertEqual(reference["history"], actual["history"])
        self.assertEqual(actual["best_epoch"], reference["best_epoch"])
        self.assertEqual(saved["scheduler_state_dict"], expected["scheduler_state_dict"])
        for field in ("model_state_dict", "optimizer_state_dict", "scaler_state_dict"):
            torch.testing.assert_close(saved[field], expected[field], atol=0, rtol=0)
        self.assert_best_equal(saved["best_checkpoint"], expected["best_checkpoint"])
        for field in ("torch_cpu", "train_generator"):
            self.assertTrue(torch.equal(saved["rng_state"][field], expected["rng_state"][field]))
        self.assertEqual(json.loads((resumed / "history.json").read_text())["epoch"], 4)
        self.assertEqual(json.loads((resumed / "config.json").read_text())["config"], self.cfg)
        # Reopening a finished run repairs side files without taking a fifth step.
        (resumed / "best.pth").write_bytes(b"simulated broken export")
        self.assertEqual(self.train(resumed, resume=True)["history"], reference["history"])
        best = torch.load(resumed / "best.pth", map_location="cpu", weights_only=True)
        self.assert_best_equal(best, expected["best_checkpoint"])

    def assert_best_equal(self, actual, expected):
        for key in ("best_epoch", "val_macro_f1", "class_names", "model_name", "model_kwargs"):
            self.assertEqual(actual[key], expected[key])
        torch.testing.assert_close(actual["model_state_dict"], expected["model_state_dict"],
                                   atol=0, rtol=0)

    def test_invalid_restarts_and_premature_evaluation_are_blocked(self):
        from scripts.mobilevit_colab import evaluate

        folder = self.root / "run"
        self.train(folder, stop_after_epoch=1)
        with self.assertRaises(FileExistsError):
            self.train(folder)
        for change in ({"epochs": 80}, {"run_type": "full"}, {"batch_size": 32}, {"seeds": [1]}):
            with self.assertRaisesRegex(ValueError, "config mismatch"):
                load_last(folder, {**self.cfg, **change})
        with patch("scripts.mobilevit_colab.evaluate_checkpoint") as evaluator:
            with self.assertRaisesRegex(ValueError, "80-epoch"):
                evaluate(folder, self.cfg)
            evaluator.assert_not_called()
        state = load_last(folder, self.cfg)
        state["scheduler_state_dict"]["last_epoch"] = 0
        save_torch(folder / "last.pth", state)
        with self.assertRaisesRegex(ValueError, "Scheduler"):
            self.train(folder, resume=True)
        state["scheduler_state_dict"]["last_epoch"] = 1
        state["history"]["val_f1"].clear()
        save_torch(folder / "last.pth", state)
        with self.assertRaisesRegex(ValueError, "History"):
            self.train(folder, resume=True)
        save_torch(folder / "last.pth", state["best_checkpoint"])
        with self.assertRaisesRegex(ValueError, "best.pth"):
            self.train(folder, resume=True)

    def test_resume_reuses_saved_normalization_for_colab_roundoff_only(self):
        folder = self.root / "norm"
        original = self.train(folder, stop_after_epoch=1)["norm_stats"]
        loaders, stats = toy_loaders(seed=42)
        loaders["train"].dataset.set_norm_stats = Mock()
        stats["mean"][2] += 1.07e-10
        stats["std"][2] += 7.72e-10
        with patch.object(trainer, "build_dataloaders", return_value=(loaders, stats)):
            result = self.train(folder, resume=True, stop_after_epoch=2)
            self.assertEqual(result["norm_stats"], original)
            self.assertEqual(load_last(folder, self.cfg)["metadata"]["norm_std"], original["std"])
            # These toy train and validation loaders share a single dataset.
            self.assertEqual(loaders["train"].dataset.set_norm_stats.call_count, 2)
            loaders["val"].dataset.set_norm_stats.assert_called_with(original["mean"], original["std"])
            stats["std"][2] += 1e-5
            with self.assertRaisesRegex(ValueError, "Train normalization changed"):
                self.train(folder, resume=True)
            self.assertEqual(load_last(folder, self.cfg)["epoch"], 2)

    def test_failed_temporary_save_keeps_previous_file(self):
        target = self.root / "last.pth"
        save_torch(target, {"epoch": 1})
        before = target.read_bytes()
        with patch("src.engine.epoch_checkpoint.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                save_torch(target, {"epoch": 2})
        self.assertEqual(before, target.read_bytes())
        self.assertEqual(list(self.root.iterdir()), [target])

    def test_all_cpu_rng_streams_round_trip(self):
        generator = torch.Generator().manual_seed(123)
        snapshot = trainer.capture_rng(generator, False)

        def draw():
            return random.random(), np.random.random(), torch.rand(2), torch.rand(2, generator=generator)

        expected = draw()
        trainer.restore_rng(snapshot, generator, False)
        torch.testing.assert_close(draw(), expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
