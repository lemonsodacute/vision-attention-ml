"""CPU-only tests of the T4 sweep, using temporary fixtures, never actual benchmark outputs."""

import copy
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from scripts import mobilevit_colab as colab
from scripts import mobilevit_handoff as handoff
from src.engine.trainer import _train_one_epoch
from src.models.mobilevit_s import MobileViTS


class SweepTests(unittest.TestCase):
    def test_notebook_and_config(self):
        cfg = colab.experiment_config(False)
        self.assertEqual((cfg["seeds"], cfg["epochs"], cfg["batch_size"]), ([42, 123, 2026], 80, 32))
        self.assertFalse(cfg["pretrained"])
        notebook = (colab.ROOT / "notebooks/03_Train_MobileViT_S.ipynb").read_text(encoding="utf-8")
        self.assertNotIn("affba97", notebook)
        self.assertIn("refs/heads/", notebook)
        for cell in json.loads(notebook)["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), cell["id"], "exec")

    def test_accumulation_including_short_final_batch(self):
        torch.manual_seed(42)
        first = nn.Linear(4, 6)
        second = copy.deepcopy(first)
        data = [(torch.rand(n, 4), torch.arange(n) % 6) for n in (32, 8)]
        for model, chunk in ((first, None), (second, 16)):
            optimizer = torch.optim.SGD(model.parameters(), lr=0.06)
            with patch.object(optimizer, "step", wraps=optimizer.step) as step:
                _train_one_epoch(model, data, nn.CrossEntropyLoss(), optimizer,
                                 torch.amp.GradScaler("cuda", enabled=False),
                                 torch.device("cpu"), False, 2., microbatch_size=chunk)
                self.assertEqual(step.call_count, 2)
        torch.testing.assert_close(first.state_dict(), second.state_dict())

    def test_load_strict_and_check_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pth"
            torch.save({"model_name": "mobilevit_s", "seed": 123,
                        "model_state_dict": MobileViTS().state_dict()}, path)
            handoff.verify_model(path, 123)
            with self.assertRaises(ValueError):
                handoff.verify_model(path, 42)
        with self.assertRaises(ValueError):
            handoff.check_history({"train_loss": [1.] * 79}, {})

    def test_oom_is_only_retry_trigger(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "seed123"
            cfg = {"run_type": "full"}
            with patch.object(colab, "run_experiment", side_effect=ValueError("unrelated")) as run:
                with self.assertRaises(ValueError):
                    colab.train_seed(d, cfg, 123, {})
                self.assertEqual(run.call_count, 1)
            with patch.object(colab, "run_experiment", side_effect=[
                torch.cuda.OutOfMemoryError(), RuntimeError("stop after fallback")
            ]) as run, patch("torch.cuda.empty_cache"):
                with self.assertRaisesRegex(RuntimeError, "stop after fallback"):
                    colab.train_seed(d, cfg, 123, {})
                self.assertEqual([c.kwargs["microbatch_size"] for c in run.call_args_list], [None, 16])

    def test_handoff_layout_on_temporary_fixtures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "handoff"
            out.mkdir()
            cfg = colab.experiment_config(False)
            for seed in cfg["seeds"]:
                folder = root / f"seed{seed}"
                folder.mkdir()
                base = f"mobilevit_s_seed{seed}"
                (out / f"{base}.pth").write_bytes(b"layout fixture")
                (out / f"{base}_history.json").write_text(json.dumps({
                    "best_epoch": 1, "best_val_macro_f1": 1.}))
                (folder / "run.json").write_text(json.dumps({
                    "seed": seed, "epoch": 80, "best_epoch": 1, "oom_fallback": None}))
                (folder / "evaluation.json").write_text(json.dumps({
                    "seed": seed, "best_epoch": 1, "val_macro_f1_ckpt": 1., "class_names": ["x"],
                    "splits": {k: {"num_samples": n, "accuracy": 100, "macro_precision": 100,
                                   "macro_f1": 100, "macro_recall": 100, "per_class_f1": {"x": 100},
                                   "confusion_matrix": [[n]]} for k, n in colab.SIZES.items()}}))
            handoff.package_results(root, cfg, colab.SIZES)
            with zipfile.ZipFile(root / "mobilevit_s_bs32.zip") as archive:
                self.assertEqual(len(archive.namelist()), 15)
                self.assertIn("src/models/mobilevit_s.py", archive.namelist())
                self.assertIn("timm", json.loads(archive.read("environment.json")))
                self.assertEqual(len(archive.read("summary.csv").splitlines()), 8)
