"""Small CPU contract tests. No training or downloads of benchmark data."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch

from scripts.mobilevit_colab import ROOT, experiment_config
from scripts.mobilevit_handoff import comparison, verify_model
from scripts.prepare_mobilevit_data import verified_release
from src.evaluation.metrics import load_model_from_checkpoint
from src.models.factory import build_model
from src.models.mobilevit_s_variants import VARIANTS


class VariantTests(unittest.TestCase):
    def test_factorial_design_and_gradients(self):
        torch.set_num_threads(2)
        examples = torch.randn(2, 3, 224, 224)
        shared = {}
        for variant, name in VARIANTS.items():
            torch.manual_seed(42)
            model = build_model(name).eval()
            for i in (2, 3, 4):
                stage = model.backbone.stages[i]
                self.assertEqual(hasattr(stage, "ms"), variant in ("v3", "v4"))
                self.assertEqual(hasattr(stage, "se"), variant in ("v2", "v4"))
            for key, tensor in model.state_dict().items():
                if key in shared:
                    self.assertTrue(torch.equal(tensor, shared[key]), key)
                else:
                    shared[key] = tensor.clone()
            self.assertIs(model.conv_head, model.backbone.final_conv)
            with torch.no_grad():
                self.assertEqual(model.extract_features(examples).shape, (2, 640))
            logits = model(examples)
            self.assertEqual(logits.shape, (2, 6))
            logits.sum().backward()
            for key, param in model.named_parameters():
                if ".ms." in key or ".se." in key:
                    self.assertIsNotNone(param.grad)
                    self.assertTrue(torch.isfinite(param.grad).all())
            del model, logits

    def test_v4_strict_reload(self):
        name = VARIANTS["v4"]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "check.pth"
            model = build_model(name).eval()
            torch.save(dict(model_name=name, model_state_dict=model.state_dict(), seed=42), path)
            verify_model(path, 42, name)
            with self.assertRaises(ValueError):
                verify_model(path, 42, VARIANTS["v1"])
            restored, _ = load_model_from_checkpoint(path)
            with torch.no_grad():
                images = torch.randn(2, 3, 224, 224)
                torch.testing.assert_close(restored(images), model(images))

    def test_matched_seeds_and_config(self):
        cfg = experiment_config(False, "v4")
        data = pd.read_csv(ROOT / "reports/mobilevit_s/full_bs32_3seeds_v1/metrics.csv")
        delta = comparison(data.sample(frac=1, random_state=3), cfg)
        self.assertTrue((delta["macro_f1_delta_pp"] == 0).all())
        with self.assertRaises(ValueError):
            comparison(data.iloc[1:], cfg)
        with self.assertRaises(ValueError):
            comparison(data, {**cfg, "batch_size": 16})

    def test_offline_fails_closed(self):
        with tempfile.TemporaryDirectory() as d, patch("urllib.request.urlopen") as urlopen:
            path = Path(d) / "roi.zip"
            with self.assertRaises(FileNotFoundError):
                verified_release(path, offline=True)
            path.write_bytes(b"incomplete")
            with self.assertRaises(ValueError):
                verified_release(path, offline=True)
            urlopen.assert_not_called()

    def test_training_notebook(self):
        book = json.loads((ROOT / "notebooks/05_MobileViT_S_V4.ipynb").read_bytes())
        for cell in book["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), cell["id"], "exec")
        source = str(book)
        for key in ("--no-index", "--offline", "CACHE_ONLY", "source.zip", "codex/mobilevit-s-ablation"):
            self.assertIn(key, source)

    def test_notebook_repairs_partial_cache_then_reads_without_git(self):
        book = json.loads((ROOT / "notebooks/05_MobileViT_S_V4.ipynb").read_bytes())
        source = "".join(next(c["source"] for c in book["cells"] if c["id"] == "snapshot"))
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            cache = folder / "cache"
            cache.mkdir()
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
            archive = cache / "source.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.comment = commit.encode()
                z.writestr("test", "missing figures")
            (cache / "source.json").write_text(json.dumps({
                "commit": commit, "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            }))
            scope = {**globals(), "CACHE": cache, "FULL": folder / "run", "check_drive": lambda: None,
                     "CACHE_ONLY": True, "work": d, "repo": ROOT}
            # Test the notebook's actual git archive, using the local checkout in place of a fetch.
            source = source.replace('dir="/content"', 'dir=work')
            start, end = source.index("    checkout ="), source.index("    if spec and rev !=")
            source = source[:start] + '    checkout, rev = repo, spec["commit"]\n' + source[end:]
            with self.assertRaises(FileNotFoundError):
                exec(source, scope)
            scope["CACHE_ONLY"] = False
            exec(source, scope)
            scope["CACHE_ONLY"] = True
            with patch("subprocess.Popen", side_effect=AssertionError("unexpected git command")):
                exec(source, scope)
            root = scope["ROOT"]
            self.assertEqual((root / "SOURCE_COMMIT").read_text(), commit)
            for fig in ("fig02_preprocessing_fusion_grid.png", "fig03_dataset_distribution_enrichment.png"):
                self.assertGreater((root / "reports/figures" / fig).stat().st_size, 0)
