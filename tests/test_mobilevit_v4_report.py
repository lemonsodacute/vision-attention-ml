"""Verify V4 reporting without starting a GPU session or training locally."""

import base64
import gzip
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts.mobilevit_v4_epochs import export_records

ROOT = Path(__file__).resolve().parents[1]


class EpochExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def seed(self, seed, n):
        source = ROOT/f"reports/mobilevit_s/full_bs32_3seeds_v1/mobilevit_s_seed{seed}_history.json"
        h = json.loads(source.read_bytes())
        for k in ("train_acc", "train_loss", "val_acc", "val_loss", "val_f1", "lrs"):
            h[k] = h[k][:n]
        h["epoch"] = n
        h["best_val_macro_f1"] = max(h["val_f1"])
        h["best_epoch"] = h["val_f1"].index(h["best_val_macro_f1"])+1
        path = self.root / f"seed{seed}/history.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(h))
        return h

    def test_partial_then_resume(self):
        self.seed(42, 80)
        self.seed(123, 72)
        origin = {"42":80, "123":72}
        self.assertEqual(export_records(self.root, colab=origin), 152)
        self.assertFalse((self.root/"seed123/epochs/epoch_073.json").exists())
        h = self.seed(123, 80)
        self.seed(2026, 80)
        self.assertEqual(export_records(self.root, final=True, colab=origin), 240)
        rows = json.loads((self.root/"all_epochs.json").read_bytes())
        self.assertEqual(len(list(self.root.glob("seed*/epochs/epoch_*.json"))), 240)
        self.assertEqual(rows[151]["platform"], "Colab")
        self.assertEqual(rows[152]["platform"], "Kaggle")
        self.assertEqual(rows[152]["epoch"], 73)
        self.assertEqual(rows[152]["val_f1"], h["val_f1"][72])
        self.assertEqual(rows[152]["lr"], h["lrs"][72])
        self.assertEqual(json.loads((self.root/"seed123/epochs/epoch_073.json").read_bytes()), rows[152])

    def test_reject_missing_or_corrupt_history(self):
        self.seed(42,80)
        with self.assertRaises(FileNotFoundError):
            export_records(self.root, final=True)
        h = self.seed(123,72)
        h["val_f1"].pop()
        (self.root/"seed123/history.json").write_text(json.dumps(h))
        with self.assertRaises((AssertionError,ValueError)):
            export_records(self.root)

    def test_near_tie_prefers_smaller_validation_loss(self):
        h = self.seed(123,2)
        h.update(val_f1=[.92,.919999],val_loss=[.3,.25],best_epoch=2,best_val_macro_f1=.919999)
        (self.root/"seed123/history.json").write_text(json.dumps(h))
        export_records(self.root)
        self.assertEqual(json.loads((self.root/"seed123/epochs.json").read_bytes())[1]["best_epoch"],2)


class SavedReportTests(unittest.TestCase):
    def test_notebook_and_html(self):
        root = ROOT/"reports/mobilevit_s/v4_ms_se"
        page = (root/"Bao_cao_MobileViT_S_V4.html").read_text(encoding="utf-8")
        self.assertEqual(page.count("<section id="),6)
        self.assertEqual(page.count("data:image/png;base64,"),15)
        encoded = page.split("data:application/json;base64,")[1].split('"')[0]
        records = json.loads(base64.b64decode(encoded))
        self.assertEqual(records,json.loads((root/"all_epochs.json").read_bytes()))
        self.assertEqual(len(records),240)
        book=json.loads((ROOT/"notebooks/06_Train_MobileViT_S_V4_Kaggle_BaoCao.ipynb").read_bytes())
        sources=["".join(cell["source"]) for cell in book["cells"] if cell["cell_type"]=="code"]
        self.assertIn('MODE = "VIEW"',sources[0])
        for cell in sources:
            compile(cell,"notebook","exec")
        state={"MODE":"VIEW"}
        exec(next(src for src in sources if "ARCHIVED =" in src),state)
        self.assertEqual(gzip.decompress(base64.b64decode(state["ARCHIVED"])).count(b"<section id="),6)
        self.assertEqual(sum(bool(c.get("outputs")) for c in book["cells"]),6)
        state["MODE"]="TRAIN"
        exec(next(src for src in sources if "SUPPORT =" in src),state)
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(state["SUPPORT"]))) as z:
            self.assertIsNone(z.testzip())
            self.assertIn("scripts/mobilevit_v4_report.py",z.namelist())
            self.assertFalse(any(name.endswith(".pth") for name in z.namelist()))
