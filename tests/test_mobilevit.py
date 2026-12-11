"""Integration checks for the MobileViT-S adapter and optimizer step detection."""

import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.engine.trainer import _train_one_epoch
from src.evaluation.gradcam import GradCAM
from src.evaluation.metrics import load_model_from_checkpoint
from src.models.factory import build_model


class MobileViTTests(unittest.TestCase):
    def test_forward_features_and_checkpoint_roundtrip(self):
        torch.set_num_threads(2)
        model = build_model("mobilevit_s", num_classes=6).eval()
        images = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            expected = model(images)
            self.assertEqual(expected.shape, (1, 6))
            self.assertEqual(model.extract_features(images).shape, (1, 640))
            self.assertEqual(model(torch.randn(1, 3, 256, 256)).shape, (1, 6))
        cam = GradCAM(model)
        self.assertIs(cam.target_layer, model.backbone.final_conv)
        heatmap, _, probabilities = cam.generate(images)
        self.assertEqual(heatmap.shape, (224, 224))
        self.assertEqual(probabilities.shape, (6,))
        cam.close()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pth"
            torch.save({"model_name": "mobilevit_s", "model_kwargs": {"num_classes": 6},
                        "model_state_dict": model.state_dict()}, path)
            rebuilt, _ = load_model_from_checkpoint(path)
            with torch.no_grad():
                torch.testing.assert_close(rebuilt(images), expected)

    def test_real_optimizer_step_advances_scheduler_gate(self):
        model = nn.Linear(4, 2)
        before = model.weight.detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        loader = DataLoader(TensorDataset(torch.randn(4, 4), torch.tensor([0, 1, 0, 1])),
                            batch_size=2)
        loss, _, stepped = _train_one_epoch(
            model, loader, nn.CrossEntropyLoss(), optimizer,
            torch.amp.GradScaler("cuda", enabled=False), torch.device("cpu"), False, 2.0,
        )
        self.assertTrue(stepped)
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertFalse(torch.equal(model.weight, before))


if __name__ == "__main__":
    unittest.main()
