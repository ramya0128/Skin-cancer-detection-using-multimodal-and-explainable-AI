import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch
from PIL import Image

from common import test_transform
from experiments.external_eval.inference import predict_external_images, verify_model_contract


_CLASSES = ("ACK", "BCC", "MEL", "NEV", "SCC", "SEK")
_EXPECTED_HASH = "a" * 64


class _CaptureModel(torch.nn.Module):
    def __init__(self, output=None):
        super().__init__()
        self.output = output
        self.last_inputs = None

    def forward(self, inputs):
        self.last_inputs = inputs.detach().cpu()
        if self.output is not None:
            return self.output[: len(inputs)]
        return torch.zeros((len(inputs), 6), device=inputs.device)


class ModelContractTests(unittest.TestCase):
    def test_verifies_checkpoint_hash_and_saved_class_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "vit.pt"
            payload = b"frozen model fixture"
            checkpoint.write_bytes(payload)
            (root / "fusion_v1.json").write_text(
                json.dumps({"classes": list(_CLASSES)}),
                encoding="utf-8",
            )

            verify_model_contract(
                checkpoint,
                hashlib.sha256(payload).hexdigest(),
                _CLASSES,
            )

    def test_rejects_checkpoint_hash_and_class_order_mismatches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "vit.pt"
            checkpoint.write_bytes(b"frozen model fixture")
            (root / "fusion_v1.json").write_text(
                json.dumps({"classes": list(_CLASSES)}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify_model_contract(checkpoint, _EXPECTED_HASH, _CLASSES)

            correct_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "class order"):
                verify_model_contract(
                    checkpoint,
                    correct_hash,
                    tuple(reversed(_CLASSES)),
                )


class ExternalInferenceTests(unittest.TestCase):
    def test_converts_non_rgb_images_and_matches_existing_normalization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "alpha.png"
            Image.new("RGBA", (300, 150), (100, 150, 200, 30)).save(image_path)
            model = _CaptureModel()
            manifest = pd.DataFrame(
                [{"image_id": "ISIC_1", "image_path": str(image_path)}]
            )

            with patch(
                "experiments.external_eval.inference.verify_model_contract"
            ), patch(
                "experiments.external_eval.inference._load_model",
                return_value=model,
            ):
                predictions = predict_external_images(
                    manifest,
                    root / "unused.pt",
                    batch_size=1,
                    device=torch.device("cpu"),
                )

            with Image.open(image_path) as image:
                expected = test_transform(image.convert("RGB"))
            torch.testing.assert_close(model.last_inputs[0], expected)
            self.assertEqual(predictions["image_id"].tolist(), ["ISIC_1"])
            self.assertEqual(predictions["argmax_class"].tolist(), ["ACK"])
            self.assertTrue(
                torch.isfinite(
                    torch.tensor(predictions[[f"p_{name}" for name in _CLASSES]].values)
                ).all()
            )

    def test_reports_corrupt_images_with_their_manifest_id(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "bad.jpg"
            image_path.write_bytes(b"invalid")
            manifest = pd.DataFrame(
                [{"image_id": "ISIC_BAD", "image_path": str(image_path)}]
            )
            with patch(
                "experiments.external_eval.inference.verify_model_contract"
            ), patch(
                "experiments.external_eval.inference._load_model",
                return_value=_CaptureModel(),
            ):
                with self.assertRaisesRegex(ValueError, "ISIC_BAD"):
                    predict_external_images(
                        manifest,
                        root / "unused.pt",
                        batch_size=1,
                        device=torch.device("cpu"),
                    )

    def test_rejects_invalid_probability_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "valid.jpg"
            Image.new("RGB", (10, 10), (100, 100, 100)).save(image_path)
            manifest = pd.DataFrame(
                [{"image_id": "ISIC_1", "image_path": str(image_path)}]
            )
            model = _CaptureModel(torch.full((1, 6), float("nan")))
            with patch(
                "experiments.external_eval.inference.verify_model_contract"
            ), patch(
                "experiments.external_eval.inference._load_model",
                return_value=model,
            ):
                with self.assertRaisesRegex(ValueError, "six finite class probabilities"):
                    predict_external_images(
                        manifest,
                        root / "unused.pt",
                        batch_size=1,
                        device=torch.device("cpu"),
                    )


if __name__ == "__main__":
    unittest.main()
