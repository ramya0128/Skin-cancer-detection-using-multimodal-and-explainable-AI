import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from experiments.robustness.dataset import SourceImageRecord, generate_robustness_dataset
from experiments.robustness.evaluate import evaluate_robustness


class _DummyViT(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        logits = torch.zeros((batch, 6), dtype=torch.float32, device=x.device)
        logits[:, 1] = 2.0  # predict BCC
        return logits


class RobustnessEvaluateTests(unittest.TestCase):
    def test_evaluate_robustness_produces_paired_metrics_and_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_dir = tmp_path / "src"
            src_dir.mkdir()
            img_path = src_dir / "IMG_1.png"
            Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8)).save(img_path)

            data_root = tmp_path / "data_robustness"
            generate_robustness_dataset(
                [
                    SourceImageRecord(
                        image_id="IMG_1",
                        source_path=img_path,
                        source_dataset="PAD-UFES-20",
                        ground_truth_label="BCC",
                    )
                ],
                data_root,
                manipulations=("brightness", "occlusion"),
            )

            ckpt = tmp_path / "vit_final_v1.pt"
            ckpt.write_bytes(b"dummy")
            out_root = tmp_path / "out_robustness"

            with (
                patch("experiments.robustness.evaluate.verify_model_contract"),
                patch("experiments.robustness.evaluate._load_model", return_value=_DummyViT()),
                patch("experiments.robustness.evaluate.sha256_file", return_value="dummy-sha"),
            ):
                outputs = evaluate_robustness(
                    data_root, out_root, ckpt, device=torch.device("cpu")
                )

            for key, path in outputs.items():
                self.assertTrue(path.is_file(), f"Missing output {key}: {path}")
            summary = json.loads(outputs["robustness_evaluation"].read_text(encoding="utf-8"))
            self.assertEqual(summary["originals_count"], 1)
            self.assertEqual(summary["tampered_count"], 6)
            self.assertEqual(summary["detector_present"], False)

