import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from experiments.robustness.dataset import SourceImageRecord, generate_robustness_dataset
from experiments.robustness.stage5 import run_tamper_detection_and_localization


class Stage5Tests(unittest.TestCase):
    def test_tamper_detector_trains_and_evaluates_patient_disjoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_dir = tmp_path / "src"
            src_dir.mkdir()
            records = []
            for idx in range(5):
                p = src_dir / f"IMG_{idx}.png"
                arr = np.full((64, 64, 3), 80 + idx * 20, dtype=np.uint8)
                Image.fromarray(arr, mode="RGB").save(p)
                records.append(
                    SourceImageRecord(
                        image_id=f"IMG_{idx}",
                        source_path=p,
                        source_dataset="PAD-UFES-20",
                        ground_truth_label="BCC",
                        patient_id=f"PAT_{idx}",
                    )
                )

            data_root = tmp_path / "data_robustness"
            generate_robustness_dataset(
                records, data_root, manipulations=("brightness", "occlusion")
            )
            out_root = tmp_path / "out_robustness"
            res = run_tamper_detection_and_localization(
                data_root,
                out_root,
                epochs=1,
                batch_size=4,
                device=torch.device("cpu"),
            )
            self.assertTrue(res["metrics_json"].is_file())
            self.assertTrue(res["predictions_csv"].is_file())
            self.assertTrue(res["metrics"]["detector_present"])
            self.assertGreater(res["metrics"]["occlusion_localization_count"], 0)

