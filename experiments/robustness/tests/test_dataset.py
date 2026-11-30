import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.robustness.dataset import SourceImageRecord, generate_robustness_dataset
from experiments.robustness.transforms import DEFAULT_SEVERITY_SPECS, PLANNED_MANIPULATIONS


class RobustnessDatasetTests(unittest.TestCase):
    def test_generate_robustness_dataset_creates_structure_masks_and_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_dir = tmp_path / "sources"
            src_dir.mkdir()
            img_path = src_dir / "IMG_001.png"
            arr = np.full((64, 64, 3), 120, dtype=np.uint8)
            arr[20:44, 20:44] = [200, 90, 90]
            Image.fromarray(arr, mode="RGB").save(img_path)

            out_root = tmp_path / "robustness"
            records = [
                SourceImageRecord(
                    image_id="IMG_001",
                    source_path=img_path,
                    source_dataset="PAD-UFES-20",
                    ground_truth_label="BCC",
                    patient_id="PAT_1",
                    lesion_id="LES_1",
                )
            ]
            outputs = generate_robustness_dataset(records, out_root, base_seed=42)

            for folder in ("original", "tampered", "masks", "metadata", "manifests", "visualizations"):
                self.assertTrue((out_root / folder).is_dir(), f"Missing {folder}")

            self.assertTrue((out_root / "original" / "IMG_001.png").is_file())
            self.assertTrue(outputs["originals_manifest"].is_file())
            self.assertTrue(outputs["tampered_manifest"].is_file())
            self.assertTrue(outputs["dataset_config"].is_file())
            self.assertTrue(outputs["manifest_summary"].is_file())

            with outputs["tampered_manifest"].open("r", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

            expected_count = sum(len(DEFAULT_SEVERITY_SPECS[m]) for m in PLANNED_MANIPULATIONS)
            self.assertEqual(len(rows), expected_count)

            for row in rows:
                tampered_file = out_root / row["tampered_relpath"]
                self.assertTrue(tampered_file.is_file())
                if row["manipulation"] == "occlusion":
                    self.assertEqual(row["mask_applicable"], "True")
                    self.assertTrue((out_root / row["mask_relpath"]).is_file())
                else:
                    self.assertEqual(row["mask_applicable"], "False")
                    self.assertEqual(row["mask_relpath"], "")

            summary = json.loads(outputs["manifest_summary"].read_text(encoding="utf-8"))
            self.assertEqual(summary["source_image_count"], 1)
            self.assertEqual(summary["tampered_image_count"], expected_count)

