import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from experiments.external_eval.audit import compare_cross_dataset_duplicates


def _write_image(path, color):
    Image.new("RGB", (10, 8), color=color).save(path, format="JPEG")


class CrossDatasetDuplicateTests(unittest.TestCase):
    def test_reports_cross_dataset_exact_duplicates_and_near_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ham_root = root / "ham10000"
            ham_original = ham_root / "original"
            ham_original.mkdir(parents=True)
            ham_image = ham_original / "ISIC_1.jpg"
            _write_image(ham_image, (0, 0, 0))
            pad_root = root / "pad_images"
            pad_root.mkdir()
            (pad_root / "PATIENT_1.png").write_bytes(ham_image.read_bytes())
            _write_image(pad_root / "PATIENT_2.png", (250, 250, 250))
            pad_metadata = root / "pad_metadata.csv"
            with pad_metadata.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=("img_id",))
                writer.writeheader()
                writer.writerows(
                    ({"img_id": "PATIENT_1.png"}, {"img_id": "PATIENT_2.png"})
                )
            manifest_path = ham_root / "manifests" / "ham10000_manifest.csv"
            manifest_path.parent.mkdir()
            with manifest_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=("image_id", "relative_path"),
                )
                writer.writeheader()
                writer.writerow(
                    {"image_id": "ISIC_1", "relative_path": "original/ISIC_1.jpg"}
                )

            results = compare_cross_dataset_duplicates(
                manifest_path,
                ham_root,
                pad_metadata,
                pad_root,
            )

            with results["pairs"].open(encoding="utf-8", newline="") as stream:
                pairs = list(csv.DictReader(stream))
            self.assertEqual(results["ham_images_audited"], 1)
            self.assertEqual(results["pad_images_audited"], 2)
            self.assertEqual(results["exact_duplicate_pairs"], 1)
            self.assertTrue(any(row["duplicate_type"] == "exact" for row in pairs))
            self.assertTrue(
                any(
                    row["duplicate_type"] == "near_candidate"
                    and row["candidate_only"] == "true"
                    for row in pairs
                )
            )


if __name__ == "__main__":
    unittest.main()
