import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from experiments.external_eval.audit import audit_dataset


_FIELDS = [
    "image_id",
    "relative_path",
    "ground_truth_label",
    "diagnosis_1",
    "diagnosis_2",
    "diagnosis_3",
    "patient_id",
    "lesion_id",
    "sha256",
    "width",
    "height",
    "format",
    "byte_count",
    "source_url",
    "dataset_source",
    "license",
    "attribution",
    "downloaded_at_utc",
]


def _write_image(path, color):
    Image.new("RGB", (10, 8), color=color).save(path, format="JPEG")


def _manifest_row(image_id, path, label, patient_id="", lesion_id=""):
    return {
        "image_id": image_id,
        "relative_path": f"original/{path.name}",
        "ground_truth_label": label,
        "diagnosis_1": "Benign",
        "diagnosis_2": "",
        "diagnosis_3": label,
        "patient_id": patient_id,
        "lesion_id": lesion_id,
        "sha256": "",
        "width": "",
        "height": "",
        "format": "",
        "byte_count": "",
        "source_url": "",
        "dataset_source": "ISIC collection 212",
        "license": "CC-BY-NC",
        "attribution": "MILK study team",
        "downloaded_at_utc": "",
    }


class HamAuditTests(unittest.TestCase):
    def test_audits_classes_identifiers_image_quality_and_duplicate_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_root = root / "original"
            image_root.mkdir()
            black_path = image_root / "ISIC_0000001.jpg"
            _write_image(black_path, (0, 0, 0))
            exact_duplicate_path = image_root / "ISIC_0000002.jpg"
            exact_duplicate_path.write_bytes(black_path.read_bytes())
            _write_image(image_root / "ISIC_0000003.jpg", (250, 250, 250))
            (image_root / "ISIC_0000004.jpg").write_bytes(b"not an image")

            rows = [
                _manifest_row("ISIC_0000001", black_path, "Nevus", "patient-1", "lesion-1"),
                _manifest_row(
                    "ISIC_0000002",
                    exact_duplicate_path,
                    "Nevus",
                    "patient-1",
                    "lesion-1",
                ),
                _manifest_row(
                    "ISIC_0000003",
                    image_root / "ISIC_0000003.jpg",
                    "Basal cell carcinoma",
                    "patient-2",
                    "lesion-2",
                ),
                _manifest_row("ISIC_0000004", image_root / "ISIC_0000004.jpg", ""),
            ]
            manifest_path = root / "manifests" / "ham10000_manifest.csv"
            manifest_path.parent.mkdir()
            with manifest_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=_FIELDS)
                writer.writeheader()
                writer.writerows(rows)

            outputs = audit_dataset(manifest_path, root)

            with outputs["summary"].open(encoding="utf-8", newline="") as stream:
                summary = next(csv.DictReader(stream))
            with outputs["class_distribution"].open(
                encoding="utf-8", newline=""
            ) as stream:
                classes = {row["label"]: int(row["count"]) for row in csv.DictReader(stream)}
            with outputs["invalid_images"].open(encoding="utf-8", newline="") as stream:
                invalid_rows = list(csv.DictReader(stream))
            with outputs["exact_duplicates"].open(
                encoding="utf-8", newline=""
            ) as stream:
                exact_rows = list(csv.DictReader(stream))
            with outputs["near_duplicate_candidates"].open(
                encoding="utf-8", newline=""
            ) as stream:
                near_rows = list(csv.DictReader(stream))

            self.assertEqual(summary["image_count"], "4")
            self.assertEqual(summary["unique_patient_count"], "2")
            self.assertEqual(summary["unique_lesion_count"], "2")
            self.assertEqual(summary["invalid_image_count"], "1")
            self.assertEqual(classes["Nevus"], 2)
            self.assertEqual(classes["Basal cell carcinoma"], 1)
            self.assertEqual(classes[""], 1)
            self.assertEqual(len(invalid_rows), 1)
            self.assertEqual(len(exact_rows), 1)
            self.assertTrue(any(row["hamming_distance"] == "0" for row in near_rows))


if __name__ == "__main__":
    unittest.main()
