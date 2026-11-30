import csv
import json
import tempfile
import unittest
from pathlib import Path

from experiments.external_eval.report import write_dataset_report


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class ExternalReportTests(unittest.TestCase):
    def test_requires_audit_and_evaluation_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "ham10000"
            output = Path(directory) / "outputs"
            with self.assertRaisesRegex(FileNotFoundError, "summary.csv"):
                write_dataset_report(root, output)

    def test_writes_attributed_separate_report_and_deterministic_figures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "data" / "external" / "ham10000"
            output = Path(directory) / "outputs" / "ham10000"
            _write_csv(
                root / "audit" / "summary.csv",
                [
                    {
                        "image_count": "3",
                        "unique_image_count": "3",
                        "unique_patient_count": "0",
                        "unique_lesion_count": "3",
                        "invalid_image_count": "0",
                        "exact_duplicate_pair_count": "0",
                        "near_duplicate_candidate_pair_count": "1",
                        "source_size_mismatch_count": "3",
                    }
                ],
            )
            _write_csv(
                root / "audit" / "class_distribution.csv",
                [
                    {"label": "Basal cell carcinoma", "count": "1"},
                    {"label": "Nevus", "count": "1"},
                    {"label": "Solar or actinic keratosis", "count": "1"},
                ],
            )
            _write_csv(
                root / "audit" / "metadata_missingness.csv",
                [
                    {"field": "patient_id", "row_count": "3", "missing_count": "3"},
                    {"field": "lesion_id", "row_count": "3", "missing_count": "0"},
                ],
            )
            (root / "metadata").mkdir()
            (root / "metadata" / "isic_collection_summary.json").write_text(
                json.dumps(
                    {
                        "dataset": "HAM10000",
                        "retrieved_at_utc": "2026-11-24T00:00:00+00:00",
                        "api_records": 3,
                        "unique_lesion_ids": 3,
                        "licenses": {"CC-BY-NC": 3},
                    }
                ),
                encoding="utf-8",
            )
            evaluation = {
                "status": "evaluated",
                "dataset": "HAM10000",
                "mapped_image_count": 2,
                "unmapped_image_count": 1,
                "mapped_label_counts": {"BCC": 1, "NEV": 1},
                "unmapped_label_counts": {"Solar or actinic keratosis": 1},
                "cwf_evaluated": False,
                "metrics": {
                    "accuracy": 0.5,
                    "macro_f1": 0.5,
                    "confusion_matrix": {
                        "rows": ["BCC", "NEV"],
                        "columns": ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"],
                        "values": [[0, 1, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0]],
                    },
                },
                "confidence_intervals": {},
            }
            output.mkdir(parents=True)
            (output / "evaluation.json").write_text(
                json.dumps(evaluation),
                encoding="utf-8",
            )
            ddi_status_path = (
                Path(directory)
                / "data"
                / "external"
                / "ddi"
                / "audit"
                / "access_status.json"
            )
            ddi_status_path.parent.mkdir(parents=True)
            ddi_status_path.write_text(
                json.dumps({"status": "registration_required", "images_acquired": False}),
                encoding="utf-8",
            )

            paths = write_dataset_report(
                root,
                output,
                ddi_status_path=ddi_status_path,
            )

            report_path = output / "reports" / "ham10000_report.md"
            self.assertIn(report_path, paths)
            self.assertTrue((output / "figures" / "ham10000_class_distribution.png").is_file())
            report = report_path.read_text(encoding="utf-8")
            self.assertIn("CC-BY-NC", report)
            self.assertIn("Solar or actinic keratosis", report)
            self.assertIn("registration_required", report)
            self.assertIn("HAM10000", report)
            self.assertIn("DDI access status", report)
            self.assertIn("not included in any combined score", report)
            self.assertNotIn("Combined score:", report)


if __name__ == "__main__":
    unittest.main()
