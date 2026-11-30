import csv
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from experiments.external_eval.cli import main


def _record():
    return {
        "isic_id": "ISIC_0024306",
        "files": {"full": {"size": 20}},
        "metadata": {"clinical": {"lesion_id": "IL_7252831"}},
        "copyright_license": "CC-BY-NC",
    }


class AcquisitionCliTests(unittest.TestCase):
    def test_dry_run_reports_estimate_without_downloading_or_writing_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "ham10000"
            output = io.StringIO()
            with (
                patch("experiments.external_eval.cli.list_ham10000_records", return_value=[_record()]),
                patch("experiments.external_eval.cli.download_ham10000") as download,
                contextlib.redirect_stdout(output),
            ):
                result = main(
                    [
                        "acquire",
                        "--dataset",
                        "ham10000",
                        "--root",
                        str(root),
                        "--dry-run",
                    ]
                )

            self.assertEqual(result, 0)
            self.assertFalse(download.called)
            self.assertFalse(root.exists())
            self.assertIn('"records": 1', output.getvalue())
            self.assertIn('"advertised_bytes": 20', output.getvalue())

    def test_acquisition_saves_source_listing_and_summary_before_download(self):
        record = _record()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "ham10000"
            manifest = root / "manifests" / "ham10000_manifest.csv"
            output = io.StringIO()

            def fake_download(_records, _root, _opener):
                manifest.parent.mkdir(parents=True)
                with manifest.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(
                        stream,
                        fieldnames=("byte_count", "size_matches_source_metadata", "sha256"),
                    )
                    writer.writeheader()
                    writer.writerow(
                        {
                            "byte_count": "20",
                            "size_matches_source_metadata": "true",
                            "sha256": "fixture-hash",
                        }
                    )
                return manifest

            with (
                patch("experiments.external_eval.cli.list_ham10000_records", return_value=[record]),
                patch(
                    "experiments.external_eval.cli.download_ham10000",
                    side_effect=fake_download,
                ) as download,
                contextlib.redirect_stdout(output),
            ):
                result = main(
                    [
                        "acquire",
                        "--dataset",
                        "ham10000",
                        "--root",
                        str(root),
                    ]
                )

            metadata = root / "metadata"
            saved_records = json.loads(
                (metadata / "isic_collection_records.json").read_text(encoding="utf-8")
            )
            summary = json.loads(
                (metadata / "isic_collection_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(result, 0)
            self.assertEqual(saved_records, [record])
            self.assertEqual(summary["api_records"], 1)
            self.assertEqual(summary["unique_lesion_ids"], 1)
            self.assertEqual(summary["records_with_patient_id"], 0)
            self.assertEqual(summary["verified_downloaded_bytes"], 20)
            self.assertEqual(summary["source_size_mismatch_count"], 0)
            download.assert_called_once()
            self.assertEqual(json.loads(output.getvalue())["manifest"], str(manifest))

    def test_audit_command_runs_without_refetching_isic(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outputs = {"summary": root / "summary.csv"}
            output = io.StringIO()
            with (
                patch("experiments.external_eval.cli.audit_dataset", return_value=outputs) as audit,
                patch(
                    "experiments.external_eval.cli.compare_cross_dataset_duplicates",
                    return_value={"comparison_available": True},
                ) as duplicates,
                patch("experiments.external_eval.cli.list_ham10000_records") as listing,
                contextlib.redirect_stdout(output),
            ):
                result = main(
                    [
                        "audit",
                        "--dataset",
                        "ham10000",
                        "--root",
                        str(root),
                    ]
                )

            self.assertEqual(result, 0)
            audit.assert_called_once_with(root / "manifests" / "ham10000_manifest.csv", root)
            listing.assert_not_called()
            duplicates.assert_called_once()
            self.assertEqual(json.loads(output.getvalue())["summary"], str(outputs["summary"]))

    def test_evaluate_command_writes_separate_six_way_external_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "ham10000"
            manifest_path = root / "manifests" / "ham10000_manifest.csv"
            manifest_path.parent.mkdir(parents=True)
            rows = [
                {
                    "image_id": "ISIC_1",
                    "relative_path": "original/ISIC_1.jpg",
                    "ground_truth_label": "Basal cell carcinoma",
                    "lesion_id": "lesion-1",
                },
                {
                    "image_id": "ISIC_2",
                    "relative_path": "original/ISIC_2.jpg",
                    "ground_truth_label": "Melanoma, NOS",
                    "lesion_id": "lesion-2",
                },
                {
                    "image_id": "ISIC_3",
                    "relative_path": "original/ISIC_3.jpg",
                    "ground_truth_label": "Nevus",
                    "lesion_id": "lesion-3",
                },
            ]
            pd.DataFrame(rows).to_csv(manifest_path, index=False)
            checkpoint = Path(directory) / "vit.pt"
            checkpoint.write_bytes(b"fixture checkpoint")
            output_root = Path(directory) / "outputs" / "ham10000"
            prediction_rows = [
                {
                    "image_id": row["image_id"],
                    "p_ACK": 0.01,
                    "p_BCC": 0.90 if index == 0 else 0.01,
                    "p_MEL": 0.90 if index == 1 else 0.01,
                    "p_NEV": 0.90 if index == 2 else 0.01,
                    "p_SCC": 0.03,
                    "p_SEK": 0.04,
                    "argmax_index": index + 1,
                    "argmax_class": ("BCC", "MEL", "NEV")[index],
                }
                for index, row in enumerate(rows)
            ]
            with (
                patch("experiments.external_eval.cli.verify_model_contract"),
                patch(
                    "experiments.external_eval.cli.predict_external_images",
                    return_value=pd.DataFrame(prediction_rows),
                ),
                patch(
                    "experiments.external_eval.cli.cluster_bootstrap_ci",
                    return_value={"lower": 0.5, "upper": 1.0, "point_estimate": 1.0},
                ) as bootstrap,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                result = main(
                    [
                        "evaluate",
                        "--dataset",
                        "ham10000",
                        "--root",
                        str(root),
                        "--output-root",
                        str(output_root),
                        "--checkpoint",
                        str(checkpoint),
                        "--device",
                        "cpu",
                    ]
                )

            self.assertEqual(result, 0)
            evaluation = json.loads(
                (output_root / "evaluation.json").read_text(encoding="utf-8")
            )
            mapping = pd.read_csv(output_root / "label_mapping.csv")
            predictions = pd.read_csv(output_root / "predictions.csv")
            self.assertEqual(evaluation["mapped_image_count"], 3)
            self.assertEqual(evaluation["unmapped_image_count"], 0)
            self.assertFalse(evaluation["cwf_evaluated"])
            self.assertEqual(len(mapping), 3)
            self.assertEqual(predictions["image_id"].tolist(), ["ISIC_1", "ISIC_2", "ISIC_3"])
            self.assertGreaterEqual(bootstrap.call_count, 1)


if __name__ == "__main__":
    unittest.main()
