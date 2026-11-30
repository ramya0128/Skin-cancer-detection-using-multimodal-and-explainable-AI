import math
import tempfile
import unittest
import hashlib
import platform
import sys
from pathlib import Path

import numpy as np

from research_demo.data_utils import (
    classification_metrics,
    environment_report,
    load_npz_safely,
    verify_artifact_hash,
    validate_aligned_rows,
)


class SafeArtifactLoadingTests(unittest.TestCase):
    def test_skips_object_arrays_without_blocking_numeric_artifact_data(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "mixed.npz"
            np.savez(
                path,
                probabilities=np.asarray([[0.7, 0.3]], dtype=np.float32),
                object_metadata=np.asarray(["metadata"], dtype=object),
            )

            arrays, skipped = load_npz_safely(path)

        np.testing.assert_allclose(arrays["probabilities"], [[0.7, 0.3]])
        self.assertIn("object_metadata", skipped)


class ClassificationMetricsTests(unittest.TestCase):
    def test_reports_metrics_and_support_from_aligned_saved_probabilities(self):
        labels = np.asarray([0, 1, 1])
        probabilities = np.asarray(
            [[0.9, 0.1], [0.2, 0.8], [0.8, 0.2]],
            dtype=np.float64,
        )

        result = classification_metrics(labels, probabilities, ["A", "B"])

        self.assertAlmostEqual(result["accuracy"], 2 / 3)
        self.assertAlmostEqual(result["macro_f1"], 2 / 3)
        self.assertAlmostEqual(
            result["nll"],
            -(math.log(0.9) + math.log(0.8) + math.log(0.2)) / 3,
        )
        self.assertEqual(result["support"], {"A": 1, "B": 2})

    def test_rejects_misaligned_or_invalid_probability_arrays(self):
        with self.assertRaisesRegex(ValueError, "row counts"):
            classification_metrics(
                np.asarray([0, 1]),
                np.asarray([[0.8, 0.2]]),
                ["A", "B"],
            )

        with self.assertRaisesRegex(ValueError, "finite"):
            classification_metrics(
                np.asarray([0]),
                np.asarray([[np.nan, 1.0]]),
                ["A", "B"],
            )


class ArtifactIntegrityTests(unittest.TestCase):
    def test_rejects_artifact_hash_mismatch_and_missing_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "artifact.bin"
            path.write_bytes(b"known")
            result = verify_artifact_hash(path, "wrong")
            self.assertFalse(result["valid"])
            self.assertIn("SHA-256 mismatch", result["error"])
            missing = verify_artifact_hash(path.parent / "missing.bin", "abc")
            self.assertFalse(missing["valid"])
            self.assertIn("missing", missing["error"].lower())

    def test_validates_hash_and_environment_report(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "artifact.bin"
            payload = b"integrity"
            path.write_bytes(payload)
            expected = hashlib.sha256(payload).hexdigest()
            self.assertTrue(verify_artifact_hash(path, expected)["valid"])

        report = environment_report()
        self.assertEqual(report["platform"], platform.platform())
        self.assertEqual(report["python"], sys.version)
        self.assertIn("numpy", report["packages"])
        self.assertIn("streamlit", report["packages"])
        self.assertIn("torch", report["packages"])

    def test_rejects_duplicate_or_misaligned_row_keys(self):
        train_keys = np.asarray(["P1", "P2", "P3"])
        probabilities = np.asarray([[0.7, 0.3], [0.4, 0.6], [0.2, 0.8]])
        validate_aligned_rows(
            train_keys,
            np.asarray([0, 1, 1]),
            probabilities,
            key_name="train_img_ids",
        )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_aligned_rows(
                np.asarray(["P1", "P1"]),
                np.asarray([0, 1]),
                np.asarray([[0.5, 0.5], [0.5, 0.5]]),
                key_name="row_keys",
            )
        with self.assertRaisesRegex(ValueError, "counts"):
            validate_aligned_rows(
                np.asarray(["P1", "P2"]),
                np.asarray([0]),
                np.asarray([[0.5, 0.5]]),
                key_name="row_keys",
            )


if __name__ == "__main__":
    unittest.main()
