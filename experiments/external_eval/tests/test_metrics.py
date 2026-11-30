import unittest

import numpy as np

from experiments.external_eval.metrics import cluster_bootstrap_ci, evaluate_predictions


_CLASS_ORDER = ("ACK", "BCC", "MEL", "NEV", "SCC", "SEK")
_MAPPED = ("BCC", "MEL", "NEV")
_Y_TRUE = np.asarray(["BCC", "BCC", "MEL", "NEV"])
_PROBABILITIES = np.asarray(
    [
        [0.05, 0.70, 0.10, 0.05, 0.05, 0.05],
        [0.05, 0.20, 0.60, 0.05, 0.05, 0.05],
        [0.02, 0.05, 0.80, 0.05, 0.04, 0.04],
        [0.60, 0.10, 0.10, 0.05, 0.10, 0.05],
    ],
    dtype=float,
)
_CONFIG = {"calibration_bins": 15}


class ExternalMetricsTests(unittest.TestCase):
    def test_computes_six_way_confusion_and_mapped_class_metrics(self):
        metrics = evaluate_predictions(
            _Y_TRUE,
            _PROBABILITIES,
            _CLASS_ORDER,
            _MAPPED,
            _CONFIG,
        )

        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertAlmostEqual(metrics["macro_recall"], 0.5)
        self.assertAlmostEqual(metrics["macro_f1"], 4.0 / 9.0)
        self.assertEqual(
            metrics["confusion_matrix"]["values"],
            [[0, 1, 1, 0, 0, 0], [0, 0, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0]],
        )
        self.assertEqual(metrics["confusion_matrix"]["columns"], list(_CLASS_ORDER))
        self.assertEqual(metrics["per_class"]["BCC"]["sensitivity"], 0.5)
        self.assertEqual(metrics["per_class"]["NEV"]["sensitivity"], 0.0)
        self.assertTrue(np.isfinite(metrics["negative_log_likelihood"]))
        self.assertTrue(np.isfinite(metrics["multiclass_brier_score"]))
        self.assertTrue(np.isfinite(metrics["top_label_ece"]))

    def test_omits_auroc_when_a_mapped_class_is_absent(self):
        metrics = evaluate_predictions(
            np.asarray(["BCC", "MEL"]),
            _PROBABILITIES[:2],
            _CLASS_ORDER,
            _MAPPED,
            _CONFIG,
        )

        self.assertIsNone(metrics["per_class"]["NEV"]["auroc"])
        self.assertIn("positive and negative", metrics["per_class"]["NEV"]["auroc_reason"])

    def test_rejects_unknown_labels_invalid_probabilities_and_invalid_bin_count(self):
        with self.assertRaisesRegex(ValueError, "not in mapped_classes"):
            evaluate_predictions(
                np.asarray(["SCC"]),
                _PROBABILITIES[:1],
                _CLASS_ORDER,
                _MAPPED,
                _CONFIG,
            )
        bad_probabilities = _PROBABILITIES[:1].copy()
        bad_probabilities[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            evaluate_predictions(
                _Y_TRUE[:1],
                bad_probabilities,
                _CLASS_ORDER,
                _MAPPED,
                _CONFIG,
            )
        with self.assertRaisesRegex(ValueError, "calibration_bins"):
            evaluate_predictions(
                _Y_TRUE,
                _PROBABILITIES,
                _CLASS_ORDER,
                _MAPPED,
                {"calibration_bins": 0},
            )

    def test_cluster_bootstrap_is_reproducible_and_accepts_repeated_lesion_ids(self):
        cluster_ids = np.asarray(["lesion-1", "lesion-1", "lesion-2", "lesion-3"])
        first = cluster_bootstrap_ci(
            _Y_TRUE,
            _PROBABILITIES,
            cluster_ids,
            "accuracy",
            n_resamples=100,
            seed=20261124,
        )
        second = cluster_bootstrap_ci(
            _Y_TRUE,
            _PROBABILITIES,
            cluster_ids,
            "accuracy",
            n_resamples=100,
            seed=20261124,
        )

        self.assertEqual(first, second)
        self.assertEqual(first["point_estimate"], 0.5)
        self.assertGreaterEqual(first["lower"], 0.0)
        self.assertLessEqual(first["upper"], 1.0)
        with self.assertRaisesRegex(ValueError, "cluster_ids"):
            cluster_bootstrap_ci(
                _Y_TRUE,
                _PROBABILITIES,
                np.asarray(["lesion-1", "", "lesion-2", "lesion-3"]),
                "accuracy",
                n_resamples=10,
                seed=1,
            )


if __name__ == "__main__":
    unittest.main()
