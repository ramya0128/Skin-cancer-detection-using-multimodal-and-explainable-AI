import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.image_integrity import (
    apply_classifier_perturbation,
    paired_before_after,
    validate_robustness_record,
)


class ClassifierRobustnessTests(unittest.TestCase):
    def test_supported_perturbations_are_paired_and_deterministic(self):
        image = torch.full((1, 3, 224, 224), 128, dtype=torch.uint8)
        original = np.asarray([[0.7, 0.3]])
        transformed = np.asarray([[0.65, 0.35]])

        first = apply_classifier_perturbation(
            image, "brightness", {"factor": 1.1}, seed=42
        )
        second = apply_classifier_perturbation(
            image, "brightness", {"factor": 1.1}, seed=42
        )
        torch.testing.assert_close(first, second)

        paired = paired_before_after(original, transformed)
        np.testing.assert_array_equal(paired["confidence_delta"], transformed - original)

    def test_unknown_and_invalid_perturbations_are_rejected(self):
        image = torch.zeros((1, 3, 224, 224), dtype=torch.uint8)
        with self.assertRaisesRegex(ValueError, "unknown perturbation"):
            apply_classifier_perturbation(image, "tamper_detection", {}, seed=1)
        with self.assertRaisesRegex(ValueError, "factor"):
            apply_classifier_perturbation(
                image, "brightness", {"factor": -1.0}, seed=1
            )

    def test_robustness_record_never_creates_tamper_detector_claim(self):
        record = {
            "task": "classifier_robustness",
            "detector_present": False,
            "ground_truth_tampering_masks": [],
        }
        self.assertEqual(validate_robustness_record(record), record)
        with self.assertRaisesRegex(ValueError, "detector_present"):
            validate_robustness_record(
                {"task": "classifier_robustness", "detector_present": True}
            )
