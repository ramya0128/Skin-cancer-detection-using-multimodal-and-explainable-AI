import unittest

import numpy as np
from PIL import Image
import torch

from experiments.image_integrity import SUPPORTED_PERTURBATIONS, apply_classifier_perturbation
from experiments.robustness.transforms import (
    DEFAULT_SEVERITY_SPECS,
    PLANNED_MANIPULATIONS,
    apply_manipulation,
)


class RobustnessTransformsTests(unittest.TestCase):
    def setUp(self):
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        arr[16:48, 16:48] = [180, 110, 90]
        arr[:, :16] = [40, 80, 120]
        self.sample_image = Image.fromarray(arr, mode="RGB")

    def test_all_ten_planned_manipulations_run_and_are_deterministic(self):
        self.assertEqual(len(PLANNED_MANIPULATIONS), 10)
        for manip in PLANNED_MANIPULATIONS:
            for severity, params in DEFAULT_SEVERITY_SPECS[manip].items():
                first = apply_manipulation(self.sample_image, manip, params, seed=1234)
                second = apply_manipulation(self.sample_image, manip, params, seed=1234)
                self.assertEqual(first.image.size, self.sample_image.size)
                self.assertEqual(first.image.mode, "RGB")
                np.testing.assert_array_equal(
                    np.asarray(first.image), np.asarray(second.image),
                    err_msg=f"Non-deterministic output for {manip}/{severity}",
                )
                if manip == "occlusion":
                    self.assertIsNotNone(first.mask)
                    self.assertEqual(first.scope, "localized")
                    self.assertEqual(first.category, "localized_manipulation")
                    mask_arr = np.asarray(first.mask)
                    self.assertEqual(mask_arr.shape, (64, 64))
                    self.assertTrue(np.any(mask_arr == 255))
                    self.assertTrue(set(np.unique(mask_arr)).issubset({0, 255}))
                else:
                    self.assertIsNone(first.mask)
                    self.assertEqual(first.scope, "global")

    def test_occlusion_modes_and_invalid_parameters(self):
        for fill_mode in ("constant", "blur", "patch"):
            res = apply_manipulation(
                self.sample_image,
                "occlusion",
                {"area_fraction": 0.25, "fill_mode": fill_mode},
                seed=7,
            )
            self.assertIsNotNone(res.mask)
            self.assertEqual(np.asarray(res.mask).sum() > 0, True)

        with self.assertRaisesRegex(ValueError, "unknown manipulation"):
            apply_manipulation(self.sample_image, "nonexistent", {}, seed=1)
        with self.assertRaisesRegex(ValueError, "seed"):
            apply_manipulation(self.sample_image, "brightness", {"factor": 1.1}, seed=-1)
        with self.assertRaisesRegex(ValueError, "quality"):
            apply_manipulation(self.sample_image, "jpeg_compression", {"quality": 100}, seed=1)
        with self.assertRaisesRegex(ValueError, "scale"):
            apply_manipulation(self.sample_image, "crop", {"scale": 1.5}, seed=1)

    def test_image_integrity_delegates_all_supported_perturbations(self):
        tensor = torch.randint(0, 255, (2, 3, 64, 64), dtype=torch.uint8)
        param_map = {
            "blur": {"radius": 1.0},
            "noise": {"std": 5.0},
            "brightness": {"factor": 1.1},
            "contrast": {"factor": 1.2},
            "color_shift": {"saturation_factor": 1.3, "hue_shift": 0.05},
            "crop": {"scale": 0.8},
            "occlusion": {"area_fraction": 0.15, "fill_mode": "constant"},
            "patch_replacement": {"area_fraction": 0.15},
            "compression": {"quality": 40},
        }
        self.assertEqual(set(param_map.keys()), SUPPORTED_PERTURBATIONS)
        for name, params in param_map.items():
            out = apply_classifier_perturbation(tensor, name, params, seed=99)
            self.assertEqual(out.shape, tensor.shape)
            self.assertEqual(out.dtype, torch.uint8)

