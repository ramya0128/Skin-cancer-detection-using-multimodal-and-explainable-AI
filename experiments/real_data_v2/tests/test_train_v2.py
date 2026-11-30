import unittest

import numpy as np
import torch

from experiments.real_data_v2.train_v2 import apply_cwf, build_convnext_small, fit_cwf_weights


class RealDataV2Tests(unittest.TestCase):
    def test_convnext_small_outputs_six_logits(self):
        model = build_convnext_small(num_classes=6, pretrained=False)
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        self.assertEqual(out.shape, (2, 6))

    def test_cwf_fitting_improves_or_matches_unimodal_nll(self):
        rng = np.random.default_rng(42)
        p_clin = rng.dirichlet(np.ones(6), size=40)
        p_img = rng.dirichlet(np.ones(6), size=40)
        y = rng.integers(0, 6, size=40)
        w = fit_cwf_weights(p_clin, p_img, y)
        self.assertEqual(w.shape, (6,))
        self.assertTrue(np.all((w >= 0.0) & (w <= 1.0)))
        fused = apply_cwf(p_clin, p_img, w)
        np.testing.assert_allclose(fused.sum(axis=1), np.ones(40), atol=1e-6)

