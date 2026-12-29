"""Check post-standardization coordinate selection without fitting a model."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_classifier import design


class StageMasksTest(unittest.TestCase):
    def setUp(self):
        self.values = np.arange(1, 3 * 146 + 1, dtype=np.float32).reshape(3, 146)
        self.scope = {"x_fit": self.values[:2], "x_eval": self.values[2:]}

    def test_main_stages_share_standardized_prefix(self):
        for arm, cutoff in (("AB", 71), ("AB+S4", 75), ("ABR", 83), ("Full", 146)):
            with self.subTest(arm=arm):
                masked = design(self.scope, arm)
                np.testing.assert_array_equal(masked[:, :cutoff], self.values[:, :cutoff])
                np.testing.assert_array_equal(masked[:, cutoff:], 0)
        s4, abr = (design(self.scope, arm) for arm in ("AB+S4", "ABR"))
        np.testing.assert_array_equal(np.flatnonzero((s4 != abr).any(axis=0)), np.arange(75, 83))
        np.testing.assert_array_equal(self.values, np.arange(1, 3 * 146 + 1).reshape(3, 146))

    def test_within_type_means_are_not_a_prefix(self):
        expected = {
            "Q24": np.arange(107),
            "S24": np.r_[np.arange(83), np.arange(107, 131)],
            "QS48": np.arange(131),
        }
        for arm, columns in expected.items():
            with self.subTest(arm=arm):
                np.testing.assert_array_equal(np.flatnonzero(design(self.scope, arm)[0]), columns)
