import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from q63_kernel import fit_scaler, kernel_totals, select_top_events, summarize, summarize_top_events
from train_classifier import design


class EvidenceTests(unittest.TestCase):
    def test_kernel_totals_and_recovery(self):
        # Two distinct admitted facts can have the same embedding.
        cos = np.array([[.9, .9, .4], [.6, .2, .8], [.5, .5, .5]], np.float32)
        allow = np.array([[True, True, True], [False, True, False], [False, False, False]])
        labels = np.array([1, 1, 3])
        total = kernel_totals(cos, allow)
        count, q, s, _, _ = summarize(cos, allow, labels)
        np.testing.assert_array_equal(count, [[0, 2, 0, 1], [0, 1, 0, 0], [0, 0, 0, 0]])
        expected = np.exp(np.array([1, 5, 10]) * (cos[1, 1] - 1))
        np.testing.assert_allclose(total[1], expected, rtol=1e-6)
        np.testing.assert_array_equal(total[2], 0)
        np.testing.assert_allclose(q * total[:, :, None] / count[:, None, :].clip(1), s)
        np.testing.assert_allclose((s * count[:, None, :]).sum(2), total, rtol=1e-6)

    def test_matched_event_selection(self):
        tokens = np.zeros((2, 2, 32, 6), np.float32)
        mask = np.zeros((2, 2, 32), bool)
        facts = np.full(mask.shape, -1)
        cos = np.full((2, 35), .5, np.float32)
        cos[:, 34] = .9
        allow = np.ones((2, 35), bool)
        allow[:, 34] = False
        allow[1] = False
        # Global label 2 stays label 2 for a target-side token.
        select_top_events(tokens[:, 1], mask[:, 1], facts[:, 1], cos, allow,
                          np.full(35, 2), np.arange(5, 40), side=1)
        np.testing.assert_array_equal(facts[0, 1], np.arange(5, 37))
        np.testing.assert_array_equal(facts[1], -1)
        np.testing.assert_array_equal(tokens[0, 1, :, 2], 1)
        np.testing.assert_array_equal(tokens[0, 1, :, 5], 1)
        raw = summarize_top_events(tokens, mask, np.array([[0, 34], [0, 0]]))
        np.testing.assert_array_equal(raw[0, [14, 18, 22]], 1)
        np.testing.assert_array_equal(raw[1], 0)

    def test_fit_scaling_and_masks(self):
        raw = np.tile([[0.], [2.], [200.]], (1, 6))
        mean, scale = fit_scaler(raw, 2)
        np.testing.assert_array_equal(mean, 1)
        np.testing.assert_array_equal(scale, 1)
        scaled = (raw - mean) / scale
        scope = dict(x_fit=np.ones((2, 146)), x_eval=np.ones((1, 146)),
                     T6_fit=scaled[:2], T6_eval=scaled[2:])
        x = design(scope, "Q24T6")
        np.testing.assert_array_equal(x[:, :107], 1)
        np.testing.assert_array_equal(x[:, 107:131], 0)
        np.testing.assert_array_equal(x[:, 131:137], scaled)
        np.testing.assert_array_equal(x[:, 137:], 0)
        np.testing.assert_array_equal(design(scope, "Full"), 1)
        s24 = design(scope, "S24")
        np.testing.assert_array_equal(s24[:, :83], 1)
        np.testing.assert_array_equal(s24[:, 83:107], 0)
        np.testing.assert_array_equal(s24[:, 107:131], 1)
        np.testing.assert_array_equal(s24[:, 131:], 0)
