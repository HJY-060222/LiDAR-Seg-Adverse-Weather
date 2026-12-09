# -*- coding: utf-8 -*-
import os
import sys
import unittest
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, os.pardir))
sys.path.insert(0, ROOT)

import common as C
import d24
import d25


class TestRedLine(unittest.TestCase):
    def test_test_split_rejected(self):
        with self.assertRaises(ValueError):
            C.check_split("test")

    def test_forward_requires_allowed_split(self):
        with self.assertRaises(ValueError):
            C.forward_frame(None, "fake", "cpu", "test")


class TestD24(unittest.TestCase):
    def test_features_match_v4_base(self):
        self.assertEqual(d24.FEATURES, ["margin_mean", "margin_max", "log_area",
                                        "dist_median", "n_rings", "row_span", "col_span"])

    def test_recall_band(self):
        self.assertEqual(C.recall_band(0.3299, 0.3298994), "1.00x_v2b_recall")
        self.assertEqual(C.recall_band(0.3135, 0.3298994), "0.95x_v2b_recall")
        self.assertIsNone(C.recall_band(0.30, 0.3298994))

    def test_frontier_unit_conversion(self):
        f = C.frontier_totals()
        self.assertAlmostEqual(f["1.00x_v2b_recall"]["frontier_fp_total"]["bias"], 808.0, places=6)
        self.assertLess(f["0.95x_v2b_recall"]["frontier_fp_total"]["bias"], 808.0)


class TestD25(unittest.TestCase):
    def test_labels_not_features(self):
        self.assertFalse(any(k.startswith("y_") or k.startswith("gtpx_") for k in d25.FEATURE_KEYS))

    def test_apply_bias_suppresses_only_absent(self):
        lg = np.zeros((3, 1, 1), dtype=np.float64)
        lg[0, 0, 0] = 1.0
        lg[1, 0, 0] = 0.8
        lg[2, 0, 0] = 0.1
        pred = lg.argmax(0)
        out = d25._apply_bias(lg, pred, [2], -1.0)
        self.assertEqual(int(out[0, 0]), 0)

    def test_absent_direction_uses_present_probability(self):
        self.assertTrue(d25.is_absent(0.05, 0.9))
        self.assertFalse(d25.is_absent(0.2, 0.9))
        self.assertFalse(d25.is_absent(0.8, 0.9))
        self.assertFalse(d25.is_absent(None, 0.9))

    def test_apply_suppress_maps_to_allowed(self):
        lg = np.zeros((20, 1, 1), dtype=np.float64)
        lg[0, 0, 0] = 0.0
        lg[1, 0, 0] = 2.0
        lg[2, 0, 0] = 1.5
        lg[3, 0, 0] = 0.2
        pred = lg.argmax(0)  # 1
        out = d25._apply_suppress(lg, pred, [1])
        self.assertNotEqual(int(out[0, 0]), 1)
        self.assertEqual(int(out[0, 0]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
