# -*- coding: utf-8 -*-
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, os.pardir))
sys.path.insert(0, ROOT)

import common as C
import d24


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
