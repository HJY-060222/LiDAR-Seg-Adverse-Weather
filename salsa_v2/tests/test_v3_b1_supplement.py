# -*- coding: utf-8 -*-
"""补齐脚本的单元测试：不写用户产物，只用临时目录验证派生逻辑。"""
import os
import sys
import json
import shutil
import tempfile
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import v3_b1_supplement as SUP


class TestSupplementHelpers(unittest.TestCase):
    def test_sha256_and_jdump_jload(self):
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "a.json")
            SUP.jdump(p, {"x": 1, "y": [2, 3]})
            self.assertEqual(SUP.jload(p), {"x": 1, "y": [2, 3]})
            self.assertEqual(len(SUP.sha256(p)), 64)
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_safe_copy_no_overwrite_leak(self):
        d = tempfile.mkdtemp()
        try:
            a = os.path.join(d, "a.txt"); b = os.path.join(d, "b.txt")
            open(a, "w").write("one")
            SUP.safe_copy(a, b)
            open(a, "w").write("two")
            SUP.safe_copy(a, b)
            self.assertEqual(open(b).read(), "two")
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_test_redline_declared(self):
        self.assertIn("forbidden", SUP.TEST_RED_LINE)
        self.assertIn("train/val", SUP.TEST_RED_LINE)


class TestEpoch1Derivation(unittest.TestCase):
    def test_ratio_math_matches_formula(self):
        # 用脚本内真实源做只读派生，核对 ratio = lambda * ||∇part|| / ||∇v2b||
        cfg = SUP.jload(os.path.join(SUP.B1, "step0_calibration.json"))
        tm = SUP.jload(os.path.join(SUP.B1, "timing", "timing_B1_full_s42.json"))
        ln = tm["first_batch"]["logit_grad_norms"]
        rec = SUP.build_epoch1_smoke()
        self.assertAlmostEqual(rec["grad_ratio_D"],
                               cfg["lambda_d"] * ln["D"] / ln["v2b"], places=12)
        self.assertAlmostEqual(rec["grad_ratio_V"],
                               cfg["lambda_v"] * ln["V"] / ln["v2b"], places=12)
        self.assertEqual(rec["gpu_peak_reserved_MiB"], tm["peak_reserved_MiB"])

    def test_sentinel_flag_consistent_with_rule(self):
        rec = SUP.build_epoch1_smoke()
        gt1 = rec["grad_ratio_D"] > 1.0 or rec["grad_ratio_V"] > 1.0
        mem = rec["gpu_peak_reserved_MiB"] > rec["gpu_limit_MiB"]
        # 规则是合取：比值>1 且伴随异常，或显存逼近上限，才停机。
        expect = bool((gt1 and rec["ratio_above_one"] and rec["companion_anomaly"]) or mem)
        self.assertEqual(rec["sentinel_stop_triggered"], expect)
        self.assertEqual(rec["ratio_above_one"], gt1)


class TestCompareDerivation(unittest.TestCase):
    def test_compare_has_all_tables_and_arms(self):
        cmp = SUP.build_compare()
        for k in ("table1_raw_argmax", "table2_equal_recall", "table3_sequence"):
            self.assertIn(k, cmp)
        arms = set(cmp["table1_raw_argmax"]["arms"])
        self.assertTrue({"full_v2", "full_lovasz_v2b", "undiluted_maxp", "B1_full"} <= arms)
        self.assertEqual(cmp["overall"], "NO_GO_SEED42")
        self.assertIn("forbidden", cmp["test_access"])


if __name__ == "__main__":
    unittest.main()
