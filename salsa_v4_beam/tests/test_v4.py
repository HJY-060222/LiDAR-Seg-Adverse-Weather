# -*- coding: utf-8 -*-
"""V4 自检：连通域、干预对照、指标单位、阈值嵌套、test 红线。"""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, os.pardir))
sys.path.insert(0, ROOT)

import adapter as A
import metrics as M
import regions as R
import intervene as I
import verifier as V


class TestRegions(unittest.TestCase):
    def test_azimuth_wrap_connected_once(self):
        m = np.zeros((64, 2048), dtype=bool)
        m[10, 2047] = True
        m[10, 0] = True
        lab, n = R.label_regions(m)
        self.assertEqual(n, 1)
        self.assertEqual(lab[10, 2047], lab[10, 0])

    def test_row_not_wrapped(self):
        m = np.zeros((64, 2048), dtype=bool)
        m[0, 5] = True
        m[63, 5] = True
        lab, n = R.label_regions(m)
        self.assertEqual(n, 2)

    def test_single_beam_and_empty(self):
        m = np.zeros((64, 2048), dtype=bool)
        lab, n = R.label_regions(m)
        self.assertEqual(n, 0)
        m[3, 4] = True
        lab, n = R.label_regions(m)
        self.assertEqual(n, 1)
        self.assertEqual(int((lab == 1).sum()), 1)

    def test_window_wrap_and_clip(self):
        m = np.zeros((64, 2048), dtype=bool)
        m[0, 2047] = True
        w = R.expand_window(m, 2, 4)
        self.assertTrue(w[0, 0])          # 列环绕
        self.assertFalse(w[-1, 0])        # 行裁剪


class TestIntervention(unittest.TestCase):
    def test_odd_even_complement_and_Q_untouched(self):
        x = np.zeros((2, 64, 2048), dtype=np.float32)
        x[0] = 1.0
        x[1] = 0.5
        m = np.ones((64, 2048), dtype=bool)
        ring = (64 - 1 - np.arange(64)[:, None]) * np.ones((1, 2048), dtype=np.int64)
        reg = np.zeros((64, 2048), dtype=bool)
        reg[10, 100] = True
        reg[11, 100] = True  # 两行不同奇偶
        win = R.expand_window(reg, 2, 4)
        v = I.make_views(x, m, ring, win, reg)
        self.assertIsNotNone(v)
        self.assertTrue((v["Q_a"] & v["del_a"]).sum() == 0)
        self.assertTrue((v["Q_b"] & v["del_b"]).sum() == 0)
        self.assertTrue((v["del_a"] & v["del_b"]).sum() == 0)
        # Q 未被删：视图在该点仍保留原值
        # Q_a = R∩even ring；row11(ring=52,even) 属于 Q_a，view_a 不得删它
        self.assertTrue(v["Q_a"][11, 100])
        self.assertEqual(v["view_a"][0][0, 11, 100], 1.0)
        # row10(ring=53,odd) 属于 del_a，view_a 必须清零
        self.assertTrue(v["del_a"][10, 100])
        self.assertEqual(v["view_a"][0][0, 10, 100], 0.0)

    def test_random_bucket_count_matches_and_degenerate(self):
        echo = np.ones((4, 4), dtype=bool)
        anchors = np.zeros((4, 4), dtype=bool)
        anchors[0, 0] = True
        dele = np.zeros((4, 4), dtype=bool)
        dele[0, 1] = True
        dele[1, 0] = True
        buckets = np.zeros((4, 4), dtype=int)
        pool = echo.copy()
        mask, ov, deg = I.matched_random_delete(np.zeros((4, 4)), echo, anchors, dele, buckets, 1, pool)
        self.assertEqual(int(mask.sum()), 2)
        self.assertFalse(mask[0, 0])

    def test_degenerate_when_random_equals_only_original(self):
        echo = np.zeros((4, 4), dtype=bool)
        echo[0, 1] = True
        anchors = np.zeros((4, 4), dtype=bool)
        dele = np.zeros((4, 4), dtype=bool)
        dele[0, 1] = True
        buckets = np.zeros((4, 4), dtype=int)
        mask, ov, deg = I.matched_random_delete(np.zeros((4, 4)), echo, anchors, dele, buckets, 1, echo)
        self.assertTrue(deg)

    def test_margin(self):
        lg = np.zeros((20, 2, 2))
        lg[19] = 2.0
        lg[18] = 1.0
        q = np.zeros((2, 2), dtype=bool)
        q[0, 0] = True
        r = I.margin_stats(lg, q, 19)
        self.assertAlmostEqual(r["mean"], 1.0)
        self.assertEqual(r["win_frac"], 1.0)


class TestMetrics(unittest.TestCase):
    def test_blank_fp_three_units(self):
        cm = np.zeros((3, 20, 20), dtype=np.int64)
        cm[0, 19, 1] = 4      # 帧0 无 sign GT，4 个 sign FP
        cm[1, 19, 1] = 3      # 帧1 无 sign GT，3 个
        cm[1, 19, 19] = 2     # 帧1 有 2 个 TP -> 不再是空白帧
        cm[2, 19, 1] = 100    # 帧2 有 sign GT -> 不计空白
        cm[2, 19, 19] = 5
        r = M.blank_fp_from_cm_stack(cm, 19)
        self.assertEqual(r["n_absent_frames"], 1)
        self.assertEqual(r["fp_pixels"], 4)
        self.assertEqual(r["frames_with_fp"], 1)

    def test_pred_zero_counts_as_error_not_ignore(self):
        cm = np.zeros((20, 20))
        cm[19, 1] = 5     # pred=19, true=1 -> sign FP
        cm[0, 19] = 3     # pred=0, true=19 -> sign 漏报，须计入 recall 分母
        cm[1, 0] = 99     # true=0 ignore -> 必须清零
        v = M._valid_stack(cm)
        self.assertEqual(v[1, 0], 0.0)     # true=0(ignore) 列清零
        self.assertEqual(v[0, 19], 3.0)    # pred=0 行保留：true=19 的漏报仍计数
        rec = M.sign_recall_from_cm_stack(v, 19)
        self.assertEqual(rec["gt"], 3)     # 列19之和 = cm[0,19]=3（漏报）
        self.assertEqual(rec["tp"], 0)

    def test_f2_and_global(self):
        cm = np.zeros((20, 20))
        cm[1, 1] = 5
        cm[2, 2] = 3
        cm[3, 2] = 1
        # 类1 IoU=5/5=1；类2 union=pred2(3)+true2(4)-tp(3)=4 -> 3/4；
        # 类3 union=pred3(1)+true3(0)-tp(0)=1 -> 0/1=0。三类均 present。
        self.assertAlmostEqual(float(M.f2_frame(cm)), (1.0 + 0.75 + 0.0)/3)
        self.assertAlmostEqual(M.global_miou(cm), (1.0 + 0.75 + 0.0)/3)

    def test_block_bootstrap_shape(self):
        r = M.block_bootstrap_ci(np.array([0.1, 0.2, -0.1, 0.3]),
                                 np.array(["a", "a", "b", "b"]), n_boot=100, seed=1)
        self.assertEqual(len(r["ci95"]), 2)
        self.assertLessEqual(r["ci95"][0], r["ci95"][1])


class TestVerifier(unittest.TestCase):
    def test_threshold_nesting(self):
        scores = np.linspace(0.1, 0.9, 9)
        px = np.ones(9)
        t_hi = V.threshold_for_recall(scores, px, 0.95)
        t_lo = V.threshold_for_recall(scores, px, 0.2)
        self.assertIsNotNone(t_hi)
        # 更严格召回门槛 => 阈值不更高（保留更多候选）
        self.assertLessEqual(t_hi, t_lo)

    def test_threshold_for_recall_returns_strictest(self):
        # 0.9 只保 1/3 召回；0.5 保 2/3 >= 0.6，故最严格阈值应为 0.5。
        scores = np.array([0.1, 0.5, 0.9])
        px = np.ones(3)
        self.assertAlmostEqual(V.threshold_for_recall(scores, px, 0.6), 0.5)
        self.assertAlmostEqual(V.threshold_for_recall(scores, px, 1.0), 0.1)


class TestRedLine(unittest.TestCase):
    def test_fake_test_path_rejected(self):
        with self.assertRaises(ValueError):
            A.frame_ids("E:/__definitely_not_a_real_root__", "dense_fog", "test")

    def test_split_guard_in_dataset(self):
        import importlib.util
        s2 = os.path.abspath(os.path.join(ROOT, os.pardir, "salsa_v2"))
        p = os.path.join(s2, "data.py")
        spec = importlib.util.spec_from_file_location("_v2b_data_for_guard_test", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with self.assertRaises(ValueError):
            mod.ShapeRangeViewDataset("x", "dense_fog", "test")


if __name__ == "__main__":
    unittest.main(verbosity=2)
