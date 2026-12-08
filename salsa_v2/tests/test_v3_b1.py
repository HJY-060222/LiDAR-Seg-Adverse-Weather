# -*- coding: utf-8 -*-
"""V3-B1 第二张任务单单测：损失数学、静态控制、对称分解、Step0 系数、严格判据。"""
import os
import sys
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import v3_b1_loss as BL
import v3_b1_equal_recall as ER
import v3_b1_extras as EX
import v3_b1_summary as SM
import v3_b1_eval as EV
import v3_b1_train as TR


class TestV3B1Loss(unittest.TestCase):
    def test_01_lambda_rule_and_floor(self):
        ld, lv = BL.lambda_from_medians(2.0, 4.0, 8.0)
        self.assertAlmostEqual(ld, 0.05)
        self.assertAlmostEqual(lv, 0.025)
        with self.assertRaises(RuntimeError):
            BL.lambda_from_medians(1.0, 0.0, 1.0)

    def test_02_top2_margin_and_absent_stats(self):
        """缺席类19：点0 m=+1(真误报)，点1 m=-10；其余缺席类压到 -100。"""
        z = torch.full((20, 2), -100.0)
        z[0] = -200.0
        z[3:19] = -150.0
        z[1, 0] = 4.0
        z[1, 1] = 4.0
        z[2, 0] = 1.0
        z[2, 1] = 10.0
        z[19, 0] = 5.0
        z[19, 1] = 0.0
        y = torch.tensor([1, 2], dtype=torch.long)
        valid = torch.ones(2, dtype=torch.bool)
        r = BL.frame_proxy(z, y, valid, t_u=0.25, t_v=0.25, need_diag=True)
        st = r["stats"]
        self.assertEqual(st["K"], 2)
        self.assertAlmostEqual(st["h_tilde"], float(torch.sigmoid(torch.tensor(4.0))), places=5)
        self.assertEqual(st["h_hard"], 1)  # 点0 top1=19，缺席类触发
        # phi(m)=T_v*softplus(m/T_v)，T_v=0.25
        expect_v = (0.25 * float(torch.nn.functional.softplus(torch.tensor(4.0))) +
                    0.25 * float(torch.nn.functional.softplus(torch.tensor(-40.0)))) / 2.0
        self.assertAlmostEqual(st["v_value"], expect_v, places=5)
        self.assertGreater(st["grad_quality"]["fp"][1], 0)

    def test_03_proxy_batch_mean_skips_empty_frame(self):
        logits = torch.full((2, 20, 2, 2), -50.0)
        y = torch.ones((2, 2, 2), dtype=torch.long)
        valid = torch.zeros((2, 2, 2), dtype=torch.bool)
        valid[1] = True
        logits[1, 1] = 2.0
        logits[1, 19, 0, 0] = 6.0
        p = BL.proxy_components(logits, y, valid, t_u=0.25, t_v=0.25)
        r = BL.frame_proxy(logits[1], y[1], valid[1], t_u=0.25, t_v=0.25)
        self.assertEqual(p["stats"]["frames"], 1)
        self.assertAlmostEqual(float(p["D"].detach()), float(r["D"].detach()), places=6)
        self.assertAlmostEqual(float(p["V"].detach()), float(r["V"].detach()), places=6)

    def test_04_logit_grad_norms_finite_and_zero_batch(self):
        z = torch.randn(1, 20, 1, 5, requires_grad=True)
        y = torch.randint(1, 20, (1, 1, 5))
        v = torch.ones(1, 1, 5, dtype=torch.bool)
        w = torch.ones(20); w[0] = 0
        vp = BL.v2b_parts_from_logits(z, y, v, w)
        pp, _ = BL.proxy_parts_from_logits(z, y, v, 0.25, 0.25)
        norms = BL.logit_grad_norms(z, dict(v2b=vp["v2b"], D=pp["D"], V=pp["V"]))
        self.assertTrue(all(np.isfinite(x) for x in norms.values()))
        self.assertGreater(norms["V"], 0.0)


class TestV3B1Controls(unittest.TestCase):
    def test_05_bias_pred_equals_argmax_after_bias(self):
        rng = np.random.default_rng(5)
        lg = rng.normal(size=(20, 6, 6)).astype(np.float32)
        y = np.ones((6, 6), dtype=np.int64)
        m = np.ones((6, 6), dtype=bool)
        pre = ER.precompute_frame(lg, y, m)
        for b in (-1.0, 0.0, 0.7, 2.0):
            lg2 = lg.copy(); lg2[19] += b
            self.assertTrue(np.array_equal(ER.pred_for(pre, "bias", b), lg2.argmax(0)))

    def test_06_gate_and_minpix(self):
        lg = np.full((20, 6, 6), -5.0, dtype=np.float32)
        lg[1] = 1.0
        lg[19, 0:2, 0:2] = 3.0  # 4 像素 sign 块
        y = np.ones((6, 6), dtype=np.int64)
        m = np.ones((6, 6), dtype=bool)
        pre = ER.precompute_frame(lg, y, m)
        g = ER.pred_for(pre, "gate", 0.9)
        self.assertEqual(int((g == 19).sum()), 0)
        m0 = ER.pred_for(pre, "minpix", 0)
        self.assertEqual(int((m0 == 19).sum()), 4)
        m10 = ER.pred_for(pre, "minpix", 10)
        self.assertEqual(int((m10 == 19).sum()), 0)

    def test_07_absent_frame_fp_metric(self):
        lg = np.full((20, 4, 4), -5.0, dtype=np.float32)
        lg[1] = 1.0
        y = np.ones((4, 4), dtype=np.int64)  # 无 sign 正帧
        m = np.ones((4, 4), dtype=bool)
        pre = ER.precompute_frame(lg, y, m)
        # 强制把两块像素判成19以制造 FP
        pred = pre["base"].copy(); pred[0, 0] = 19; pred[3, 3] = 19
        r = ER.metrics_from_pred(pred, pre)
        self.assertEqual(r["sign_fp_px"], 2.0)
        self.assertEqual(r["sign_recall_pos"], 0.0)


class TestV3B1Math(unittest.TestCase):
    def test_08_symmetric_attribution_identity(self):
        rng = np.random.default_rng(8)
        a = rng.integers(0, 20, size=(20, 20)).astype(np.float64)
        b = rng.integers(0, 20, size=(20, 20)).astype(np.float64)
        a[0] = 0; b[0] = 0; a[:, 0] = 0; b[:, 0] = 0
        r = EX.symmetric_attribution(a, b)
        self.assertIsNotNone(r)
        self.assertLess(r["abs_err"], 1e-12)
        self.assertAlmostEqual(r["dS"] + r["dH"], r["dF"], places=12)

    def test_10_npz_state_roundtrip(self):
        import tempfile
        sd = {"w": torch.randn(3, 4), "bn.running_mean": torch.zeros(4)}
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "best_test_s42.npz")
            TR.torch_save_state_npz(sd, p)
            got = EV.load_state_npz(p)
            self.assertEqual(set(got), set(sd))
            for k in sd:
                self.assertTrue(torch.equal(got[k], sd[k]))

    def test_13_recall_support_weighted(self):
        rows = [dict(sign_recall_pos=0.5, sign_tp_pos=1.0, sign_gt_pos=2.0),
                dict(sign_recall_pos=0.9, sign_tp_pos=9.0, sign_gt_pos=10.0)]
        for k in ER.TRACK:
            for r in rows:
                r.setdefault(k, 0.0)
        self.assertAlmostEqual(ER.aggregate_rows(rows)["sign_recall_pos"], 10.0 / 12.0)

    def test_12_recall_uses_valid_supervision_only(self):
        lg = np.full((20, 4, 4), -5.0, dtype=np.float32)
        lg[19] = 2.0
        y = np.full((4, 4), 19, dtype=np.int64)
        m = np.zeros((4, 4), dtype=bool)
        m[0, 0] = True  # 只有一个有效正点
        pre = ER.precompute_frame(lg, y, m)
        r = ER.metrics_from_pred(ER.pred_for(pre, "bias", 0.0), pre)
        self.assertEqual(r["sign_recall_pos"], 1.0)

    def test_11_raw_metrics_from_cm_stack(self):
        import tempfile
        cms = np.zeros((2, 20, 20), dtype=np.float64)
        cms[0, 1, 1] = 10; cms[0, 19, 19] = 3     # 帧0 有 GT19，FP 不计
        cms[1, 1, 1] = 10; cms[1, 19, 1] = 5      # 帧1 无 GT19，FP=5
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "cm.npz")
            np.savez_compressed(p, cm=cms, pred0_valid=np.array(0), valid_total=np.array(25))
            r = ER.raw_metrics_from_cm(p)
        self.assertEqual(r["sign_fp_px"], 5.0)

    def test_09_strict_gate_all_or_nothing(self):
        ref = dict(truck=dict(iou=0.12), sign=dict(iou=0.10, recall_pos=0.20))
        v2b = dict(sign=dict(recall_pos=0.33))
        base = dict(delta_F2=0.031, truck=dict(iou=0.13), sign_fp_px=100,
                    pred0_frac=1e-5, sign=dict(iou=0.11, recall_pos=0.32))
        r = SM.evaluate_strict(base, ref, v2b, dict(pass_simple_control=True))
        self.assertTrue(r["all_pass"])
        bad = dict(base); bad["delta_F2"] = 0.029999
        self.assertFalse(SM.evaluate_strict(bad, ref, v2b, dict(pass_simple_control=True))["all_pass"])
        bad2 = dict(base); bad2["sign"] = dict(iou=0.11, recall_pos=0.313)
        self.assertFalse(SM.evaluate_strict(bad2, ref, v2b, dict(pass_simple_control=True))["all_pass"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
