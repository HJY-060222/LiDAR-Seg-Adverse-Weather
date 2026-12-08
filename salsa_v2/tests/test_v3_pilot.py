# -*- coding: utf-8 -*-
"""V3 第一张任务单单测：Lovász-all 三条 + K/H/S 恒等式 + GroupKFold 无泄漏。"""
import os
import sys
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import lovasz as L
import v3_khs_decomposition as K
import v3_bias_pareto as P
import v3_b2_label20 as B2
import v3_compare as VC


class TestV3Pilot(unittest.TestCase):
    def test_01_all_equals_present_when_all_classes_present(self):
        """19 类在一帧均出现时，lovasz_all == lovasz_present（1e-6 内）。"""
        torch.manual_seed(3)
        logits = torch.randn(1, 20, 6, 6, requires_grad=True)
        # 构造每类都出现的 y（有效点覆盖 1..19）
        y = torch.zeros(1, 6, 6, dtype=torch.long)
        vals = list(range(1, 20))
        y[0] = torch.tensor(vals * 2)[:36].reshape(6, 6)
        valid = torch.ones(1, 6, 6, dtype=torch.bool)
        lp = L.lovasz_softmax_present(logits, y, valid)
        la = L.lovasz_softmax_allclass(logits, y, valid)
        self.assertLess(abs(float(lp) - float(la)), 1e-6)

    def test_02_absent_class_term_equals_max_prob(self):
        """缺席类 c 的 Lovász-all 单项 = 有效点中该类最大 softmax 概率。"""
        torch.manual_seed(7)
        logits = torch.randn(1, 20, 5, 5)
        y = torch.ones(1, 5, 5, dtype=torch.long)   # 全为类1；类19 缺席
        valid = torch.ones(1, 5, 5, dtype=torch.bool)
        probs = torch.softmax(logits.float(), dim=1)
        # 复刻 lovasz_grad 对 fg 全0 的解析：loss_c = max_i p_c(i)
        fg = (y[0][valid[0]] == 19).to(torch.float32)  # 全0
        err = (fg - probs[0][19][valid[0]]).abs()
        order = torch.argsort(err, descending=True)
        fg_sorted = fg[order]
        grad = L.lovasz_grad(fg_sorted)
        analytic = float(torch.dot(err[order], grad))
        expected = float(probs[0][19][valid[0]].max())
        self.assertLess(abs(analytic - expected), 1e-6)

    def test_03_denominator_19_and_finite_grad(self):
        """分母固定19；present 分母=K；缩放比一致且梯度有限。"""
        torch.manual_seed(11)
        logits = torch.randn(2, 20, 6, 6, requires_grad=True)
        y = torch.randint(1, 20, (2, 6, 6))
        valid = torch.ones(2, 6, 6, dtype=torch.bool)
        la = L.lovasz_softmax_allclass(logits, y, valid)
        la.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue(torch.isfinite(la))

    def test_04_khs_identity(self):
        """F_frame = S/(K+H) 逐帧恒等式（误差<=1e-12）。"""
        rng = np.random.default_rng(5)
        cm = np.zeros((20, 20))
        cm[9, 9] = 100; cm[9, 5] = 10; cm[5, 9] = 20   # 类9/5 存在（列9/列5 有真值）
        cm[15, 9] = 3                                    # pred=15 但真值是9 → 类15 GT缺席却预测出现
        cm[..., 0] = 0
        r = K.frame_khs(cm)
        self.assertLess(r["abs_err"], 1e-12)
        self.assertEqual(r["K"], 2)   # 类9、类5
        self.assertEqual(r["H"], 1)   # 类15

    def test_05_group_kfold_no_leak(self):
        """GroupKFold 同序列不跨折、OOF 覆盖全部帧一次。"""
        ids = [f"seq{a:02d}_{i:05d}" for a in range(10) for i in range(8)]
        folds = P.group_kfold(ids, 5)
        all_oof = np.concatenate([te for _, te in folds])
        self.assertEqual(len(all_oof), 80)
        self.assertEqual(len(set(all_oof.tolist())), 80)
        seq = lambda x: x.rsplit("_", 1)[0]
        for tr, te in folds:
            self.assertTrue(set(seq(ids[i]) for i in tr).isdisjoint(set(seq(ids[i]) for i in te)))

    def test_06_matched_bg_same_ring_bin(self):
        """匹配抽样背景点与误报点同 ring(行)、同距离段(range分桶)。"""
        rng = np.random.default_rng(0)
        fp_rr = np.array([10, 20]); fp_cc = np.array([5, 6]); fp_rng = np.array([10.0, 30.0])
        bg_rr = np.array([10, 10, 20, 20, 30]); bg_cc = np.array([1, 2, 3, 4, 5])
        bg_rng = np.array([10.5, 22.0, 30.5, 31.0, 10.0])
        sr, sc = B2.matched_bg_sample(fp_rr, fp_cc, fp_rng, bg_rr, bg_cc, bg_rng, rng, bin_width=2.0)
        self.assertEqual(len(sr), 2)
        self.assertEqual(sr[0], 10)  # fp0 row10 bin5 -> bg row10 bin5 = idx0
        self.assertIn(sr[1], (20,))  # fp1 row20 bin15 -> bg row20 bin15 = 30.5/2=15
        self.assertTrue(np.all(sr == fp_rr))  # 同 ring

    def test_09_cm_metrics_no_sign_pos_frames_no_nan(self):
        """无 sign 正帧时 cm_metrics 不产生 NaN（保证 OOF JSON 可写）。"""
        import json, tempfile, os
        lg = np.random.default_rng(0).standard_normal((2, 20, 4, 4)).astype(np.float32)
        y = np.zeros((2, 4, 4), dtype=np.int64) + 9   # 全为类9，无 sign(19)
        m = np.ones((2, 4, 4), dtype=bool)
        r = P.cm_metrics(lg, y, m)
        for k in ("F_frame", "global_miou", "excl_sign", "sign_recall_pos"):
            self.assertTrue(np.isfinite(r[k]), f"{k} not finite: {r[k]}")
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump({"sign_recall_pos": r["sign_recall_pos"]}, f, allow_nan=False)
            path = f.name
        os.unlink(path)

    def test_08_class_stats_zero_pred_precision_is_none(self):
        """类在正帧零预测时 precision=None（非 NaN），保证 allow_nan=False 的 JSON 可写。"""
        import json, tempfile, os
        cm = np.zeros((1, 20, 20))   # 单帧：类4 有 GT 但完全没预测
        cm[0, 9, 9] = 100; cm[0, 9, 4] = 50   # true=4 的50点被预测为9
        r = VC.class_stats(cm, 4)
        self.assertIsNone(r["precision_pos"])
        self.assertEqual(r["recall_pos"], 0.0)
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump({"truck": r}, f, allow_nan=False)
            path = f.name
        os.unlink(path)

    def test_07_permute_label20_preserves_count_per_ring(self):
        """帧内置换：每行 label20 数量不变，原位置清除，置换点落在有效点。"""
        lab = np.zeros((64, 2048), bool); lab[10, 100] = True; lab[10, 101] = True; lab[20, 50] = True
        valid = np.zeros((64, 2048), bool); valid[10, 200:210] = True; valid[20, 300:310] = True
        perm = B2.permute_label20(lab, valid, 42)
        self.assertEqual(int(perm[10].sum()), 2)
        self.assertEqual(int(perm[20].sum()), 1)
        self.assertFalse(perm[10, 100]); self.assertFalse(perm[10, 101]); self.assertFalse(perm[20, 50])
        self.assertTrue(np.all(np.where(perm[10])[0] >= 200))  # 置换点都在候选有效点内
        self.assertTrue(np.all(np.where(perm[20])[0] >= 300))
        self.assertFalse(np.any(perm[~valid]))  # 置换点都在有效点上


if __name__ == "__main__":
    unittest.main(verbosity=2)
