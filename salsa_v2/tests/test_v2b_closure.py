# -*- coding: utf-8 -*-
"""闭环消融代码单测：目录隔离、变体名、全类/present 损失差异、机制归因对齐守卫。"""
import os
import sys
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import ablation_v2b as ab
import lovasz as L


class TestClosureGuards(unittest.TestCase):
    def test_01_variant_name_stable(self):
        self.assertEqual(ab.variant_name("present", 0.0), "present_l0000")
        self.assertEqual(ab.variant_name("present", 0.25), "present_l0250")
        self.assertEqual(ab.variant_name("present", 0.5), "present_l0500")
        self.assertEqual(ab.variant_name("all", 1.0), "all_l1000")

    def test_02_safe_out_dir_rejects_frozen(self):
        # 正常路径应位于 ablation_v2b 下
        d = ab.safe_out_dir("present_l0250", 42)
        self.assertTrue(d.replace("\\", "/").endswith("ablation_v2b/present_l0250_s42"))
        # 冻结目录名必须被拒绝（防止覆盖 v2b_seed42 等）
        for bad in ("v2b_seed42", "seed42_v2", "v2b_final_test"):
            with self.assertRaises(ValueError):
                ab.safe_out_dir(bad, 42)

    def test_03_all_vs_present_loss_differ(self):
        """全类版会把 absent 类的概率质量计入损失，二者数值必须不同。"""
        torch.manual_seed(0)
        logits = torch.randn(2, 20, 4, 4, requires_grad=True)
        y = torch.randint(0, 20, (2, 4, 4))
        valid = torch.ones(2, 4, 4, dtype=torch.bool)
        lp = L.lovasz_softmax_present(logits, y, valid)
        la = L.lovasz_softmax_allclass(logits, y, valid)
        self.assertTrue(torch.isfinite(lp))
        self.assertTrue(torch.isfinite(la))
        self.assertNotAlmostEqual(float(lp), float(la), places=6)
        # 均可反传
        lp.backward(retain_graph=True)
        la.backward()

    def test_04_allclass_empty_valid_is_zero(self):
        logits = torch.randn(1, 20, 4, 4, requires_grad=True)
        valid = torch.zeros(1, 4, 4, dtype=torch.bool)
        y = torch.zeros(1, 4, 4, dtype=torch.long)
        loss = L.lovasz_softmax_allclass(logits, y, valid)
        self.assertAlmostEqual(float(loss), 0.0, places=12)
        loss.backward()

    def test_05_mechanism_alignment_guard(self):
        import mechanism_v2b as mv
        ids = np.array(["a_0", "a_1"]); seq = np.array(["a", "a"])
        cm = np.zeros((2, 20, 20)); cm[0, 9, 9] = 5; cm[1, 9, 9] = 7
        good = {(a, s): dict(ids=ids.copy(), seq=seq.copy(), cm=cm.copy())
                for a in mv.ARMS for s in mv.SEEDS}
        mv.assert_aligned(good)
        bad = {k: dict(ids=v["ids"].copy(), seq=v["seq"].copy(), cm=v["cm"].copy())
               for k, v in good.items()}
        bad[("full_v2", 123)]["cm"][0, 9, 9] = 99
        with self.assertRaises(ValueError):
            mv.assert_aligned(bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
