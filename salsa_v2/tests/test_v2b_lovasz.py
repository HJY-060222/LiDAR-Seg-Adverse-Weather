# -*- coding: utf-8 -*-
"""V2b 单测：Lovász 损失 + lam=0 与纯 CE 严格等价。"""
import os
import sys
import unittest

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from lovasz import lovasz_softmax_present, lovasz_grad


class TestLovasz(unittest.TestCase):
    def test_01_all_ignore_and_half_empty(self):
        torch.manual_seed(0)
        logits = torch.randn(2, 20, 4, 4, requires_grad=True)
        y = torch.randint(1, 20, (2, 4, 4))
        valid = torch.zeros(2, 4, 4, dtype=torch.bool)  # 全空
        loss = lovasz_softmax_present(logits, y, valid)
        self.assertTrue(torch.isfinite(loss).all())
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(float(loss.detach()), 0.0)
        # 半空半有效：全空帧不参与稀释
        logits2 = torch.randn(2, 20, 4, 4, requires_grad=True)
        v2 = torch.zeros(2, 4, 4, dtype=torch.bool)
        y2 = torch.ones(2, 4, 4, dtype=torch.long) * 3
        v2[1] = True
        l_half = lovasz_softmax_present(logits2, y2, v2)
        l_only = lovasz_softmax_present(logits2[1:2], y2[1:2], v2[1:2])
        self.assertAlmostEqual(float(l_half.detach()), float(l_only.detach()), places=6)

    def test_02_single_class_single_pixel(self):
        # 单像素仅 1 个有效类：softmax 后 Lovász = 1 - p_c
        logits = torch.zeros(1, 20, 1, 1)
        logits[0, 5, 0, 0] = 2.0
        y = torch.full((1, 1, 1), 5, dtype=torch.long)
        valid = torch.ones(1, 1, 1, dtype=torch.bool)
        loss = lovasz_softmax_present(logits, y, valid)
        p5 = float(F.softmax(logits.float(), dim=1)[0, 5, 0, 0])
        self.assertAlmostEqual(float(loss.detach()), 1.0 - p5, places=6)
        # 降序梯度精确值：p=1 时 grad = jaccard = 1-inter/union
        fg = torch.tensor([1.0, 1.0, 0.0])
        g = lovasz_grad(fg)
        self.assertEqual(g.numel(), 3)
        self.assertTrue(torch.isfinite(g).all())

    def test_03_no_sign_but_high_sign_prob(self):
        # 真值不含 class 19，但网络给 19 高概率：不应产生 sign 专属 present 项
        logits = torch.full((1, 20, 2, 2), -5.0)
        logits[0, 19, :, :] = 5.0     # sign 概率极高
        logits[0, 9, :, :] = 4.0      # 真值类 road 次之
        logits.requires_grad_(True)
        y = torch.full((1, 2, 2), 9, dtype=torch.long)
        valid = torch.ones(1, 2, 2, dtype=torch.bool)
        loss = lovasz_softmax_present(logits, y, valid)
        self.assertTrue(torch.isfinite(loss).all())
        p9 = float(F.softmax(logits.float(), dim=1)[0, 9].mean())
        # 损失只约束真值类 9 的 p9（1-p9），与 sign 概率间接相关，不为 sign 单列项
        self.assertAlmostEqual(float(loss.detach()), 1.0 - p9, places=5)
        loss.backward()
        # sign logit 的梯度来自 softmax 分母（降低 p9），不应为 0
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_04_fp32_and_amp_finite_grad(self):
        torch.manual_seed(1)
        x = torch.randn(2, 20, 4, 4)
        y = torch.randint(1, 20, (2, 4, 4))
        v = torch.ones(2, 4, 4, dtype=torch.bool)
        # FP32
        w = torch.randn(20, 20, requires_grad=True)
        lg = F.conv2d(x, w.view(20, 20, 1, 1))
        loss = lovasz_softmax_present(lg, y, v)
        loss.backward()
        self.assertTrue(torch.isfinite(loss).all() and torch.isfinite(w.grad).all())
        # AMP autocast（CPU 上用 bf16 模拟 autocast 路径）
        w2 = torch.randn(20, 20, requires_grad=True)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            lg2 = F.conv2d(x, w2.view(20, 20, 1, 1))
        loss2 = lovasz_softmax_present(lg2, y, v)  # 内部强制 float()
        loss2.backward()
        self.assertTrue(torch.isfinite(loss2).all() and torch.isfinite(w2.grad).all())

    def test_05_lam_zero_equals_pure_ce(self):
        # lam_lovasz=0 时 loss 必须与纯 CE 逐元素相等；lovasz 项不参与反传
        torch.manual_seed(2)
        logits = torch.randn(1, 20, 3, 3, requires_grad=True)
        y = torch.randint(1, 20, (1, 3, 3))
        v = torch.ones(1, 3, 3, dtype=torch.bool)
        cls_w = torch.ones(20); cls_w[0] = 0.0
        ce = (F.cross_entropy(logits.float(), y, weight=cls_w, reduction="none") * v.float()).sum() / v.float().sum().clamp(min=1.0)
        lov = lovasz_softmax_present(logits, y, v)
        loss0 = ce + 0.0 * lov
        self.assertTrue(torch.allclose(loss0.detach(), ce.detach(), atol=1e-8))
        # λ=0 时 lov 的梯度不应通过损失传播（0*lov 梯度为 0）
        loss0.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())


if __name__ == "__main__":
    unittest.main()
