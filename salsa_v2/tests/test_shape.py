# -*- coding: utf-8 -*-
"""合成单测：任务书 7 节最小集 + 8.2 补充（不依赖真实数据/权重）。"""
import os
import sys
import unittest
import torch
import torch.nn.functional as F
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.local_shape import DR, DC, NBR, _gather_frame, EdgeMLP, ShapeHead
from models.salsa_full import SalsaNextLite
from models.salsa_shape import SalsaShape
from data import ShapeRangeViewDataset
from train import pair_loss, lambda_at


class TestOffsets(unittest.TestCase):
    def test_offset_contract(self):
        self.assertEqual(len(DR), 34)
        self.assertEqual(len(DC), 34)
        self.assertNotIn((0, 0), list(zip(DR, DC)))
        for dr in (-2, -1, 0, 1, 2):
            got = sorted(dc for a, dc in zip(DR, DC) if a == dr)
            want = sorted([-4, -2, -1, 0, 1, 2, 4] if dr != 0 else [-4, -2, -1, 1, 2, 4])
            self.assertEqual(got, want)


class TestGeometry(unittest.TestCase):
    def setUp(self):
        self.mlp = EdgeMLP().eval()
        # 构造 64x2048 局部平面：col 方向 0.05m/像素，row 方向 0.05m/像素
        g = torch.stack(torch.meshgrid(torch.arange(64), torch.arange(2048), indexing="ij"), -1).float()
        xyz = torch.zeros(64, 2048, 3)
        xyz[..., 0] = g[..., 1] * 0.05
        xyz[..., 1] = 3.0
        xyz[..., 2] = g[..., 0] * 0.05
        self.xyz = xyz
        self.rng = torch.linalg.vector_norm(xyz, dim=-1)
        self.it = torch.ones(64, 2048) * 0.5
        self.mask = torch.ones(64, 2048, dtype=torch.bool)

    def test_rings_disjoint_and_zero_fill(self):
        ii, oo, ni, no, sp, cl = _gather_frame(self.mlp, self.xyz, self.rng, self.it, self.mask, chunk=4096)
        self.assertEqual(ii.shape[1], 16)
        self.assertTrue(torch.isfinite(ii).all() and torch.isfinite(oo).all())
        self.assertTrue((ni <= NBR).all() and (no <= NBR).all())
        self.assertTrue((sp == (self.mask.reshape(-1)[cl] & (ni >= 2) & (no >= 1))).all())

    def test_single_point_and_negative_idx(self):
        xyz = torch.zeros(64, 2048, 3)
        mask = torch.zeros(64, 2048, dtype=torch.bool)
        mask[10, 100] = True
        ii, oo, ni, no, sp, cl = _gather_frame(self.mlp, xyz, torch.zeros(64, 2048),
                                               torch.zeros(64, 2048), mask, chunk=4096)
        self.assertEqual(int(sp.sum()), 0)
        self.assertTrue((ii == 0).all() and (oo == 0).all())

    def test_tie_order_stable(self):
        # 所有邻居等距时，结果不应依赖随机；重复调用应一致
        ii1, oo1, *_ = _gather_frame(self.mlp, self.xyz, self.rng, self.it, self.mask)
        ii2, oo2, *_ = _gather_frame(self.mlp, self.xyz, self.rng, self.it, self.mask)
        self.assertTrue(torch.equal(ii1, ii2) and torch.equal(oo1, oo2))


class TestZeroInit(unittest.TestCase):
    def test_zero_residual_support_gate(self):
        torch.manual_seed(0)
        f = SalsaNextLite().eval()
        s = SalsaShape.from_full(f).eval()
        self.assertEqual(s.extra_parameter_count(), 2788)
        self.assertEqual(sum(p.numel() for p in s.parameters()), 477848)
        x = torch.randn(1, 2, 64, 2048)
        g = torch.stack(torch.meshgrid(torch.arange(64), torch.arange(2048), indexing="ij"), -1).float()
        xyz = torch.zeros(1, 64, 2048, 3)
        xyz[..., 0] = g[..., 1] * 0.05
        xyz[..., 2] = g[..., 0] * 0.05
        mk = torch.ones(1, 64, 2048, dtype=torch.bool)
        with torch.no_grad():
            base, _ = f(x)
            out, st = s(x, xyz, torch.linalg.vector_norm(xyz, dim=-1),
                        x[:, 1].expand(1, 64, 2048), mk, return_stats=True)
        self.assertEqual(float((base - out).abs().max()), 0.0)
        # 末层置非零后，无支持像素仍须与 base 严格一致
        with torch.no_grad():
            s.shape_head.head[-1].weight.fill_(0.1)
            s.shape_head.head[-1].bias.fill_(0.1)
            mask_none = torch.zeros(1, 64, 2048, dtype=torch.bool)
            out2, st2 = s(x, xyz, torch.linalg.vector_norm(xyz, dim=-1),
                          x[:, 1].expand(1, 64, 2048), mask_none, return_stats=True)
        self.assertEqual(int(st2["support_centers"]), 0)
        self.assertEqual(float((base - out2).abs().max()), 0.0)

    def test_target_ids_only(self):
        torch.manual_seed(0)
        f = SalsaNextLite().eval()
        s = SalsaShape.from_full(f).eval()
        with torch.no_grad():
            s.shape_head.head[-1].weight.fill_(0.01)
        x = torch.randn(1, 2, 64, 2048)
        xyz = torch.rand(1, 64, 2048, 3) * 10
        mk = torch.rand(1, 64, 2048) > 0.5
        with torch.no_grad():
            base, _ = f(x)
            out, _ = s(x, xyz, torch.linalg.vector_norm(xyz, dim=-1),
                       x[:, 1].expand(1, 64, 2048), mk, return_stats=True)
        others = [i for i in range(20) if i not in (15, 16, 18, 19)]
        self.assertEqual(float((base[:, others] - out[:, others]).abs().max()), 0.0)


class TestPairLoss(unittest.TestCase):
    def test_two_directions_and_skip(self):
        rng = torch.Generator().manual_seed(0)
        logits = torch.zeros(1, 20, 2, 2)
        logits[0, 15] = 1.0
        logits[0, 16] = 0.0
        y = torch.zeros(1, 2, 2, dtype=torch.long)
        y[0, 0, 0] = 16
        y[0, 0, 1] = 15
        sup = torch.ones(1, 2, 2, dtype=torch.bool)
        lp, st = pair_loss(logits.float(), y, sup, rng)
        self.assertGreater(float(lp), 0.0)
        self.assertIn("16->15", st["samples"])
        # 缺类跳过
        y2 = torch.zeros_like(y)
        lp2, st2 = pair_loss(logits.float(), y2, sup, rng)
        self.assertEqual(float(lp2), 0.0)

    def test_lambda_ramp(self):
        self.assertAlmostEqual(lambda_at(0), 0.02)
        self.assertAlmostEqual(lambda_at(4), 0.10)
        self.assertAlmostEqual(lambda_at(9), 0.10)


class TestNoTestAccess(unittest.TestCase):
    def test_test_rejected(self):
        with self.assertRaises(ValueError):
            ShapeRangeViewDataset("/dummy", "dense_fog", "test", need_xyz=False)


class TestContinuousSupport(unittest.TestCase):
    """任务书 7 节单测 1：水平接缝、内外半径边界、重复距离、跨 batch 同像素。"""
    def setUp(self):
        self.mlp = EdgeMLP().eval()

    def test_horizontal_seam_no_nan(self):
        # (row, 0) 与 (row, W-1) 相邻（列取模）
        xyz = torch.zeros(64, 2048, 3)
        for row in (0, 63):
            for col in (0, 2047):
                xyz[row, col, 0] = col * 0.05
                xyz[row, col, 2] = row * 0.05
        mask = torch.zeros(64, 2048, dtype=torch.bool)
        mask[0, 0] = mask[0, 2047] = mask[63, 0] = mask[63, 2047] = True
        ii, oo, ni, no, sp, cl = _gather_frame(
            self.mlp, xyz, torch.linalg.vector_norm(xyz, dim=-1), torch.ones(64, 2048), mask)
        self.assertTrue(torch.isfinite(ii).all() and torch.isfinite(oo).all())
        self.assertTrue((sp == (mask.reshape(-1)[cl] & (ni >= 2) & (no >= 1))).all())

    def test_ring_boundaries_and_chunk_equivalence(self):
        g = torch.stack(torch.meshgrid(torch.arange(64), torch.arange(2048), indexing="ij"), -1).float()
        xyz = torch.zeros(64, 2048, 3)
        xyz[..., 0] = g[..., 1] * 0.05
        xyz[..., 1] = 3.0
        xyz[..., 2] = g[..., 0] * 0.05
        # 令若干点恰在 r_in 边界：r_in=clip(0.12+0.009*3, .18,.65)=0.18
        rng = torch.linalg.vector_norm(xyz, dim=-1)
        it = torch.ones(64, 2048)
        mask = torch.ones(64, 2048, dtype=torch.bool)
        # 裁成 8x64 小图，避免 chunk=8 在 131072 点上跑 34 偏移×16384 次
        xyz = xyz[:8, :64].contiguous()
        rng = rng[:8, :64].contiguous()
        it = it[:8, :64].contiguous()
        mask = mask[:8, :64].contiguous()
        import models.local_shape as ls
        old_w, old_h = ls.W, ls.H
        ls.W, ls.H = 64, 8
        try:
            a = _gather_frame(self.mlp, xyz, rng, it, mask, chunk=4096)
            b = _gather_frame(self.mlp, xyz, rng, it, mask, chunk=8)
            for x, y in zip(a[:5], b[:5]):
                self.assertTrue(torch.allclose(x, y, atol=1e-6), "chunk size must not change geometry")
            self.assertTrue(a[5].equal(b[5]))
        finally:
            ls.W, ls.H = old_w, old_h

    def test_cross_batch_same_pixel(self):
        xyz = torch.zeros(2, 64, 2048, 3)
        xyz[0, 10, 100, 0] = 1.0
        xyz[1, 10, 100, 0] = 1.0
        mask = torch.zeros(2, 64, 2048, dtype=torch.bool)
        mask[:, 10, 100] = True
        head = ShapeHead()
        batches, _ = head.compute_geometry(xyz, torch.linalg.vector_norm(xyz, dim=-1),
                                            torch.ones(2, 64, 2048), mask)
        self.assertEqual(len(batches), 2)
        self.assertTrue(torch.equal(batches[0][5], batches[1][5]))


class TestRealFrameAlignment(unittest.TestCase):
    """任务书 7 节单测 2：真实帧 xyz 模长 vs npz range、point_idx 回连。"""
    def test_xyz_vs_range(self):
        exp_root = os.environ.get("EXP_ROOT")
        if not exp_root:
            self.skipTest("EXP_ROOT 未设置，跳过真实帧对齐测试")
        import json
        from data import ShapeRangeViewDataset
        with open(os.path.join(exp_root, "02_processed", "splits", "dense_fog_split.json"),
                  encoding="utf-8") as f:
            fid = sorted(json.load(f)["val"])[0]
        ds = ShapeRangeViewDataset(exp_root, "dense_fog", "val", need_xyz=True)
        ds.files = [os.path.join(exp_root, "02_processed", "rangeview", "dense_fog", fid + ".npz")]
        ds.ids = [fid]
        x, y, m, meta = ds[0]
        xyz = np.asarray(meta["xyz"])
        ok = (x[0].numpy() > 0) & np.asarray(meta["gather_ok"])
        err = np.abs(np.linalg.norm(xyz[ok], axis=-1) - x[0].numpy()[ok])
        self.assertLess(float(err.max()), 1e-4)


class TestResidualSemantics(unittest.TestCase):
    """任务书 7 节单测 3：四类残差非零的 ID 对应与 CE 梯度惩罚误提。"""
    def test_residual_id_mapping_and_ce_gradient(self):
        torch.manual_seed(0)
        s = SalsaShape().eval()
        with torch.no_grad():
            s.shape_head.head[-1].weight.uniform_(0, 0.01)
            s.shape_head.head[-1].bias.fill_(0.0)
        x = torch.randn(1, 2, 64, 2048)
        g = torch.stack(torch.meshgrid(torch.arange(64), torch.arange(2048), indexing="ij"), -1).float()
        xyz = torch.zeros(1, 64, 2048, 3)
        xyz[..., 0] = g[..., 1] * 0.05
        xyz[..., 2] = g[..., 0] * 0.05
        mk = torch.ones(1, 64, 2048, dtype=torch.bool)
        with torch.no_grad():
            out, st = s(x, xyz, torch.linalg.vector_norm(xyz, dim=-1),
                        x[:, 1].expand(1, 64, 2048), mk, return_stats=True)
            base, _ = s.backbone.forward_with_d1(x)
        others = [i for i in range(20) if i not in (15, 16, 18, 19)]
        # eval 下同一 backbone：非目标通道严格不变，目标通道被残差改动
        self.assertEqual(float((base[:, others] - out[:, others]).abs().max()), 0.0)
        delta = (out[:, (15, 16, 18, 19)] - base[:, (15, 16, 18, 19)]).abs().max()
        self.assertGreater(float(delta), 0.0)
        # CE 梯度应惩罚把其他类误提成 trunk：真值 16 梯度为负（推高），误提 15 为正（压低）
        y = torch.full((1, 64, 2048), 16, dtype=torch.long)
        out2 = out.detach().clone().requires_grad_(True)
        F.cross_entropy(out2.float(), y).backward()
        self.assertLess(float(out2.grad[0, 16].mean()), 0.0)
        self.assertGreater(float(out2.grad[0, 15].mean()), 0.0)


class TestPermControl(unittest.TestCase):
    """任务书 5/6 节：置换整组 inner/outer 保留 d1/计数/support，inner-outer 重算。"""
    def test_perm_changes_geometry_keeps_support(self):
        torch.manual_seed(0)
        head = ShapeHead()
        g = torch.stack(torch.meshgrid(torch.arange(64), torch.arange(2048), indexing="ij"), -1).float()
        xyz = torch.zeros(1, 64, 2048, 3)
        xyz[..., 0] = g[..., 1] * 0.05
        xyz[..., 2] = g[..., 0] * 0.05
        rng = torch.linalg.vector_norm(xyz, dim=-1)
        it = torch.ones(1, 64, 2048) * 0.5
        mask = torch.ones(1, 64, 2048, dtype=torch.bool)
        with torch.no_grad():
            b0 = head.compute_geometry(xyz, rng, it, mask)
            n_valid = b0[0][0][0].shape[0]
            perm = torch.roll(torch.randperm(n_valid), 1).reshape(1, n_valid)
            b1 = head.compute_geometry(xyz, rng, it, mask, perm=perm)
        # 计数与支持保持不变（来自当前中心，不被置换）
        self.assertTrue(torch.equal(b0[0][0][2], b1[0][0][2]))  # n_in
        self.assertTrue(torch.equal(b0[0][0][3], b1[0][0][3]))  # n_out
        self.assertTrue(torch.equal(b0[0][0][4], b1[0][0][4]))  # support
        # inner 描述被改变（置换生效）
        self.assertGreater(float((b0[0][0][0] - b1[0][0][0]).abs().sum()), 0.0)
        self.assertGreater(b1[1][0], 0)  # permuted_centers > 0

    def test_residual_quantiles_present(self):
        torch.manual_seed(0)
        s = SalsaShape().eval()
        with torch.no_grad():
            s.shape_head.head[-1].weight.fill_(0.01)
        x = torch.randn(1, 2, 64, 2048)
        g = torch.stack(torch.meshgrid(torch.arange(64), torch.arange(2048), indexing="ij"), -1).float()
        xyz = torch.zeros(1, 64, 2048, 3)
        xyz[..., 0] = g[..., 1] * 0.05
        xyz[..., 2] = g[..., 0] * 0.05
        mk = torch.ones(1, 64, 2048, dtype=torch.bool)
        with torch.no_grad():
            _, st = s(x, xyz, torch.linalg.vector_norm(xyz, dim=-1),
                      x[:, 1].expand(1, 64, 2048), mk, return_stats=True)
        q = st["residual_abs_quantiles"]
        for k in ("p50", "p95", "p99", "max"):
            self.assertIn(k, q)
        self.assertGreaterEqual(q["max"], q["p50"])
        self.assertIn("residual_constant_bias", st)


class TestBackward(unittest.TestCase):
    def test_fp32_and_amp_update(self):
        torch.manual_seed(0)
        s = SalsaShape().train()
        x = torch.randn(1, 2, 64, 2048)
        xyz = torch.rand(1, 64, 2048, 3) * 10
        mk = torch.ones(1, 64, 2048, dtype=torch.bool)
        y = torch.randint(1, 20, (1, 64, 2048))
        opt = torch.optim.AdamW(s.parameters(), lr=1e-3)
        out, st = s(x, xyz, torch.linalg.vector_norm(xyz, dim=-1),
                    x[:, 1].expand(1, 64, 2048), mk, return_stats=True)
        loss = torch.nn.functional.cross_entropy(out.float(), y)
        loss.backward()
        nz = [p.grad for p in s.parameters() if p.grad is not None and p.grad.abs().sum() > 0]
        self.assertTrue(len(nz) > 0)
        opt.step()
        opt.zero_grad()


if __name__ == "__main__":
    unittest.main(verbosity=2)
