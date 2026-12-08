# -*- coding: utf-8 -*-
"""V2b 指令 2.2 aggregate 修复单测：六份 NPZ 对齐校验 + LOSO 先种子内算差再平均。"""
import os
import sys
import json
import shutil
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _make_npz(path, ids, seq, cms, sha):
    np.savez_compressed(path, ids=np.asarray(ids), seq=np.asarray(seq),
                        cm=np.stack(cms).astype(np.int64), weight_sha256=np.asarray(sha))


class TestAggregateFix(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="aggfix_")
        # 78 帧分到恰好 21 个序列：前 18 个序列各 4 帧，后 3 个序列各 2 帧（72+6=78）
        groups = []
        for g in range(21):
            groups += [g] * (4 if g < 18 else 2)
        self.seq = [f"seq_{g:02d}" for g in groups]
        self.ids = [f"{self.seq[i]}_{i:04d}" for i in range(78)]
        assert len(set(self.seq)) == 21 and len(set(self.ids)) == 78
        rng = np.random.default_rng(0)
        self.base = rng.integers(0, 60, size=(78, 20, 20)).astype(np.int64)
        self.base[:, :, 0] = 0
        for c in range(1, 20):
            # 每帧每类都给正 TP，保证 present-only 不空、F2 无 NaN
            self.base[:, c, c] += rng.integers(10, 100, size=78)
        # 为 test_03 预留：sign 列 pred=1 行有足够值可挪到 pred=19
        self.base[:, 1, 19] += 300
        for s in (42, 123, 2024):
            json.dump(dict(
                weights={"full_v2": dict(sha256="sha_f%d" % s),
                         "full_pair_v2": dict(sha256="sha_p%d" % s)},
                models={"full_v2": dict(global_miou=0.30, F2=0.30),
                        "full_pair_v2": dict(global_miou=0.31, F2=0.31)}),
                open(os.path.join(self.tmp, f"val_recheck_s{s}_v2.json"), "w"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write(self, s, perturb=False):
        a = self.base.copy()
        b = (self.base + rng_i(1)).astype(np.int64) if perturb else self.base.copy()
        _make_npz(os.path.join(self.tmp, f"val_cm_full_v2_s{s}.npz"), self.ids, self.seq, a, "sha_f%d" % s)
        _make_npz(os.path.join(self.tmp, f"val_cm_full_pair_v2_s{s}.npz"), self.ids, self.seq, b, "sha_p%d" % s)

    def test_01_hash_mismatch_raises(self):
        for s in (42, 123, 2024):
            self._write(s)
        # 篡改一个 weight_sha256
        _make_npz(os.path.join(self.tmp, "val_cm_full_v2_s42.npz"), self.ids, self.seq,
                  self.base, "WRONG_SHA")
        import eval_v2 as ev
        old = ev.OUT
        ev.OUT = self.tmp
        try:
            with self.assertRaises(ValueError):
                ev.cmd_aggregate(type("A", (), {})())
        finally:
            ev.OUT = old

    def test_02_gt_mismatch_raises(self):
        for s in (42, 123, 2024):
            self._write(s)
        bad = self.base.copy()
        bad[0, 1, 9] += 7  # 改变 seed123 首帧 GT 计数
        _make_npz(os.path.join(self.tmp, "val_cm_full_v2_s123.npz"), self.ids, self.seq, bad, "sha_f123")
        import eval_v2 as ev
        old = ev.OUT
        ev.OUT = self.tmp
        try:
            with self.assertRaises(ValueError):
                ev.cmd_aggregate(type("A", (), {})())
        finally:
            ev.OUT = old

    def test_03_loso_seed_internal_then_average(self):
        """验证 LOSO global：三种子逐项 Δ 不同，delta_global == 三项均值（非先混 CM 算一次）。"""
        import eval_v2 as ev
        old = ev.OUT; old_root = ev.ROOT
        ev.OUT = self.tmp
        split_dir = os.path.join(self.tmp, "02_processed", "splits")
        os.makedirs(split_dir, exist_ok=True)
        json.dump({"train": [f"{self.seq[g]}_x" for g in range(16)]},
                  open(os.path.join(split_dir, "dense_fog_split.json"), "w"))
        ev.ROOT = self.tmp
        try:
            # 每颗种子的 pair：把 sign 列 GT 从 pred=1 行挪到 pred=19 行，挪动量随种子不同。
            # GT 列和(cm.sum(1))不变，diag 变化 → 三颗种子 Δglobal 不同。
            per_seed_delta = {}
            for idx, s in enumerate((42, 123, 2024)):
                a = self.base.copy()
                b = self.base.copy()
                move = (idx + 1) * 50
                for fr in range(78):
                    b[fr, 1, 19] = max(0, b[fr, 1, 19] - move)  # base 该处已预留足够值
                    b[fr, 19, 19] += move
                _make_npz(os.path.join(self.tmp, f"val_cm_full_v2_s{s}.npz"), self.ids, self.seq, a, "sha_f%d" % s)
                _make_npz(os.path.join(self.tmp, f"val_cm_full_pair_v2_s{s}.npz"), self.ids, self.seq, b, "sha_p%d" % s)
            ev.cmd_aggregate(type("A", (), {})())
            rows = json.load(open(os.path.join(self.tmp, "three_seed_val_v2.json"), encoding="utf-8"))
            tbl = rows["loso_table_global"]
            self.assertEqual(len(tbl), 21)
            nonzero = 0
            for r in tbl:
                self.assertIn("per_seed_delta_global", r)
                ds = r["per_seed_delta_global"]
                self.assertEqual(len(ds), 3)
                self.assertAlmostEqual(r["delta_global"], float(np.mean(ds)), places=10)
                if any(abs(float(x)) > 1e-9 for x in ds): nonzero += 1
            self.assertGreater(nonzero, 0, "LOSO Δ 应随种子不同而非全 0，否则无法区分两种顺序")
        finally:
            ev.OUT = old; ev.ROOT = old_root

    def test_04_init_sha_gate(self):
        """三种子双哈希常量必须 64 位且与磁盘实测一致；eval_v2b 常量须与 train_v2b 同源。"""
        import train_v2b as t
        import eval_v2b as ev
        import torch
        self.assertEqual(set(t.SEED_SHA), {42, 123, 2024})
        for s in (42, 123, 2024):
            p = t.init_path_for(s)
            self.assertTrue(os.path.isfile(p), p)
            e = t.SEED_SHA[s]
            self.assertEqual(len(e["file"]), 64); self.assertEqual(len(e["tensor"]), 64)
            self.assertEqual(t.sha256(p), e["file"])
            sd = torch.load(p, map_location="cpu", weights_only=True)
            self.assertEqual(t.tensor_sha(sd), e["tensor"])
            self.assertEqual(ev.SEED_SHA[s], e, "eval_v2b 与 train_v2b 的 SHA 表必须逐字一致")
        # 输出目录必须按种子隔离
        for s in (42, 123, 2024):
            self.assertIn(f"seed{s}", t.out_dir_for(s))


def rng_i(n):
    return np.random.default_rng(n).integers(0, 5, size=(78, 20, 20))


class TestAggregateV2B(unittest.TestCase):
    """直接测 aggregate_v2b.py 本身（上面的 TestAggregateFix 测的是 eval_v2.cmd_aggregate）。"""

    def setUp(self):
        import aggregate_v2b as A
        self.A = A
        self.old = (A.OUT, A.ROOT, A.SUM)
        self.tmp = tempfile.mkdtemp(prefix="aggv2b_")
        A.OUT = self.tmp
        A.ROOT = self.tmp
        A.SUM = os.path.join(self.tmp, "v2b_summary")
        os.makedirs(A.SUM, exist_ok=True)
        groups = []
        for g in range(21):
            groups += [g] * (4 if g < 18 else 2)
        self.seq = np.asarray([f"seq_{g:02d}" for g in groups])
        self.ids = np.asarray([f"{self.seq[i]}_{i:04d}" for i in range(78)])
        assert len(set(self.seq.tolist())) == 21 and len(self.ids) == 78
        rng = np.random.default_rng(0)
        self.base = rng.integers(0, 60, size=(78, 20, 20)).astype(np.int64)
        self.base[:, :, 0] = 0
        for c in range(1, 20):
            self.base[:, c, c] += rng.integers(10, 100, size=78)
        self.base[:, 1, 19] += 300  # 预留给 v2b 行内搬运，保持 GT 列和不变
        sd = os.path.join(self.tmp, "02_processed", "splits")
        os.makedirs(sd, exist_ok=True)
        json.dump({"train": [f"{self.seq[g]}_x" for g in range(16)]},
                  open(os.path.join(sd, "dense_fog_split.json"), "w"))
        self._write_all()

    def tearDown(self):
        self.A.OUT, self.A.ROOT, self.A.SUM = self.old
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_all(self, perturb_gt_seed=None, bad_full_sha_seed=None):
        for s in (42, 123, 2024):
            base = self.base.copy()
            if perturb_gt_seed == s:
                base[0, 1, 9] += 7  # 改变 GT 列支持数
            move = {42: 30, 123: 60, 2024: 90}[s]
            v2b = self.base.copy()
            v2b[:, 1, 1] += move
            v2b[:, 19, 1] -= move  # GT 列 1 不变，diag 提升 → 三种子 Δglobal 不同
            fs = f"sha_f{s}_BAD" if bad_full_sha_seed == s else f"sha_f{s}"
            _make_npz(os.path.join(self.tmp, f"val_cm_full_v2_s{s}.npz"), self.ids, self.seq, base, fs)
            _make_npz(os.path.join(self.tmp, f"val_cm_full_pair_v2_s{s}.npz"), self.ids, self.seq, self.base, f"sha_p{s}")
            json.dump({"weights": {"full_v2": {"sha256": f"sha_f{s}"},
                                   "full_pair_v2": {"sha256": f"sha_p{s}"}}},
                      open(os.path.join(self.tmp, f"val_recheck_s{s}_v2.json"), "w"))
            vd = os.path.join(self.tmp, f"v2b_seed{s}")
            os.makedirs(vd, exist_ok=True)
            _make_npz(os.path.join(vd, f"val_cm_full_lovasz_v2b_s{s}.npz"), self.ids, self.seq, v2b, f"sha_v{s}")
            json.dump({"weight_sha256": f"sha_v{s}"},
                      open(os.path.join(vd, f"v2b_recheck_s{s}.json"), "w"))

    def test_05_nine_npz_gt_mismatch_raises(self):
        self._write_all(perturb_gt_seed=123)
        with self.assertRaises(ValueError):
            self.A.load_nine()

    def test_06_full_v2_sha_mismatch_raises(self):
        """GPT 1.3.1：9 份 NPZ 全部校验 SHA，含此前被跳过的 full_v2。"""
        self._write_all(bad_full_sha_seed=42)
        with self.assertRaises(ValueError):
            self.A.load_nine()

    def test_07_loso_seed_internal_then_average(self):
        self.A.main()
        res = json.load(open(os.path.join(self.A.SUM, "three_seed_val_v2b.json"), encoding="utf-8"))
        tbl = res["loso_table_global"]
        self.assertEqual(len(tbl), 21)
        data, _, seq = self.A.load_nine()
        r = tbl[0]
        keep = seq != r["seq"]
        manual = np.mean([self.A.global_miou(data[s]["full_lovasz_v2b"]["cm"][keep].sum(0)) -
                          self.A.global_miou(data[s]["full_v2"]["cm"][keep].sum(0))
                          for s in (42, 123, 2024)])
        self.assertAlmostEqual(r["delta_global"], float(manual), places=10)
        # 三种子逐项不同，证明不是"先混 CM 后算差"
        vals = []
        for r2 in tbl:
            keep2 = seq != r2["seq"]
            vals.append([self.A.global_miou(data[s]["full_lovasz_v2b"]["cm"][keep2].sum(0)) -
                         self.A.global_miou(data[s]["full_v2"]["cm"][keep2].sum(0))
                         for s in (42, 123, 2024)])
        self.assertGreater(max(abs(np.asarray(vals)[:, 0] - np.asarray(vals)[:, 2]).max(), 0), 1e-9)

    def test_08_global_seq_ci_reuses_f2_draws(self):
        """GPT 1.3.2：Δglobal 序列块 CI 必须与 ΔF2 用同一套抽样索引。"""
        data, _, seq = self.A.load_nine()
        F2 = {s: self.A.f2_frame(data[s]["full_lovasz_v2b"]["cm"]) -
                 self.A.f2_frame(data[s]["full_v2"]["cm"]) for s in (42, 123, 2024)}
        mean_df2 = np.mean([F2[s] for s in (42, 123, 2024)], axis=0)
        _, block_draws = self.A.boot_ci(mean_df2, seq)
        uniq, inv = np.unique(seq, return_inverse=True)
        seq_frames = [np.where(inv == i)[0] for i in range(len(uniq))]
        draws = [np.concatenate([seq_frames[int(i)] for i in d]) for d in block_draws]
        vals = []
        for draw in draws:
            a = np.mean([self.A.global_miou(data[s]["full_v2"]["cm"][draw].sum(0)) for s in (42, 123, 2024)])
            b = np.mean([self.A.global_miou(data[s]["full_lovasz_v2b"]["cm"][draw].sum(0)) for s in (42, 123, 2024)])
            vals.append(b - a)
        expect = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
        self.A.main()
        res = json.load(open(os.path.join(self.A.SUM, "three_seed_val_v2b.json"), encoding="utf-8"))
        self.assertEqual(res["global_pooled_sequence_bootstrap_ci95"], expect)


if __name__ == "__main__":
    unittest.main()
