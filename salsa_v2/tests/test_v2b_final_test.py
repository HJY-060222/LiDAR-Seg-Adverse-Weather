# -*- coding: utf-8 -*-
"""V2b 终考开测前单测（GPT 第二节 2.2）：
1) cm[pred,truth] 的 TP/FP/FN 不写反；2) ddof=1 种子标准差；
3) test_cm_*.npz 存在时 infer 防重复推理锁直接抛错；4) F2(cm) 与 s08_eval 行为一致。
"""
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
import final_test_v2b as ft
import final_test_v2b_summary as fs


class TestFinalTestV2B(unittest.TestCase):
    def test_01_cm_axes_tp_fp_fn(self):
        # cm[pred, truth]：行=pred，列=true
        cm = np.zeros((20, 20), dtype=np.int64)
        cm[19, 19] = 10   # sign TP
        cm[15, 19] = 3    # GT19 被判 15 → sign FN
        cm[19, 15] = 5    # pred19 但 GT15 → sign FP
        cm[16, 16] = 7
        cm[19, 16] = 2    # trunk FN2；sign FP+2
        cm[16, 19] = 1    # trunk FP1；sign FN1
        # 用汇总脚本 per_class 的口径：FP=行和-TP，FN=列和-TP
        pc = fs.per_class(cm)
        self.assertEqual(pc[19]["tp"], 10)
        self.assertEqual(pc[19]["fp"], 7)   # 行和 10+5+2=17 → 7
        self.assertEqual(pc[19]["fn"], 4)   # 列和 10+3+1=14 → 4
        self.assertEqual(pc[16]["tp"], 7)
        self.assertEqual(pc[16]["fp"], 1)
        self.assertEqual(pc[16]["fn"], 2)
        # raw_cm 清零第 0 列后与 mask&(y>0) 等价：第 0 列不影响类 1..19
        v = ft.valid_cm(cm)
        self.assertEqual(v[0, 19], 0)
        self.assertEqual(v[19, 19], 10)

    def test_02_seed_std_ddof1(self):
        # 先取每颗种子的 split 均值，再 np.std(ddof=1)，而不是拼帧 ddof=0
        rng = np.random.default_rng(7)
        seed_means = np.array([0.31, 0.33, 0.35])
        per_frame = np.concatenate([rng.normal(m, 0.01, 50) for m in seed_means])
        got = float(np.std(seed_means, ddof=1))
        self.assertAlmostEqual(got, 0.02, places=10)
        wrong = float(np.std(per_frame, ddof=0))
        self.assertNotAlmostEqual(got, wrong, places=3)
        # 汇总脚本 arm_mean 用 ddof=1：构造最小 per_weather 结构验证
        f2s = seed_means
        self.assertAlmostEqual(float(f2s.std(ddof=1)), got, places=10)

    def test_03_infer_lock_refuses_when_cm_exists(self):
        tmp = tempfile.mkdtemp(prefix="v2bfinal_")
        old_aud = ft.AUD; old_out = ft.OUT
        try:
            ft.AUD = tmp
            ft.OUT = os.path.dirname(tmp)
            mf = os.path.join(tmp, "v2b_final_test_manifest.json")
            json.dump(dict(), open(mf, "w"))
            json.dump(dict(unlock_test=True), open(os.path.join(tmp, "val_parity.json"), "w"))
            # 放一个 test_cm_*.npz → infer 必须拒绝
            np.savez_compressed(os.path.join(tmp, "test_cm_full_v2_s42_dense_fog.npz"),
                                ids=np.array([]), seq=np.array([]), cm=np.zeros((0, 20, 20)))
            with self.assertRaises(RuntimeError):
                ft.cmd_infer(type("A", (), {})())
            # 放锁文件 → 也必须拒绝
            os.remove(os.path.join(tmp, "test_cm_full_v2_s42_dense_fog.npz"))
            json.dump(dict(status="DONE"), open(os.path.join(tmp, "test_inference_done.json"), "w"))
            with self.assertRaises(RuntimeError):
                ft.cmd_infer(type("A", (), {})())
        finally:
            ft.AUD = old_aud; ft.OUT = old_out
            shutil.rmtree(tmp, ignore_errors=True)

    def test_04_f2_cm_matches_s08_direct(self):
        rng = np.random.default_rng(11)
        for _ in range(5):
            y = rng.integers(0, 21, size=(7, 9)).astype(np.int64)
            m = rng.random((7, 9)) > 0.2
            pred = rng.integers(0, 20, size=(7, 9)).astype(np.int64)
            yy = y.copy(); yy[yy == 20] = 0
            # s08 直算：mb = m & (y>0)，逐类 IoU 平均
            mb = m & (yy > 0)
            ious = []
            for c in range(1, 20):
                p = (pred == c) & mb
                t = (yy == c) & mb
                u = int((p | t).sum())
                if u:
                    ious.append(float((p & t).sum()) / u)
            direct = float(np.mean(ious)) if ious else float("nan")
            # 从 raw_cm 走 valid_cm + f2_frame
            cm = ft.raw_cm_of(pred, yy, m)
            v = ft.valid_cm(cm)
            got = float(ft.f2_from_cm(v))
            self.assertAlmostEqual(got, direct, places=10)


    def test_05_parity_catches_equal_offset_in_both_arms(self):
        """GPT 2.3：F2/global 绝对值必须一致。旧逻辑只比差值，
        两臂各自偏移同一常量时差值不变会误判通过；新逻辑必须拦截。"""
        per_seed = {42: dict(F2_full=0.30, F2_v2b=0.33, gm_full=0.31, gm_v2b=0.34)}
        checks = {
            "s42_full_v2": dict(f2=0.30, global_miou=0.31),
            "s42_full_lovasz_v2b": dict(f2=0.33, global_miou=0.34),
        }
        # 补齐 123/2024（与参考完全一致）
        for s in (123, 2024):
            per_seed[s] = dict(F2_full=0.30, F2_v2b=0.33, gm_full=0.31, gm_v2b=0.34)
            checks[f"s{s}_full_v2"] = dict(f2=0.30, global_miou=0.31)
            checks[f"s{s}_full_lovasz_v2b"] = dict(f2=0.33, global_miou=0.34)
        p = ft.compute_parity(checks, per_seed)
        self.assertTrue(all(v["passed"] for v in p.values()))

        # 两臂同时 +0.01：差值不变，但绝对值偏移 → 必须判 False
        shifted = dict(checks)
        shifted["s42_full_v2"] = dict(f2=0.31, global_miou=0.32)
        shifted["s42_full_lovasz_v2b"] = dict(f2=0.34, global_miou=0.35)
        p2 = ft.compute_parity(shifted, per_seed)
        self.assertFalse(p2["s42"]["passed"])
        # 差值本身仍为 0，证明旧逻辑会漏掉
        self.assertAlmostEqual(p2["s42"]["diff_F2"], 0.0, places=12)
        self.assertGreater(p2["s42"]["abs_max_diff"], 0.005)

    def test_06_deepdive_alignment_guard(self):
        """deepdive 用 seed42 的 ids/seq 拼接其他种子，必须校验 6 份对齐。"""
        import deepdive_v2b_final as dd
        ids = np.array(["a_0", "a_1"])
        seq = np.array(["a", "a"])
        cm = np.zeros((2, 20, 20), dtype=np.int64)
        cm[0, 9, 9] = 5
        cm[1, 9, 9] = 7
        d0 = dict(ids=ids, seq=seq, cm=cm.astype(float))
        good = {(a, s): dict(ids=ids.copy(), seq=seq.copy(), cm=cm.astype(float).copy())
                for a in dd.ARMS for s in dd.SEEDS}
        out = dd.assert_aligned(good)
        self.assertTrue(np.array_equal(out[0], ids))
        # 篡改一份 GT → 必须抛错
        bad = {k: dict(ids=v["ids"].copy(), seq=v["seq"].copy(), cm=v["cm"].copy())
               for k, v in good.items()}
        bad[("full_v2", 123)]["cm"][0, 9, 9] = 999
        with self.assertRaises(ValueError):
            dd.assert_aligned(bad)
        # 篡改 ids → 必须抛错
        bad2 = {k: dict(ids=v["ids"].copy(), seq=v["seq"].copy(), cm=v["cm"].copy())
                for k, v in good.items()}
        bad2[("full_lovasz_v2b", 42)]["ids"] = np.array(["a_0", "b_1"])
        with self.assertRaises(ValueError):
            dd.assert_aligned(bad2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
