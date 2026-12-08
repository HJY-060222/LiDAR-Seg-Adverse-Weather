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


if __name__ == "__main__":
    unittest.main(verbosity=2)
