# -*- coding: utf-8 -*-
"""V2 修复回归单测：epoch shuffle/drop_last/两臂同序 + CM 行列方向。"""
import os
import sys
import unittest
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from train import epoch_batches
from metrics import tp_fp_fn_from_cm, pair_confusions


class TestEpochShuffle(unittest.TestCase):
    def test_epoch_shuffle_and_drop_last_and_arm_parity(self):
        n, batch, seed = 403, 8, 42
        e0 = epoch_batches(n, batch, seed, 0)
        e1 = epoch_batches(n, batch, seed, 1)
        # ② 每批严格 == batch，且总数 = 403//8 = 50，最后 3 帧被丢弃
        self.assertEqual(len(e0), 50)
        self.assertEqual(len(e1), 50)
        self.assertTrue(all(len(b) == batch for b in e0))
        self.assertTrue(all(len(b) == batch for b in e1))
        used = sorted(i for b in e0 for i in b)
        self.assertEqual(len(used), 400)
        self.assertEqual(len(set(used)), 400)
        self.assertTrue(all(0 <= i < n for i in used))
        # ① ep0 与 ep1 的 batch 序列不同（每轮重洗）
        self.assertNotEqual(e0, e1)
        # ③ 两臂同参 → 逐批逐帧完全一致
        e0_armB = epoch_batches(n, batch, seed, 0)
        self.assertEqual(e0, e0_armB)
        # pair RNG 调用次数不影响帧序：模拟额外消耗 generator
        e0_again = epoch_batches(n, batch, seed, 0)
        self.assertEqual(e0, e0_again)
        # 不同 seed 序列不同
        self.assertNotEqual(e0, epoch_batches(n, batch, seed + 1, 0))


class TestCMOrientation(unittest.TestCase):
    def test_cm_tp_fp_fn_and_pair_confusion_orientation(self):
        # 人工非对称 cm[pred, truth]：行=预测，列=真值
        cm = np.zeros((20, 20), dtype=np.int64)
        cm[19, 19] = 10   # sign TP
        cm[15, 19] = 3    # GT=19 被判成 15 → sign FN=3
        cm[19, 15] = 5    # pred=19 但 GT=15 → sign FP=5
        cm[16, 16] = 7    # trunk TP
        cm[19, 16] = 2    # GT=16 被判成 19 → trunk FN=2；sign FP+2
        cm[16, 19] = 1    # pred=16 但 GT=19 → trunk FP+1；sign FN+1
        t = tp_fp_fn_from_cm(cm)
        # sign(19): TP=10, support(col)=10+3+1=14 → FN=4, pred(row)=10+5+2=17 → FP=7
        self.assertEqual(t[19]["tp"], 10)
        self.assertEqual(t[19]["fn"], 4)
        self.assertEqual(t[19]["fp"], 7)
        self.assertEqual(t[19]["support"], 14)
        self.assertEqual(t[19]["pred_count"], 17)
        # trunk(16): TP=7, support=7+2=9 → FN=2, pred=7+1=8 → FP=1
        self.assertEqual(t[16]["tp"], 7)
        self.assertEqual(t[16]["fn"], 2)
        self.assertEqual(t[16]["fp"], 1)
        # pair_confusions: a_as_b = GT=a 被判成 b = cm[b,a]
        pc = pair_confusions(cm)
        # (19,15): a_as_b = GT19→pred15 = cm[15,19]=3; b_as_a = GT15→pred19 = cm[19,15]=5
        self.assertEqual(pc["19-15"]["a_as_b"], 3)
        self.assertEqual(pc["19-15"]["b_as_a"], 5)
        # (16,15): a_as_b = GT16→pred15 = cm[15,16]=0; b_as_a = GT15→pred16 = cm[16,15]=0
        self.assertEqual(pc["16-15"]["a_as_b"], 0)
        self.assertEqual(pc["16-15"]["b_as_a"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
