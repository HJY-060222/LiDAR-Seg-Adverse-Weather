# -*- coding: utf-8 -*-
"""阶段二 seed123 补救（2026-12-04）。

问题：--confirm-seed 123 只补了候选 C2/C4，没补基线 C0-log 的 seed123，
导致 analyze([42,123]) 配对时缺基线、Δ/CI 空、判定"未跑"。
本脚本只补跑 C0-log_s123（约10分钟），然后重做双种子汇总；不重跑 C2/C4。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s33_geometry_stage as G

def main():
    print("补跑基线 C0-log 的 seed123（C2/C4 的 seed123 已完成，不重跑）")
    best = G.train_one("C0-log", 123)
    print(f"C0-log_s123 完成 best_val={best:.4f}")
    print("重做双种子汇总：")
    G.analyze([42, 123])
    print("\n下一步：若 C4 两种子同向且Δ≥0.01、CI下界>0，进种子2024；再走 s28/s34 频域诊断。")

if __name__ == "__main__":
    main()
