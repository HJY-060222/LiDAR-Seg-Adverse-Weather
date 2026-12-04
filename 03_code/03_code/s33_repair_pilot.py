# -*- coding: utf-8 -*-
"""阶段二先导补救（2026-12-03 23:20 审计后专用）。

背景：用户 23:01 启动的 `s33 --pilot` 用的是修复前代码，其中 C3「回波掩码」
通道恒为1（假阴性 bug）。但 C0/C0-log/C2/C4/C5 不受影响（它们不用该通道），
且它们的训练是在 23:01 载入的旧代码里跑的——训练损失/指标口径与修复后完全一致
（修复只改了 C3 的通道定义、analyze 的伪CI判据、allow_test，均不碰 C0/C0-log/C2/C4/C5
的前向/损失/指标），所以这些配置的结果可信、不必重跑。

本脚本做两件事：
  1. 用修复后的代码只补跑 C3（覆盖旧的无效 C3 结果）
  2. 重新生成 geometry_pilot_summary.csv —— 单种子阶段只按效应量筛选，
     不输出伪 CI（旧进程 analyze 写的伪 CI 汇总会被覆盖）

用法（等旧进程跑完后执行）：
  python s33_repair_pilot.py
"""
import os, sys, json, csv, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s33_geometry_stage as G

def main():
    print("=== 阶段二先导补救 ===")
    print("1) 用修复后代码补跑 C3（局部回波密度通道，seed42）")
    best = G.train_one("C3", 42)
    print(f"   C3 补跑完成 best_val={best:.4f}")
    print("2) 用修复后口径重做汇总（单种子只按效应量，不做伪CI）")
    G.analyze([42])
    print("\n完成。C0/C0-log/C2/C4/C5 保留原训练结果（不受bug影响）。")
    print("下一步：确认先导效应量候选后，跑 python s33_geometry_stage.py --confirm-seed 123")

if __name__ == "__main__":
    main()
