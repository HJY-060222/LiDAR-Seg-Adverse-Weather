# -*- coding: utf-8 -*-
"""S 级旗舰升级总调度（默认只打印计划，不自动运行任何脚本）。

诚信纪律：S3-1 主协议冻结必须先执行并 push GitHub 带时间戳 commit，
之后才允许运行任何新测试评估；WADS 新 confirmation 只评一次。
因此本调度器默认 --dry-run，仅列出各阶段命令与前置依赖，由人工按顺序逐阶段执行。

用法：
  python run_all.py                 # 打印完整执行计划（不运行）
  python run_all.py --phase S1      # 打印 S1 阶段命令
"""
import os
import argparse
import s26_common as X

PLAN = [
    ("S0", "前置：从回收站还原 Supplementary_Materials.docx 与来源清单；建只读 vA 快照",
     ["# 人工步骤，见方案 Phase S0"]),
    ("S1", "零训练证据包（CPU，当天出结果）", [
        "python s1_1_matched_budget.py",
        "python s1_2_budget_sweep.py --plot",
        "python s1_3_calibration_diag.py",
        "python s1_4_seqsplit_audit.py",
    ]),
    ("S2", "统一内部 CE 协议（GPU 挂机约 1-1.5h）", [
        "python s2_1_amask_ce.py --all",
        "python s2_2_cfrozen_cosine.py --all",
        "python s2_3_arms_table.py",
    ]),
    ("S3", "主线换主角（先冻结协议并 push GitHub，再评估）", [
        "python s3_1_protocol_freeze.py   # 之后人工 push 带时间戳 commit 并记录 SHA",
        "python s3_2_t1_decoupled_train.py --all",
        "python s3_3_t2t3_export.py --split test",
        "python s3_3_t2t3_export.py --split val",
        "python s3_4_wads_blind_confirm.py --export",
        "python s3_4_wads_blind_confirm.py --eval   # 只评一次",
        "python s3_5_external_forward.py --target snowyscenes --tau <T1_val_tau>",
        "python s3_5_external_forward.py --target crossweather --tau <T1_val_tau>",
    ]),
    ("S4", "文献与主图（人工核实 DOI + 出图）", [
        "python s4_1_ref_doi_audit.py --input refs.csv --online",
        "python s4_2_forest_plot.py --points <T1_points_test.npz>",
    ]),
    ("S6", "全局数字回归审计与复现包", [
        "python s6_1_global_number_audit.py --docx <论文.docx> --strict",
        "python s6_2_repro_pack_builder.py",
    ]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default=None, help="仅打印指定阶段 S0/S1/S2/S3/S4/S6")
    a = ap.parse_args()
    X.arg_root()
    print("=" * 72)
    print("S 级旗舰升级执行计划（默认 dry-run，本调度器不自动运行任何实验）")
    print("=" * 72)
    for ph, desc, cmds in PLAN:
        if a.phase and ph != a.phase:
            continue
        print("\n[%s] %s" % (ph, desc))
        for c in cmds:
            print("   ", c)
    print("\n提示：S3-1 冻结后须先 push GitHub 带时间戳 commit，再运行任何新测试评估；")
    print("      WADS confirmation 只评一次；阴性/CI 跨零如实报，不换种子重划或调阈值硬凑。")


if __name__ == "__main__":
    main()
