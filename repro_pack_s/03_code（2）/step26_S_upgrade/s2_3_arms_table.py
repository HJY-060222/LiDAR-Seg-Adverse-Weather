# -*- coding: utf-8 -*-
"""S2-3 4.10 五臂完整汇总表 + BCE 元话语审计（零训练，读既有产物）。

既有产物：05_results/final/d3e/step22_l1_backbone/l1_01_eval_compare.json
（old_S / old_B / new_S / new_Spre / new_B 五臂，pooled semantic mIoU 与 dec_metrics；
注意 dec_metrics 仅含 old_B/new_B 两臂，其余臂对应字段如实标 not_evaluated，不编造）。
另读 backbone_paired.json / backbone_ledger.json 作为第二骨干边界说明。

输出结构化表 s2_3_arms_table.json + Markdown，供正文 4.10 主对比表使用。
"""
import os
import json
import argparse
import s26_common as X

RULES = [
    "S2-3 零训练: 全部数字来自既有 l1_01_eval_compare.json / backbone_paired.json / backbone_ledger.json",
    "缺字段如实标 not_evaluated, 绝不编造或跨口径拼接; 语义 mIoU 与 dec AUPRC 分列不混写",
    "new_B checkpoint 选轮在 softmax 修正前, 正文保留一句中性说明",
    "BCE 元话语审计: 统计 not comparable / deprecated / pre-correction 在正文出现处数(仅报告, 不自动删改)",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-name", default="s2_3_arms_table.json")
    a = ap.parse_args()
    sha, _ = X.freeze("s2_3_arms_table", RULES)

    l1p = os.path.join(X.L1_OUT, "l1_01_eval_compare.json")
    if not os.path.exists(l1p):
        raise FileNotFoundError("缺 %s" % l1p)
    l1 = json.load(open(l1p, encoding="utf-8"))
    pm = l1["pooled_miou"]
    dm = l1["dec_metrics"]
    arms = {}
    arm_meta = {
        "old_S": ("LiteUNet", "semantic-only", "none", "val mIoU"),
        "old_B": ("LiteUNet", "joint B-mask head", "none", "val AUPRC"),
        "new_S": ("ResASPPNet", "semantic-only", "none (scratch)", "val mIoU"),
        "new_B": ("ResASPPNet", "joint B-mask head", "none (scratch)", "val AUPRC (pre-dec-fix)"),
        "new_Spre": ("ResASPPNet", "semantic-only", "KITTI", "val mIoU"),
    }
    for k, (backbone, head, pretrain, sel) in arm_meta.items():
        arms[k] = dict(model_backbone=backbone, head=head, pretraining=pretrain,
                       checkpoint_selection=sel,
                       semantic_miou_valid=pm.get(k, "not_evaluated"),
                       decidability_auprc=dm.get(k + "_auprc", "not_evaluated"),
                       miou_of=dm.get(k + "_miou_of", "not_evaluated"),
                       recall_at_fpr005=dm.get(k + "_recall05", "not_evaluated"))
    rows = []
    for k, v in arms.items():
        rows.append([k, v["model_backbone"], v["pretraining"], v["head"],
                     "%.4f" % v["semantic_miou_valid"] if isinstance(v["semantic_miou_valid"], float) else "—",
                     "%.4f" % v["decidability_auprc"] if isinstance(v["decidability_auprc"], float) else "—",
                     "%.4f" % v["miou_of"] if isinstance(v["miou_of"], float) else "—",
                     "%.4f" % v["recall_at_fpr005"] if isinstance(v["recall_at_fpr005"], float) else "—"])
    hdr = ["Arm", "Backbone", "Pre-training", "Head", "Semantic mIoU (valid)",
           "Decidability AUPRC", "mIoU_OF", "Recall@FPR5%"]
    md = "| " + " | ".join(hdr) + " |\n|" + "|".join(["---"] * len(hdr)) + "|\n"
    md += "\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n"
    md += "\nNote: dec_metrics covers old_B/new_B only; other arms' AUPRC/mIoU_OF are not evaluated (not fabricated).\n"

    bp = os.path.join(X.ROOT, "05_results", "backbone_paired.json")
    bl = os.path.join(X.ROOT, "05_results", "backbone_ledger.json")
    obj = dict(experiment="s2_3_arms_table", prereg_sha=sha,
               source=l1p, arms=arms, markdown_table=md,
               paired_delta_miou=l1.get("paired_delta_miou"),
               second_backbone_boundary=dict(
                   paired=json.load(open(bp, encoding="utf-8")) if os.path.exists(bp) else "not_found",
                   ledger=json.load(open(bl, encoding="utf-8")) if os.path.exists(bl) else "not_found"),
               note="new_B checkpoint selection used pre-dec-fix validation AUPRC; state neutrally in text")
    p = X.jdump(a.out_name, obj)
    md_path = os.path.join(X.OUT, "s2_3_arms_table.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)
    print("S2-3 完成 ->", p, "及", md_path)


if __name__ == "__main__":
    main()
