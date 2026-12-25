# -*- coding: utf-8 -*-
"""建议 4（导师意见）：外部效度、方法边界与点身份审计（零训练，纯 CPU）。

对应最终综合方案「建议 4」与 Gate D：
  - 最终裁决：现阶段不追加训练；目标域重训只会把任务变成 physical-snow classification，
    不能称为原 SemanticSTF invalid-state 任务的外部等价验证。因此本脚本只做可复现的
    数据级审计与效度阶梯汇总，不执行任何目标域 head 重训。

四个模块：
  1. 点身份对齐核查（Gate D）：
     - 逐点断言 wads_T1_points.npz 与既有 wads_points.npz（step20_p1_uplift）的
       y_active / y_accum / seq / frame / n / n_seq / seq_names 全部逐点相等；
     - 报告 point-ID 总数、active(110)/accum(111) 正例数与 positive prevalence；
     - 用 lock 文件独立复算 calibration / confirmation 的点数、正例数、序列数，
       核验与 s3_4_wads_confirm.json 一致，并断言新 confirmation 与旧 12 序列零交集。
  2. 外部效度阶梯汇总（4 层）：
     - L0 内部 SemanticSTF snow → L1 WADS active-snow 零样本 → L2 WADS 序列互斥独立确认
       → L3 Snowy Scenes class-28 物理雪 → L4 跨天气 fog/rain；
     - 每层显式标注标签语义等价性、是否目标域训练、是否调阈值、AUPRC、结论边界；
     - 明确 SemanticSTF invalid ≠ WADS falling snow ≠ Snowy Scenes class-28 snow，
       全部称 non-equivalent label-mapping stress tests，不作 semantic-decidability 外部验证。
  3. 主权方法公平对照边界：
     - 新 WADS confirmation 上 learned vs 5 个零训练基线的 calibration 选优与 confirmation AUPRC；
     - WADS 4.7 learned 0.7483 vs native 3D DSOR 0.7281（差 +0.0202，写互补/接近，非碾压）；
     - Snowy Scenes T1 0.164625 < LiteUNet 0.3033 与 range-view DSOR 0.2239（如实保留）；
     - 显式承认 UIoU/AUIoU 先行工作，不争"首次提出 rejection"优先权。
  4. 域适应边界声明（不训练）：
     - 记录若做 WADS domain-adaptation  study 的强制协议（sequence 完全分离、目标 val 冻结阈值、
       confirmation 只评一次、定义为新任务），供未来独立研究，本脚本不执行。

口径纪律：
  - 唯一指标来源：已核验 JSON 与逐点缓存；不另造指标、不重新选阈值、不重训任何模型。
  - 独立产物目录，不覆盖任何既有 run / 结果 JSON；阴性/CI 跨零如实报告。

用法：
  python s4_external_validity_audit.py
"""
import os
import csv
import json
import argparse
import numpy as np
import s26_common as X

RULES = [
    "建议4 外部效度审计: 零训练零调参, 不重训任何 head; 目标域重训属独立 domain-adaptation 新任务",
    "Gate D 点身份: wads_T1_points.npz 与 wads_points.npz 逐点 y_active/y_accum/seq/frame/n/seq_names 全等",
    "用 lock 独立复算 calibration/confirmation 点数/正例数/序列数, 新 confirmation 与旧12序列零交集",
    "效度阶梯4层显式标注标签等价性/是否训练/是否调阈值/结论边界; 非等价物理雪压力测试≠semantic-decidability外部验证",
    "主权方法: learned 0.7483 vs native3D DSOR 0.7281 写互补; Snowy Scenes T1 0.1646 更低如实保留; 承认 UIoU/AUIoU 先行",
    "阴性/CI 跨零如实报; 不合并不同 WADS 实验为单一外部 AUPRC; 不声称公开预注册时间戳",
]

P20 = r"E:\大三\论文\Scratch_Experiment\05_results\final\d3e\step20_p1_uplift"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-name", default="s4_external_validity_audit.json")
    a = ap.parse_args()

    sha, prereg = X.freeze("s4_external_validity_audit", RULES)
    wads_json = X.jload("s3_4_wads_confirm.json")
    snowy_json = X.jload("s3_5_snowyscenes_T1.json")
    cross_json = X.jload("s3_5_crossweather_T1.json")
    cal_recall = X.jload("paper_wads_cal_frozen_recall_verified.json")
    with open(os.path.join(X.ARCHIVE, "wads_new_split_lock_s26.json"), encoding="utf-8") as f:
        lock = json.load(f)

    # ---------------- 1. 点身份对齐核查 ----------------
    dA = np.load(os.path.join(X.OUT, "wads_T1_points.npz"))
    dB = np.load(os.path.join(P20, "wads_points.npz"))
    align = {}
    for k in ["y_active", "y_accum", "seq", "frame", "n", "n_seq", "seq_names"]:
        align[k] = bool(np.array_equal(dA[k], dB[k]))
    assert all(align.values()), "WADS 两份缓存点身份未逐点对齐: %s" % align
    n = int(dA["n"])
    ya = dA["y_active"].astype(bool)
    yacc = dA["y_accum"].astype(bool)
    assert n == 34370189 and int(ya.sum()) == 6817570 and int(yacc.sum()) == 6149696
    seq_names = list(dA["seq_names"])
    seq = dA["seq"].astype(np.int64)
    name_of = np.array([seq_names[i] for i in seq])

    cal_names = set(lock["calibration_names"])
    conf_names = set(lock["confirmation_names"])
    old_conf = set(lock["old_confirmation_names"])
    assert len(cal_names & conf_names) == 0
    assert len(conf_names & old_conf) == 0 and lock["n_intersection"] == 0
    mc = np.isin(name_of, list(cal_names))
    mt = np.isin(name_of, list(conf_names))
    assert int(mc.sum()) == wads_json["n_cal"] == 2235025
    assert int(mt.sum()) == wads_json["n_conf"] == 9770621
    assert int(ya[mt].sum()) == wads_json["n_conf_positive"] == 1432124
    assert len(conf_names) == wads_json["n_conf_seq"] == 5
    assert lock["sha256"] == wads_json["lock_sha256"]
    point_identity = dict(
        aligned_fields=align, n_points=n,
        n_active_110=int(ya.sum()), active_prevalence=float(ya.mean()),
        n_accum_111=int(yacc.sum()), accum_prevalence=float(yacc.mean()),
        calibration=dict(names=sorted(cal_names), n_points=int(mc.sum()),
                         n_active=int(ya[mc].sum()), prevalence=float(ya[mc].mean())),
        confirmation=dict(names=sorted(conf_names), n_points=int(mt.sum()),
                          n_active=int(ya[mt].sum()), prevalence=float(ya[mt].mean()),
                          n_seq=len(conf_names), overlap_with_old_confirmation=0),
        lock_sha256=lock["sha256"], lock_created=lock["created"],
        note="local hash lock, not a publicly timestamped preregistration")

    # ---------------- 2. 外部效度阶梯 ----------------
    ladder = [
        dict(level="L0-internal", target="SemanticSTF snow (invalid=label 20)",
             label_equivalence="target task (dataset-defined invalid state)",
             target_domain_training="yes (snow train/fine-tune)", threshold="frozen on snow val",
             auprc="LiteUNet B-mask 0.7510±0.0059 (ens 0.7736); T1 0.6610±0.0488 (ens 0.7347)",
             boundary="primary closed-loop evidence under mIoU_OF; not a cross-dataset claim"),
        dict(level="L1-WADS-zero-shot", target="WADS falling snow (class 110)",
             label_equivalence="non-equivalent physical snow ≠ semantic invalid",
             target_domain_training="no (zero-shot)", threshold="frozen on snow val (0.3223)",
             auprc="LiteUNet learned 0.7483 vs native 3D DSOR 0.7281 (Δ +0.0202)",
             boundary="complementary/close to physical filter, not uniform superiority; label-mapping stress test"),
        dict(level="L2-WADS-confirm", target="WADS falling snow (disjoint sequences)",
             label_equivalence="non-equivalent physical snow ≠ semantic invalid",
             target_domain_training="no", threshold="best baseline + τ frozen on disjoint calibration",
             auprc="LiteUNet 0.7837 vs best zero-training 0.3961 (12 seq); T1 0.727661 vs energy 0.534842 (5 seq, ΔAUPRC +0.192819)",
             boundary="sequence-exclusive confirmation of ranking contrast under non-equivalent labels; T1 split lock is local hash lock"),
        dict(level="L3-SnowyScenes", target="Snowy Scenes class-28 physical snow",
             label_equivalence="non-equivalent physical snow ≠ semantic invalid",
             target_domain_training="no", threshold="T1 threshold-free (tau=null)",
             auprc="LiteUNet 0.3033 vs range-view DSOR 0.2239; T1 0.164625 (lower, kept honestly)",
             boundary="weak/negative for T1; 4 classes without ground truth; supports transfer relative to geometric filter only for LiteUNet"),
        dict(level="L4-cross-weather", target="SemanticSTF fog / rain",
             label_equivalence="same invalid=label 20 semantics, different degradation",
             target_domain_training="no (snow-trained)", threshold="frozen on snow val",
             auprc="LiteUNet matrix C 0.3043 / 0.2432 / 0.00003; T1 0.399166 / 0.161675 / 0.0000125 (rain n_inv=20)",
             boundary="failure to transfer across weather; 5/6 cells <0.60 pre-specified threshold"),
    ]

    # ---------------- 3. 主权方法公平对照边界 ----------------
    cal_ap = wads_json["calibration_auprc"]
    best_name = max(cal_ap, key=cal_ap.get)
    assert best_name == "energy"
    me = wads_json["main_endpoint"]
    lc = cal_recall["learned_confirmation_at_cal_frozen_tau"]
    ec = cal_recall["energy_confirmation_at_cal_frozen_tau"]
    sovereignty = dict(
        calibration_auprc=cal_ap, calibration_selected_baseline=best_name,
        new_confirmation=dict(learned_auprc=me["learned_auprc"], best_zt_auprc=me["best_zt_auprc"],
                              delta_auprc=me["delta_auprc"],
                              learned_recall_at_cal_frozen_tau=lc["recall"],
                              energy_recall_at_cal_frozen_tau=ec["recall"]),
        wads47_vs_native3d_dsor=dict(learned=0.7483, native3d_dsor=0.7281, delta=0.0202,
                                     wording="complementary / close, not uniform superiority"),
        snowy_scenes=dict(LiteUNet=0.3033, rv_dsor=0.2239, T1=snowy_json["auprc"],
                          note="T1 lower than both LiteUNet and range-view DSOR; retained honestly"),
        priority=dict(UIoU_AUIoU="Sakaridis et al. (ACDC, Dark Zurich) antecedent acknowledged; "
                      "no claim of first proposing rejection; mIoU_OF is a LiDAR point-level, "
                      "validation-frozen-threshold, oracle-mask-free adaptation"),
        note="do not merge distinct WADS experiments into a single external AUPRC; "
             "cross-weather and accumulated-snow failures retained")

    # ---------------- 4. 域适应边界声明（不训练） ----------------
    domain_adaptation_boundary = dict(
        performed=False,
        reason="Training a head on WADS physical-snow labels changes the task to physical-snow "
               "classification, not SemanticSTF invalid-state prediction; cannot be called "
               "external validation of the original task.",
        if_ever_run_protocol=["train/calibration/confirmation sequences fully disjoint",
                              "target threshold frozen on target validation only",
                              "confirmation evaluated exactly once",
                              "report as a separate domain-adaptation study / new task"],
        note="advisor point 4 'retrain' addressed by protocol discipline and boundary "
             "clarification rather than un-controlled extra training")

    obj = dict(experiment="s4_external_validity_audit", prereg_sha=sha, rules=RULES,
               point_identity=point_identity, validity_ladder=ladder,
               sovereignty=sovereignty, domain_adaptation_boundary=domain_adaptation_boundary)
    p_json = X.jdump(a.out_name, obj)
    print("saved:", p_json)

    csv_path = os.path.join(X.OUT, a.out_name.replace(".json", "_ladder.csv"))
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        cols = ["level", "target", "label_equivalence", "target_domain_training",
                "threshold", "auprc", "boundary"]
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for row in ladder:
            wr.writerow(row)
    print("saved:", csv_path)

    # ---------------- 绘图：外部效度阶梯（分层标注，不并列比较不同目标 AUPRC） ----------------
    try:
        import textwrap
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        avail = {ft.name for ft in font_manager.fontManager.ttflist}
        font = "Palatino Linotype" if "Palatino Linotype" in avail else "DejaVu Serif"
        plt.rcParams.update({"font.family": font, "font.size": 7.8, "svg.fonttype": "path", "pdf.fonttype": 42})
        col_widths = [0.11, 0.25, 0.12, 0.14, 0.38]
        wrap_chars = [13, 30, 14, 17, 47]
        col_labels = ["Level", "Target / label semantics", "Trained on target?", "Threshold", "AUPRC / boundary"]
        def wrap_cell(txt, width):
            return "\n".join(wl for part in str(txt).split("\n")
                             for wl in textwrap.wrap(part, width=width) or [""])
        rows = []
        for r in ladder:
            rows.append([wrap_cell(r["level"], wrap_chars[0]),
                         wrap_cell("%s\n(%s)" % (r["target"], r["label_equivalence"]), wrap_chars[1]),
                         wrap_cell(r["target_domain_training"], wrap_chars[2]),
                         wrap_cell(r["threshold"], wrap_chars[3]),
                         wrap_cell("%s\n— %s" % (r["auprc"], r["boundary"]), wrap_chars[4])])
        fig, ax = plt.subplots(figsize=(13.86 / 2.54, 8.4 / 2.54))
        ax.axis("off")
        tbl = ax.table(cellText=rows,
                       colLabels=[wrap_cell(c, wrap_chars[j]) for j, c in enumerate(col_labels)],
                       cellLoc="left", loc="center", colWidths=col_widths)
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(6.0)
        # 按每行最大文本行数动态设置行高，彻底避免相邻行重叠
        n_rows = len(rows) + 1
        line_counts = []
        for i in range(n_rows):
            cells = [tbl[(i, j)] for j in range(len(col_widths))]
            mx = max(len(c.get_text().get_text().split("\n")) for c in cells)
            line_counts.append(mx)
        tot = sum(line_counts)
        avail_h = 0.88
        for i, lc in enumerate(line_counts):
            for j in range(len(col_widths)):
                cell = tbl[(i, j)]
                cell.set_height(avail_h * lc / tot)
                cell.set_edgecolor("#CCCCCC")
                cell.set_linewidth(0.5)
                cell.PAD = 0.03
            if i == 0:
                cell.set_facecolor("#EAEAEA")
                cell.get_text().set_weight("bold")
            elif i % 2 == 0:
                cell.set_facecolor("#F7F7F7")
        ax.set_title("External-validity ladder (external targets are non-equivalent physical-snow stress tests)",
                     fontsize=8.0, pad=8)
        fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.01)
        for ext in ("png", "pdf", "svg"):
            fig.savefig(os.path.join(X.OUT, "s4_external_validity_ladder.%s" % ext),
                        dpi=600 if ext == "png" else None, facecolor="white")
        plt.close(fig)
        print("saved figure: s4_external_validity_ladder.(png/pdf/svg)")
    except ImportError:
        print("  警告：matplotlib 不可用，仅输出 JSON/CSV")

    print("=== 摘要 ===")
    print("点身份逐点对齐: %d/%d 字段 True; n=%d, active=%d, accum=%d"
          % (sum(align.values()), len(align), n, int(ya.sum()), int(yacc.sum())))
    print("lock 复算: cal=%d conf=%d conf_pos=%d conf_seq=%d 与旧12序列交集=0"
          % (int(mc.sum()), int(mt.sum()), int(ya[mt].sum()), len(conf_names)))
    print("calibration 选优基线=%s (%.4f); confirmation learned=%.6f vs %.6f (Δ+%.6f)"
          % (best_name, cal_ap[best_name], me["learned_auprc"], me["best_zt_auprc"], me["delta_auprc"]))
    print("主权边界: WADS4.7 learned 0.7483 vs DSOR 0.7281 (+0.0202, 互补); Snowy Scenes T1=%.6f 更低如实保留" % snowy_json["auprc"])
    print("域适应重训: performed=%s (遵循最终方案'现阶段不追加训练')" % domain_adaptation_boundary["performed"])


if __name__ == "__main__":
    main()
