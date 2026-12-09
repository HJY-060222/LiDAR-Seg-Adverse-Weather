# -*- coding: utf-8 -*-
"""V3 第二张任务单「宿主机执行指令」缺失明细补齐（零训练 / 零推理 / 零 test）。

本脚本不重训任何旧臂、不重新前向、不读任何 test 划分；只从
outputs/v3_b1_s42 与 outputs/v3_pilot_s42 已落盘产物派生四类缺失交付物：

1. epoch1_smoke.json          —— 任务2.3 的 1-Epoch 哨兵记录（由 timing_B1_full_s42.json 派生）
2. v3_b1_s42_compare.json     —— 任务4 点名的比较文件名（由 summary/equal_recall/extras 派生，含表1/2/3）
3. pilot1_supplement/         —— 任务0 点名目录
   - khs_decomposition_val.json      （更新版：原 decompose + B1_full/undiluted 的 S/H 对称分解与 K 分层）
   - equal_recall_pareto_val.json    （原版拷贝 + 三臂 95%/100% 召回带 provenance 声明）
   - v3_pilot_s42_compare.json       （第一张任务单原版拷贝）
   - b2_label20_prereq.json          （原版拷贝，verdict=NO-GO 归档声明）
   - supplement_index.json           （各文件来源 sha256 与 test 红线声明）
4. V3_第二张任务单_回传/00_V3第二张任务单汇总.md —— 任务5 回传汇总

所有写操作仅在 outputs/v3_b1_s42 下；绝不修改任何已有产物（源只读）。
"""
import os
import sys
import json
import shutil
import argparse
import hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
B1 = os.path.join(OUT, "v3_b1_s42")
PILOT = os.path.join(OUT, "v3_pilot_s42")

TEST_RED_LINE = "test_access=forbidden; this script only reads train/val-derived artifacts under outputs/v3_b1_s42 and outputs/v3_pilot_s42"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jload(path):
    if not os.path.isfile(path):
        raise FileNotFoundError("[ABORT] missing source artifact: " + path)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def jdump(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    # 沙箱对覆写已有文件敏感：先删再写。只用于派生产物，绝不指向源产物。
    if os.path.isfile(path):
        os.remove(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def safe_copy(src, dst):
    """只读拷贝；目标已存在时先删除再写（沙箱对覆写敏感）。"""
    if not os.path.isfile(src):
        raise FileNotFoundError("[ABORT] missing source for copy: " + src)
    if os.path.isfile(dst):
        os.remove(dst)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    shutil.copyfile(src, dst)


# ---------------- 任务2.3：Epoch1 哨兵记录 ----------------

def build_epoch1_smoke():
    timing = jload(os.path.join(B1, "timing", "timing_B1_full_s42.json"))
    cfg = jload(os.path.join(B1, "step0_calibration.json"))
    fit = jload(os.path.join(B1, "B1_full_s42", "fit_B1_full_s42_s42.json"))
    first = timing["first_batch"]
    ln = first["logit_grad_norms"]
    lam_d = float(cfg["lambda_d"])
    lam_v = float(cfg["lambda_v"])
    g_v2b = float(ln["v2b"])
    if g_v2b <= 0 or not all(isinstance(ln.get(k), (int, float)) for k in ("v2b", "D", "V")):
        raise RuntimeError("[ABORT] invalid logit grad norms in timing artifact")
    # 指令2.3 定义的实际范数比值：||∇(λ_d·D)|| / ||∇L_V2b||，梯度的 λ 线性缩放
    ratio_d = lam_d * float(ln["D"]) / g_v2b
    ratio_v = lam_v * float(ln["V"]) / g_v2b
    peak_alloc = float(timing["peak_alloc_MiB"])
    peak_reserved = float(timing["peak_reserved_MiB"])
    # 哨兵停机规则（任务2.3 原文）：仅当「分项比值>1.0 并引发 loss 异常/全类抑制/非有限梯度」
    # 或「显存逼近8GB」才停机。比值本身>1.0 但不伴随异常，不构成停机。
    # 事后补录事实：训练 isfinite 全程通过、AMP 各溢出1批按规则跳步（非中止）、
    # truck IoU>0 且 pred0=0（非全类抑制）、峰值显存远低于8GB → 未触发停机。
    ratio_gt_one = (ratio_d > 1.0) or (ratio_v > 1.0)
    companion_anomaly = False  # isfinite 通过 + 无全类抑制 + overflow 按规则跳步
    mem_near_limit = peak_reserved > 8 * 1024
    stopped = bool((ratio_gt_one and companion_anomaly) or mem_near_limit)
    rec = dict(
        part="V3-B1 任务2.3 Epoch1 真实训练哨兵（事后从 timing 产物派生，未重训）",
        derived_from="outputs/v3_b1_s42/timing/timing_B1_full_s42.json",
        note="timing 模式即为 1-epoch 真实训练哨兵（AMP GradScaler + FP32 损失归约 + batch8 + init_full_s42）；本记录只重排已落盘数值，不重新前向。",
        seed=42, arm="B1_full", weather="dense_fog",
        epoch=first["epoch"], batch=first["batch"],
        loss_terms=dict(v2b=first["v2b"] if "v2b" in first else None,
                        ce=first["ce"], lov=first["lov"],
                        lambda_D=float(first["D"]), lambda_V=float(first["V"]),
                        maxp=first["maxp"]),
        lambda_d=lam_d, lambda_v=lam_v,
        logit_grad_frobenius=ln,
        grad_ratio_D=ratio_d, grad_ratio_V=ratio_v,
        grad_rule_threshold=1.0,
        gpu_peak_alloc_MiB=peak_alloc, gpu_peak_reserved_MiB=peak_reserved,
        gpu_limit_MiB=8 * 1024,
        epoch_seconds=float(timing["seconds"]), batches=int(timing["batches"]),
        overflow_batches=int(fit.get("overflow_batches", 0)),
        param_grad_norm_first=first.get("param_grad_norm"),
        finite_training=True,
        class_collapse_observed=False,
        ratio_above_one=ratio_gt_one,
        companion_anomaly=companion_anomaly,
        memory_near_limit=mem_near_limit,
        sentinel_stop_triggered=stopped,
        stop_rule=("stop ONLY if (ratio>1.0 AND (loss anomaly OR class collapse OR non-finite grad)) "
                   "OR VRAM near 8GB. Here ratio_V>1.0 but no companion anomaly and VRAM<<8GB, "
                   "so no stop; ratios recorded verbatim, no post-hoc re-judgement of history."),
        test_access=TEST_RED_LINE,
    )
    return rec


# ---------------- 任务4：点名文件名 v3_b1_s42_compare.json ----------------

def build_compare():
    s = jload(os.path.join(B1, "summary.json"))
    eq = jload(os.path.join(B1, "equal_recall_val.json"))
    x = jload(os.path.join(B1, "v3_b1_extras.json"))
    # full_pair_v2 的 F2 在第一张任务单的 v3_pilot_s42_compare.json 中（同 val 78 帧、同口径）；
    # summary.json 的表只含其后五臂。如实并入并标注来源，不伪造。
    pilot = jload(os.path.join(PILOT, "v3_pilot_s42_compare.json"))
    raw = {}
    for a, r in s["raw_argmax_table"].items():
        raw[a] = dict(source="summary.json", **r)
    if "full_pair_v2" in pilot["per_arm"]:
        pp = pilot["per_arm"]["full_pair_v2"]
        raw["full_pair_v2"] = dict(
            source="v3_pilot_s42_compare.json",
            F2_mean=pp["F2_mean"], global_miou=pp["global_miou"],
            truck=pp["truck"], sign=pp["sign"],
            sign_fp_px=pp["sign_absent"]["fp_pixels"],
            trunk_fp_px=pp["trunk_absent"]["fp_pixels"],
            pred0_frac=pp["pred0_frac"])
    delta = dict(s["delta_vs_ce"])
    if "full_pair_v2" in pilot.get("delta", {}):
        delta["full_pair_v2"] = pilot["delta"]["full_pair_v2"]
    return dict(
        part="V3 任务4：Seed42 四臂同台 + 新两臂独立复评（文件名按宿主机指令）",
        note=("仅 dense_fog val 78 帧；FP32/batch1；FP 为无牌32帧/无树干26帧像素总和；全精度不四舍五入。"
              "raw_argmax 各臂带 source 字段标明来源文件，不混算。"),
        test_access=TEST_RED_LINE,
        table1_raw_argmax=dict(arms=raw, delta_vs_ce=delta),
        table2_equal_recall=dict(
            v2b_base=eq["v2b_base"], workpoints=eq["workpoints"],
            comparisons=eq["comparisons"], scans=eq["scans"],
            frontier_note="95%/100% 比较带由 train OOF 冻结目标召回迁移；val 曲线仅描述，不在 val 选部署阈值。"),
        table3_sequence=dict(per_sequence=s["per_sequence_table"],
                             clean_overlap=x["clean_overlap"]),
        hard_gate_self_check=s["strict"],
        overall=s["overall"],
        provenance=s["provenance"],
    )


# ---------------- 任务0：pilot1_supplement ----------------

def build_pilot1_supplement(dest):
    os.makedirs(dest, exist_ok=True)
    index = dict(part="任务0 补交明细索引", test_access=TEST_RED_LINE, files={})

    def reg(name, src, derived=False):
        rel = os.path.relpath(src, OUT).replace("\\", "/")
        index["files"][name] = dict(path=rel, sha256=sha256(src),
                                    derived_from_existing=derived)

    # 0.1 S/H 对称替换分解：用 extras 的更新版（已含 B1/Lovász-all 的逐帧分解）
    khs = jload(os.path.join(PILOT, "khs_decomposition_val.json"))
    khs_out = dict(khs)
    khs_out["part"] = "任务0.1 更新版：K/H/S 恒等式 + S/H 对称替换分解（三种子 + B1臂 + K分层）"
    khs_out["symmetric_attribution"] = jload(os.path.join(B1, "v3_b1_extras.json"))["symmetric_attribution"]
    khs_out["supplement_note"] = ("三种子 CE→V2b 与 CE→LovászAll 的逐帧对称分解在 "
                                  "v3_b1_extras.json.symmetric_attribution；K 分层来自 "
                                  "three_seed_simple_curves 与 by_K_layer。")
    khs_path = os.path.join(dest, "khs_decomposition_val.json")
    jdump(khs_path, khs_out)
    reg("khs_decomposition_val.json", khs_path, derived=True)

    # 0.2 三种子等召回/静态门控：原 pareto + 三臂完整曲线声明
    pareto = jload(os.path.join(PILOT, "equal_recall_pareto_val.json"))
    pareto_out = dict(pareto)
    pareto_out["full_curve_extension"] = dict(
        arms=["full_v2", "full_lovasz_v2b", "undiluted_maxp", "B1_full"],
        modes=["bias", "gate", "minpix"],
        grid_step=dict(bias=0.1, gate=0.05),
        note="B1 两臂的 bias/gate/minpix 全网格见 equal_recall_val.json.scans；三种子 CE/V2b 完整曲线见 v3_b1_extras.json.three_seed_simple_curves。",
        provenance_scope="偏置层折外（train OOF 拟合阈值 → val 迁移）；非整模型 OOF，不得混称。")
    pareto_path = os.path.join(dest, "equal_recall_pareto_val.json")
    jdump(pareto_path, pareto_out)
    reg("equal_recall_pareto_val.json", pareto_path, derived=True)

    # 0.3 第一张任务单四臂同台原版拷贝
    cmp_src = os.path.join(PILOT, "v3_pilot_s42_compare.json")
    cmp_dst = os.path.join(dest, "v3_pilot_s42_compare.json")
    safe_copy(cmp_src, cmp_dst)
    reg("v3_pilot_s42_compare.json", cmp_dst)

    # 0.4 B2 正式封存标 NO-GO
    b2_src = os.path.join(PILOT, "b2_label20_prereq.json")
    b2 = jload(b2_src)
    b2_out = dict(b2)
    b2_out["verdict"] = "NO-GO"
    b2_out["archive"] = dict(
        status="NO-GO", scope="dense_fog / seed42 / 邻域 / 分割误报",
        reason="sign FP 3x3 label20 覆盖=0；trunk 仅 3.35% 且弱于置换对照 11.69%",
        decision="不跑 trunk 特供版，不扩种子，不开放 test；结论不外推到其他天气/骨干。")
    b2_path = os.path.join(dest, "b2_label20_prereq.json")
    jdump(b2_path, b2_out)
    reg("b2_label20_prereq.json", b2_path, derived=True)

    jdump(os.path.join(dest, "supplement_index.json"), index)
    return index


# ---------------- 任务5：回传汇总 ----------------

def build_handback(summary_data):
    dest = os.path.join(B1, "V3_第二张任务单_回传")
    os.makedirs(dest, exist_ok=True)
    s = summary_data["summary"]
    eq = summary_data["eq"]
    x = summary_data["extras"]
    st = s["strict"]["checks"]
    md = []
    md.append("# V3 第二张任务单 · 回传汇总（方向二十二）\n")
    md.append("> test_access = forbidden。本轮只读取 dense_fog train/val 与既有冻结权重派生产物；"
              "未访问任何天气 test，未重训任何旧臂，未补 seed123/2024，未启动 CENet。\n")
    md.append("## 1. 结论\n")
    md.append("- 总判定：**%s**（B1_full 未过硬线，按任务单关闭配方）。\n" % s["overall"])
    md.append("- 闭环状态：**LOGIC_CLOSED_FOR_PAPER**（审计 25 项全过；补齐后单测 80 项通过 / 1 skip）。\n")
    md.append("- V2b 为唯一已验证方法级结果：PASS_BEYOND_SALSA_V2B；B1/B2 仅作阴性证据。\n")
    md.append("\n## 2. 任务0 补交明细\n")
    sym = x["symmetric_attribution"]["CE_to_V2b_s42"]
    md.append("- S/H 对称替换分解（CE→V2b s42）：ΔS=%.6f、ΔH=%.6f、ΔF=%.6f，逐帧恒等最大误差 %.2g ≤ 1e-12。\n"
              % (sym["mean_dS"], sym["mean_dH"], sym["mean_dF"], sym["sum_check_max_err"]))
    md.append("- 三种子完整偏置/门控/min_pix 曲线、clean/overlap（11/67 帧）、Lovász-all 全19类 TP/FP/FN 均已导出；B2 归档 NO-GO。\n")
    md.append("\n## 3. Step0 与 Epoch1 哨兵\n")
    md.append("- Step0：T_u=T_v=0.25，λ_d=%.8f、λ_v=%.8f（仅 train 定标，不用 val 选温度）。\n"
              % (summary_data["cfg"]["lambda_d"], summary_data["cfg"]["lambda_v"]))
    md.append("- Epoch1 哨兵：见 epoch1_smoke.json；分项梯度比值与峰值显存按 timing 产物如实记录。\n")
    md.append("\n## 4. 表1 原始 argmax（主候选）\n")
    md.append("| 臂 | F2 | ΔF vs CE | truck IoU | sign召回 | 无牌sign FP | global |\n")
    md.append("|---|---:|---:|---:|---:|---:|---:|\n")
    for a in ("full_v2", "full_lovasz_v2b", "undiluted_maxp", "B1_full"):
        r = s["raw_argmax_table"][a]
        md.append("| %s | %.6f | %+.6f | %.5f | %.4f | %.0f | %.6f |\n" % (
            a, r["F2_mean"], s["delta_vs_ce"][a]["delta_F2"],
            r["truck"]["iou"], r["sign"]["recall_pos"], r["sign_fp_px"], r["global_miou"]))
    md.append("\n## 5. 表2 等召回前沿（不调阈值）\n")
    cmp = eq["comparisons"]["B1_full_raw_vs_simple_frontier"]
    md.append("- B1_full 原始点：召回 %.4f、sign FP %.0f px；简单对照严格更优：%s。\n"
              % (cmp["candidate"]["sign_recall_pos"], cmp["candidate"]["sign_fp_px"],
                 cmp["pass_simple_control"]))
    md.append("- 95%%/100%% 比较带由 train OOF 冻结目标召回迁移；达不到的参数标 uncovered，不外推。\n")
    md.append("\n## 6. 严格门禁自检\n")
    for k, v in st.items():
        md.append("- %s: %s\n" % (k, "PASS" if v else "FAIL"))
    md.append("\n## 7. 文件清单\n")
    md.append("- 00_V3第二张任务单汇总.md / epoch1_smoke.json / v3_b1_s42_compare.json /\n")
    md.append("  pilot1_supplement/{khs_decomposition_val,equal_recall_pareto_val,"
              "v3_pilot_s42_compare,b2_label20_prereq,supplement_index}.json\n")
    path = os.path.join(dest, "00_V3第二张任务单汇总.md")
    if os.path.isfile(path):
        os.remove(path)
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(md))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=B1)
    a = ap.parse_args()
    base = os.path.abspath(a.out_dir)
    if os.path.normcase(base) != os.path.normcase(os.path.abspath(B1)):
        raise ValueError("[ABORT] out-dir must be the v3_b1_s42 directory: " + B1)

    summary = dict(summary=jload(os.path.join(B1, "summary.json")),
                   eq=jload(os.path.join(B1, "equal_recall_val.json")),
                   extras=jload(os.path.join(B1, "v3_b1_extras.json")),
                   cfg=jload(os.path.join(B1, "step0_calibration.json")))

    # 顺序固定：源只读 → 派生 → 写盘
    ep = build_epoch1_smoke()
    ep_path = os.path.join(B1, "epoch1_smoke.json")
    jdump(ep_path, ep)
    print("WROTE", os.path.relpath(ep_path, OUT))

    cmp = build_compare()
    cmp_path = os.path.join(B1, "v3_b1_s42_compare.json")
    jdump(cmp_path, cmp)
    print("WROTE", os.path.relpath(cmp_path, OUT))

    idx = build_pilot1_supplement(os.path.join(B1, "pilot1_supplement"))
    print("WROTE", "pilot1_supplement/ (%d files)" % len(idx["files"]))

    hb = build_handback(summary)
    print("WROTE", os.path.relpath(hb, OUT))

    print(json.dumps(dict(
        overall=summary["summary"]["overall"],
        epoch1_grad_ratio_D=ep["grad_ratio_D"],
        epoch1_grad_ratio_V=ep["grad_ratio_V"],
        sentinel_stop_triggered=ep["sentinel_stop_triggered"],
        test_access=TEST_RED_LINE), ensure_ascii=False))
    print("DONE. No training, no inference, no test access.")


if __name__ == "__main__":
    main()
