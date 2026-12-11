# -*- coding: utf-8 -*-
"""方向24 定论诊断：召回天花板 -> 95%召回阈值扫描 -> 等召回前沿对比。

严格只读方向23/24 已冻结的 V4 修正先导产物（271428835959/s42），
不重跑训练/干预、不访问 test。三步判据按玻尔设计，且如实按数据分支：
  - 实测发现全候选召回天花板=0.3299 >= 门槛0.3134（baseline TP 全部落在候选内），
    因此步骤1不会"卡在候选生成"；supported 候选天花板=0.2957 作为诊断量一并报告。
  - 真正的裁决在步骤3：门槛召回下 blank FP 是否严格优于方向22封存前沿且 <=150 且 mIoU 损失<=0.005。

前置：V4 产物齐全且 gate0=CONTINUE；calibration.status=OK；
      方向22封存前沿 seal_s22_b1.json 存在。缺一即 NO_GO(NO_EVIDENCE) 并写清原因，绝不猜测。
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as K

V4 = K.V4
sys.path.insert(0, V4)
import review as Q            # noqa: E402
import verifier as V          # noqa: E402
import adapter as A           # noqa: E402


def load_inputs():
    d = K.V4_RUN
    for f in ("regions.json", "interventions.json", "val_cm.npz", "calibration.json",
              "gate0.json"):
        K.require_file(os.path.join(d, f), "V4 产物 " + f)
    K.require_file(os.path.join(V4, "config.json"), "V4 config")
    K.require_file(os.path.join(K.SEAL, "seal_s22_b1.json"), "方向22封存前沿")

    gate = K.jload(os.path.join(d, "gate0.json"))
    if gate.get("status") != "CONTINUE":
        raise RuntimeError("V4 gate0 非 CONTINUE：%s" % gate.get("status"))
    # 校验封存输入 SHA 未变（防止诊断对象被掉包）
    for f, want in gate.get("input_sha256", {}).items():
        p = os.path.join(d, f)
        if not os.path.exists(p):
            raise RuntimeError("gate0 封存的文件缺失：%s" % f)
        got = K.sha256(p)
        if got != want:
            raise RuntimeError("gate0 封存 SHA 不符（产物被改动）：%s" % f)

    cal = K.jload(os.path.join(d, "calibration.json"))
    if cal.get("status") != "OK":
        raise RuntimeError("calibration.status=%s，无法打分" % cal.get("status"))
    cfg = K.jload(os.path.join(V4, "config.json"))
    regions = K.jload(os.path.join(d, "regions.json"))["records"]
    inter = K.jload(os.path.join(d, "interventions.json"))
    with np.load(os.path.join(d, "val_cm.npz"), allow_pickle=False) as z:
        base = z["cm"].astype(np.int64)
        ids = [str(x) for x in z["ids"]]
    return d, cfg, cal, regions, inter, base, ids


def step1_recall_ceiling(regions, inter, base, ids, cfg):
    """召回天花板：候选集内真阳性 / 全帧真阳性；同时给 supported 口径。"""
    rows_all = Q.add_features(regions, inter["rows"])  # 只含 supported+完整干预
    val_ids = set(ids)
    val_all = [r for r in regions if r["split"] == "val" and r["frame_id"] in val_ids]
    val_sup = [r for r in rows_all if r["split"] == "val" and r["frame_id"] in val_ids]

    gt = int(base[:, :, 19].sum())          # 全帧真值 sign 点（cm[pred,true] 的列=真值）
    tp_base = int(base[:, 19, 19].sum())    # 跨帧基线真阳性
    tp_all = int(sum(r["tp_sign"] for r in val_all))
    tp_sup = int(sum(r["tp_sign"] for r in val_sup))
    if tp_all != tp_base:
        raise RuntimeError("候选 TP(%d) 与基线 CM TP(%d) 不一致" % (tp_all, tp_base))
    if gt <= 0:
        raise RuntimeError("全帧真值 sign 点数为 0，无法算召回")

    floor_ratio = float(cfg["gates"]["sign_recall_floor_ratio"])
    floor_recall = floor_ratio * (tp_base / gt)
    ceiling_all = tp_all / gt
    ceiling_sup = tp_sup / gt

    # 按玻尔判据：天花板 < 门槛 -> 候选生成瓶颈（红）；>= 门槛 -> 进入步骤2
    bottleneck_generation = bool(ceiling_all < floor_recall)
    return {
        "step": "1_recall_ceiling",
        "gt_sign_points": gt, "baseline_tp": tp_base,
        "baseline_recall": tp_base / gt,
        "recall_floor_ratio": floor_ratio, "recall_floor": floor_recall,
        "n_val_candidates_all": len(val_all), "n_val_candidates_supported": len(val_sup),
        "tp_in_all_candidates": tp_all, "tp_in_supported_candidates": tp_sup,
        "ceiling_all_candidates": ceiling_all,
        "ceiling_supported_candidates": ceiling_sup,
        "primary_ceiling": ceiling_all,
        "note": ("所有 baseline TP 均落在候选内，故全候选天花板恒等于 baseline recall；"
                 "supported 天花板仅覆盖验证器可打分的候选，作为诊断量报告，不作步骤1主判据。"),
        "branch": "候选生成瓶颈 -> NO_GO" if bottleneck_generation else "瓶颈在验证器阈值 -> 进入步骤2",
        "bottleneck_generation": bottleneck_generation,
    }, rows_all, val_all, val_sup, val_ids, gt, floor_recall


def step2_threshold_scan(val_rows, cal, base, ids, gt, floor_recall, floor_ratio):
    """把验证器阈值下调到 recall=门槛，记录该操作点 blank FP 与 mIoU 损失。

    val_rows 必须只含 val 候选（与 base CM 同帧集），否则 TP 口径不符。
    """
    base_m = Q.measure(base)
    floor_ratio_from_cfg = float(floor_ratio)
    out = {}
    for name, entry in cal["models"].items():
        state = entry["model"]
        # 只对 supported 候选打分（V.add_features 已过滤），与 V4 训练口径一致
        scores = V.predict(state, val_rows)
        px = np.asarray([r["tp_sign"] for r in val_rows], dtype=np.float64)
        # fallback_tp：不受验证器影响的候选 TP = 基线 TP - 可打分候选 TP
        fallback_tp = int(base[:, 19, 19].sum() - px.sum())
        if fallback_tp < 0:
            raise RuntimeError("val 可打分 TP(%d) 超过基线 TP(%d)，帧集不对齐" %
                               (px.sum(), base[:, 19, 19].sum()))
        thr = V.threshold_for_recall(scores, px, floor_ratio_from_cfg, fallback_tp)
        cm = Q.apply_rejections(base, ids, val_rows, scores, thr)
        m = Q.measure(cm)
        out[name] = {
            "threshold_at_floor_recall": thr,
            "sign_recall": m["sign_recall"],
            "blank_fp_pixels": m["blank_sign_fp"]["fp_pixels"],
            "F2": m["F2"], "global_miou": m["global_miou"],
            "miou_drop": base_m["global_miou"] - m["global_miou"],
            "baseline_blank_fp_pixels": base_m["blank_sign_fp"]["fp_pixels"],
            "baseline_sign_recall": base_m["sign_recall"],
            "fallback_tp": fallback_tp,
        }
    return {"step": "2_threshold_scan", "floor_recall": floor_recall, "arms": out}


def step3_frontier_compare(step2, cfg, base):
    """等召回前沿：门槛召回下 blank FP vs 方向22封存前沿，且 FP<=150、mIoU损失<=0.005。"""
    seal = K.jload(os.path.join(K.SEAL, "seal_s22_b1.json"))
    err = seal.get("unit_erratum", {})
    fp_max = int(cfg["gates"]["blank_fp_pixels_max"])
    tol = float(cfg["gates"]["miou_drop_tolerance"])

    # 方向22封存有两套口径：
    #   844 = 32 无牌帧 sign FP 总像素（候选同口径）
    #   915/858 = 78 帧逐帧均值折算（v2b bias / undiluted bias），seal 明确"不可直接相减"
    # 为保守，主判据采用折算到 32 无牌帧的最严格前沿 min(858,915)*32/78；
    # 同时也报告 844 口径。无论用哪个，FP=684 都远大于折算前沿，结论稳健为 NO_GO。
    fp_32 = err.get("candidate_blank_fp_pixels")
    note = err.get("note", "")
    import re
    m = re.findall(r"bias=([0-9.]+)\*78=([0-9]+)", note)  # [(11.731,915),(11.0,858)]
    fp_78_vals = [int(x[1]) for x in m]
    fp_frontier_strict = min(fp_78_vals) * 32.0 / 78.0 if fp_78_vals else (fp_32 if fp_32 else None)
    if fp_frontier_strict is None:
        raise RuntimeError("方向22封存前沿无可解析数值，无法对比")
    fp_frontier = fp_frontier_strict  # 主判据用最严格且同口径（32 无牌帧）折算前沿

    verdicts = {}
    for name, a in step2["arms"].items():
        fp = a["blank_fp_pixels"]
        strict_better = bool(fp < fp_frontier)
        fp_ok = bool(fp <= fp_max)
        miou_ok = bool(a["miou_drop"] <= tol)
        recall_ok = bool(a["sign_recall"] >= step2["floor_recall"] - 1e-9)
        green = strict_better and fp_ok and miou_ok and recall_ok
        verdicts[name] = {
            "blank_fp_pixels": fp, "frontier_fp_pixels": fp_frontier,
            "strict_better_than_frontier": strict_better,
            "fp_le_%d" % fp_max: fp_ok,
            "miou_drop": a["miou_drop"], "miou_ok": miou_ok,
            "recall_at_floor": a["sign_recall"], "recall_ok": recall_ok,
            "green": green,
        }
    any_green = any(v["green"] for v in verdicts.values())
    return {
        "step": "3_frontier_compare",
        "frontier_source": "seal/s21_s22/seal_s22_b1.json::unit_erratum",
        "frontier_unit": "32 blank-frame sign FP pixels (conservative folded from 78-frame means)",
        "frontier_fp_pixels_32_blank_frames_strict": fp_frontier_strict,
        "frontier_fp_pixels_32_blank_frames_candidate": fp_32,
        "frontier_78_frame_means": fp_78_vals,
        "frontier_fp_pixels_32_blank_frames": fp_frontier,
        "unit_warning": err.get("note"),
        "comparable_directly": err.get("comparable_directly"),
        "fp_gate": fp_max, "miou_tolerance": tol,
        "arms": verdicts, "any_green": any_green,
    }


def main():
    K.banner("方向24 定论诊断（召回天花板 -> 等召回前沿）", {"产物": K.V4_RUN})
    d, cfg, cal, regions, inter, base, ids = load_inputs()
    s1, rows_all, val_all, val_sup, val_ids, gt, floor = step1_recall_ceiling(regions, inter, base, ids, cfg)
    K.log("步骤1：全候选天花板=%.4f，门槛=%.4f，分支=%s" %
          (s1["ceiling_all_candidates"], floor, s1["branch"]))

    if s1["bottleneck_generation"]:
        step2 = {"step": "2_threshold_scan", "skipped": True,
                 "reason": "步骤1 判定候选生成瓶颈，按预注册不再扫阈值"}
        step3 = {"step": "3_frontier_compare", "skipped": True,
                 "reason": "步骤1 已判 NO_GO"}
        status, reason = "NO_GO", s1["branch"]
    else:
        step2 = step2_threshold_scan(val_sup, cal, base, ids, gt, floor,
                                     cfg["gates"]["sign_recall_floor_ratio"])
        step3 = step3_frontier_compare(step2, cfg, base)
        status = "GO" if step3["any_green"] else "NO_GO"
        reason = ("门槛召回 %.4f 下：%s；方向22封存前沿 FP=%s(32无牌帧)，"
                  "FP<=%d 且 mIoU损失<=%.3f 且严格优于前沿 -> %s"
                  % (floor,
                     "；".join("%s FP=%d(recall=%.4f,miou_drop=%.4f)" %
                               (n, a["blank_fp_pixels"], a["sign_recall"], a["miou_drop"])
                               for n, a in step2["arms"].items()),
                     step3["frontier_fp_pixels_32_blank_frames"],
                     step3["fp_gate"], step3["miou_tolerance"],
                     "至少一臂达标" if step3["any_green"] else "全部未达标"))

    result = {
        "direction": "24", "stage": "finalize_diagnosis",
        "status": status, "reason": reason,
        "step1": s1, "step2": step2, "step3": step3,
        "frozen_source_sha256": {
            "regions": K.sha256(os.path.join(d, "regions.json")),
            "calibration": K.sha256(os.path.join(d, "calibration.json")),
            "seal_s22": K.sha256(os.path.join(K.SEAL, "seal_s22_b1.json")),
        },
        "test_access": "forbidden",
        "note": "只读诊断，不重跑训练/干预、不改任何既有 decision；阈值来自 train 折拟合的冻结验证器。",
    }
    p = K.jdump(os.path.join(K.OUT, "d24", "finalize.json"), result)
    md = "\n".join([
        "# 方向24 定论诊断报告", "",
        "- 状态：**%s**" % status, "- 原因：%s" % reason, "",
        "## 步骤1 召回天花板", "",
        "- 全候选天花板=%.6f；supported 天花板=%.6f；门槛=%.6f" %
        (s1["ceiling_all_candidates"], s1["ceiling_supported_candidates"], floor),
        "- 分支：%s" % s1["branch"], "",
        "## 步骤2 门槛召回下的操作点", "",
    ])
    for n, a in step2.get("arms", {}).items():
        md += "\n- %s: 阈值=%.6f recall=%.6f blank FP=%d F2=%.6f global=%.6f miou_drop=%.6f\n" % (
            n, a["threshold_at_floor_recall"], a["sign_recall"], a["blank_fp_pixels"],
            a["F2"], a["global_miou"], a["miou_drop"])
    md += "\n## 步骤3 等召回前沿对比\n\n"
    if not step3.get("skipped"):
        for n, a in step3["arms"].items():
            md += "- %s: FP=%d vs 前沿=%d, 严格更优=%s, FP<=%d=%s, mIoU=%s -> %s\n" % (
                n, a["blank_fp_pixels"], a["frontier_fp_pixels"],
                a["strict_better_than_frontier"], step3["fp_gate"],
                a["fp_le_%d" % step3["fp_gate"]], a["miou_ok"],
                "GREEN" if a["green"] else "RED")
    K.md([os.path.join(K.OUT, "d24", "finalize.md"), md])
    K.log("判定：%s —— %s" % (status, reason))
    K.log("产物：%s" % p)


if __name__ == "__main__":
    main()
