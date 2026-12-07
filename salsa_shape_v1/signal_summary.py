# -*- coding: utf-8 -*-
"""玻尔第三步汇总判据：四组训练 + 零训练偏置 + 几何置换 → 情况 A/B/C。

排除 traffic-sign 的 mIoU 用两种口径交叉验证：
- exact：从 per_class_iou 的 16 个非 sign 存在类直接平均（shape 与 full 各自）；
- formula：玻尔近似式 (17*Δ_total - Δ_sign)/16。
"""
import json
import os

TARGET = 19  # traffic-sign


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def mean_excluding(per_class, exclude=TARGET):
    vals = [float(v) for c, v in per_class.items() if int(c) != exclude and v is not None]
    return sum(vals) / len(vals) if vals else None


def _four_group_metrics(val_report, abl, field):
    """四组模型（full/shape/full_pair/shape_ce）的同一字段，统一从全局混淆矩阵报告取。
    消融两组的报告嵌在 ablation_summary.json 的 *val_report 字段中。"""
    out = {
        "full": val_report["full"].get(field),
        "shape": val_report["shape"].get(field),
        "full_pair": None,
        "shape_ce": None,
    }
    if abl:
        if abl.get("full_pair_val_report"):
            out["full_pair"] = abl["full_pair_val_report"].get(field)
        if abl.get("shape_ce_val_report"):
            out["shape_ce"] = abl["shape_ce_val_report"].get(field)
    return out


def fp_fn_check(val_report):
    """核对目标类 TP/FP/FN 字段完整性（玻尔 todo 1）。"""
    out = {}
    for arm in ("full", "shape"):
        tpfp = val_report[arm]["tp_fp_fn"]
        out[arm] = {str(c): tpfp.get(str(c)) for c in (15, 16, 18, 19)}
    ok = all(v is not None for arm in out.values() for v in arm.values())
    return dict(ok=ok, values=out)


def decide(shape_miou, full_pair_miou, shape_ce_miou, perm_delta, excl_delta,
           geom_net_gate=0.005):
    """按玻尔情况 A/B/C 判读。返回 (case, reasons)。"""
    reasons = []
    close = 0.002  # val 口径下的"接近"容差
    geom_ok = (perm_delta is not None) and (perm_delta >= geom_net_gate)
    # 玻尔情况 C 必须同时满足：shape 明显超过两消融 且 正确几何明显优于置换。
    # 缺任一条都不能宣称三维形状，更不能进三种子。
    shape_beats_ablations = (
        full_pair_miou is not None and shape_ce_miou is not None and
        full_pair_miou < shape_miou - close and shape_ce_miou < shape_miou - close)

    case = None
    if full_pair_miou is not None and full_pair_miou >= shape_miou - close:
        case = "A"
        reasons.append(f"full_pair={full_pair_miou:.6f} 接近/超过 shape={shape_miou:.6f} → 双圈几何不必要")
    if (shape_ce_miou is not None and shape_ce_miou >= shape_miou - close
            and not geom_ok):
        if case is None:
            case = "B"
        reasons.append(f"shape_ce={shape_ce_miou:.6f} 接近 shape 且置换几何Δ={perm_delta}未达门槛 → 排序损失非必要，几何像类别残差")
    if case is None and shape_beats_ablations and geom_ok:
        case = "C"
        reasons.append("shape-pair 明显超过两消融，且正确几何显著优于置换 → 支持联合价值")
    if case is None:
        # shape 超过消融但几何不特异，或消融结果不完整 → 不可宣称三维形状
        case = "INCONCLUSIVE"
        reasons.append("shape 未同时满足『明显超过两消融』与『几何净优势达门槛』："
                       f"shape_beats_ablations={shape_beats_ablations}, geom_ok={geom_ok}；"
                       "不可宣称三维形状，不进三种子")
    reasons.append(f"几何净优势Δ={perm_delta}; 门槛 {geom_net_gate} → "
                   + ("满足" if geom_ok else "不满足，勿宣称三维形状机制"))
    reasons.append(f"排除 traffic-sign 后 Δ(exact)={excl_delta}")
    return case, reasons


def build(OUT):
    paths = dict(
        fit=os.path.join(OUT, "fit_pair_summary.json"),
        val=os.path.join(OUT, "val_report_s42.json"),
        bias=os.path.join(OUT, "bias_check.json"),
        perm=os.path.join(OUT, "perm_control.json"),
        ablate=os.path.join(OUT, "ablation_summary.json"),
    )
    missing = [k for k, p in paths.items() if not os.path.isfile(p)]
    if missing:
        return dict(error="MISSING artifacts", missing=missing)
    fit = load(paths["fit"])
    val = load(paths["val"])
    bias = load(paths["bias"])
    perm = load(paths["perm"])
    abl = load(paths["ablate"]) if os.path.isfile(paths["ablate"]) else None
    # 消融组若缺逐类报告，明确标注而不是把 None 当 0 参与判读
    abl_warn = []
    if abl:
        for tag in ("full_pair", "shape_ce"):
            if not abl.get(f"{tag}_val_report"):
                abl_warn.append(f"{tag}_val_report missing in ablation_summary.json")
    else:
        abl_warn.append("ablation_summary.json unreadable")

    full_miou = val["full"]["global_miou"]
    shape_miou = val["shape"]["global_miou"]
    delta = shape_miou - full_miou
    sign_full = val["full"]["per_class_iou"].get(str(TARGET))
    sign_shape = val["shape"]["per_class_iou"].get(str(TARGET))
    sign_delta = (sign_shape - sign_full) if (sign_full is not None and sign_shape is not None) else None

    excl_full = mean_excluding(val["full"]["per_class_iou"])
    excl_shape = mean_excluding(val["shape"]["per_class_iou"])
    excl_delta_exact = (excl_shape - excl_full) if (excl_full is not None and excl_shape is not None) else None
    excl_delta_formula = (17 * delta - sign_delta) / 16 if sign_delta is not None else None

    fp_check = fp_fn_check(val)
    best_bias = bias.get("best_bias_eval_global_miou")
    bias_gap = bias.get("gap_shape_minus_bias")
    perm_delta = perm.get("delta_correct_minus_permuted")

    case, reasons = decide(shape_miou,
                           (abl or {}).get("full_pair_best_val_miou"),
                           (abl or {}).get("shape_ce_best_val_miou"),
                           perm_delta, excl_delta_exact)

    result = dict(
        seed=fit.get("seed"), weather=fit.get("weather"),
        ablation_warnings=abl_warn,
        data_provenance=dict(
            excluded=["frame_cm_full_s42.json", "frame_cm_shape_s42.json"],
            note=("不读取 frame_cm_full_s42.json / frame_cm_shape_s42.json："
                  "旧文件的 frame_id 与内容错配。全局 mIoU/逐类 IoU/TP-FP-FN 来自 "
                  "val_report_s42.json 的全局混淆矩阵；排除 traffic-sign 的 mIoU 由该矩阵的"
                  " per_class_iou 计算；偏置检验的 shape/full 评价帧来自 bias_check.json 自洽前向。"
                  "逐帧/子集配对与 frame_miou 结论本次不采用旧 CM，需另用自洽逐帧结果重算。")),
        groups=dict(
            full=full_miou, shape=shape_miou, delta=delta,
            full_pair=(abl or {}).get("full_pair_best_val_miou"),
            shape_ce=(abl or {}).get("shape_ce_best_val_miou"),
            permuted=perm.get("global_miou_permuted_geometry"),
            perm_delta=perm_delta,
        ),
        bias_check=dict(best_eval_global_miou=best_bias,
                        sign_only=bias["bias_results"]["sign_only"]["eval_global_miou"],
                        four_target=bias["bias_results"]["four_target"]["eval_global_miou"],
                        shape_eval_same_frames=bias.get("shape_eval_global_miou"),
                        gap_shape_minus_bias=bias_gap,
                        leakage_disjoint=bias["leakage_check"]["disjoint"]),
        exclude_traffic_sign=dict(full=excl_full, shape=excl_shape,
                                  delta_exact=excl_delta_exact,
                                  delta_formula=excl_delta_formula),
        traffic_sign=dict(full_iou=sign_full, shape_iou=sign_shape, delta=sign_delta),
        per_class_iou_four_groups=_four_group_metrics(val, abl, "per_class_iou"),
        tp_fp_fn_four_groups=_four_group_metrics(val, abl, "tp_fp_fn"),
        fp_fn_check=fp_check,
        case=case, reasons=reasons,
        caveat="几何净优势+0.005 是内部研发门槛，不是统计显著性；置换成功率与交互作用见 perm_control.json。")
    return result


def main(OUT):
    res = build(OUT)
    path = os.path.join(OUT, "signal_summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if "error" not in res else 1
