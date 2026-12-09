# -*- coding: utf-8 -*-
"""方向二十五：帧级类别存在性条件先验的缺席类误报门控。

只用冻结 V2b 单次前向帧级统计；19 类 present/absent 分类器按序列 GroupKFold；
logit 偏置臂与抑制臂的强度/阈值只用 train OOF 标定，val 一次性评估。
"""
import os
import numpy as np

from common import (CFG, V4_CFG, V4_OUT, OUT, jload, jdump, sha256, savez_replace, frame_ids,
                    load_model, forward_frame, valid_cm, metrics_from_cms,
                    paired_stats, write_operating_points, frontier_totals,
                    recall_band, group_oof_lr, fit_predict_lr, auprc,
                    global_bias_fallback)
import regions as R

D25_OUT = os.path.join(OUT, "d25")
CLASSES = list(range(1, 20))
COUNT_KEYS = [f"cnt_{c}" for c in CLASSES]
MARGIN_KEYS = [f"margin_mean_{c}" for c in CLASSES] + [f"margin_max_{c}" for c in CLASSES]
GEO_KEYS = ["n_echo", "cand_count"] + [f"dist_q{int(q*100)}" for q in CFG["d25"]["distance_quantiles"]] + [f"int_q{int(q*100)}" for q in CFG["d25"]["intensity_quantiles"]]
FEATURE_KEYS = COUNT_KEYS + MARGIN_KEYS + GEO_KEYS


def build_frame_features(device):
    model, _ = load_model(device)
    rows = []
    for split in ("train", "val"):
        for fid in frame_ids(split):
            ff = forward_frame(model, fid, device, split)
            lg, pred, mask, x = ff["logits"], ff["pred"], ff["mask"], ff["x"]
            top2 = np.partition(lg, -2, axis=0)[-2]
            seed = (pred == V4_CFG["sign_class"]) & mask
            _, n_cand = R.label_regions(seed)
            row = {"frame_id": fid, "split": split, "seq": ff["seq"],
                   "n_echo": int(mask.sum()), "cand_count": int(n_cand)}
            for q in CFG["d25"]["distance_quantiles"]:
                row[f"dist_q{int(q*100)}"] = float(np.quantile(x[0][mask], q)) if mask.any() else 0.0
            for q in CFG["d25"]["intensity_quantiles"]:
                row[f"int_q{int(q*100)}"] = float(np.quantile(x[1][mask], q)) if mask.any() else 0.0
            for c in CLASSES:
                sel = mask & (pred == c)
                row[f"cnt_{c}"] = int(sel.sum())
                if sel.any():
                    mg = lg[c][sel] - top2[sel]
                    row[f"margin_mean_{c}"] = float(mg.mean())
                    row[f"margin_max_{c}"] = float(mg.max())
                else:
                    row[f"margin_mean_{c}"] = 0.0
                    row[f"margin_max_{c}"] = 0.0
                row[f"y_{c}"] = int(bool((ff["y"] == c).any()))
                row[f"gtpx_{c}"] = int(((ff["y"] == c) & mask).sum())
            rows.append(row)
    jdump(os.path.join(D25_OUT, "frame_features.json"), {
        "part": "D25 frame-level single-forward features",
        "n": len(rows), "feature_keys": FEATURE_KEYS, "rows": rows,
        "note": "y_*/gtpx_* 仅作标签与可行性统计，不进入分类器特征",
    })
    return rows


def feasibility(rows):
    train = [r for r in rows if r["split"] == "train"]
    out = {"part": "D25 feasibility", "n_frames": len(train), "min_support_frames": CFG["d25"]["min_support_frames"], "classes": {}}
    insufficient = []
    for c in CLASSES:
        npos = sum(int(r[f"y_{c}"]) for r in train)
        gtpx = sum(int(r[f"gtpx_{c}"]) for r in train)
        ok = npos >= CFG["d25"]["min_support_frames"]
        if not ok:
            insufficient.append(c)
        out["classes"][str(c)] = {"present_frames": npos, "gt_pixels": gtpx, "supported": ok}
    out["insufficient_classes"] = insufficient
    out["gateable_support_count"] = len(CLASSES) - len(insufficient)
    out["focus"] = {str(c): out["classes"][str(c)] for c in (19, 18, 16)}
    jdump(os.path.join(D25_OUT, "feasibility.json"), out)
    return out


def presence_oof(rows, feas):
    train = [r for r in rows if r["split"] == "train"]
    out = {"part": "D25 presence OOF", "classes": {}}
    for c in CLASSES:
        if not feas["classes"][str(c)]["supported"]:
            out["classes"][str(c)] = {"status": "insufficient_support", "oof": []}
            continue
        label = f"y_{c}"
        scores = group_oof_lr(train, FEATURE_KEYS, label)
        y = [int(r[label]) for r in train]
        prevalence = float(np.mean(y))
        ap = auprc(y, scores)
        gateable = ap is not None and ap >= prevalence + CFG["d25"]["auprc_margin"]
        out["classes"][str(c)] = {
            "status": "gateable" if gateable else "not_gateable",
            "prevalence": prevalence, "auprc": ap,
            "auprc_margin": CFG["d25"]["auprc_margin"],
            "oof": [{"frame_id": r["frame_id"], "seq": r["seq"],
                     "y": int(r[label]), "score": (float(s) if np.isfinite(s) else None)}
                    for r, s in zip(train, scores)],
        }
    jdump(os.path.join(D25_OUT, "presence_oof.json"), out)
    return out


def _gateable_classes(oof):
    return [c for c in CLASSES if oof["classes"][str(c)]["status"] == "gateable"]


def _score_maps(oof, split):
    maps = {}
    for c in CLASSES:
        info = oof["classes"][str(c)]
        if info["status"] != "gateable":
            continue
        maps[c] = {str(x["frame_id"]): x["score"] for x in info["oof"]
                   if x["score"] is not None and (split != "val" or True)}
    return maps


def is_absent(score, p):
    """分类器分数为 P(present)；缺席判据为 P(absent)>=p。"""
    return score is not None and float(score) <= 1.0 - float(p)


def _apply_bias(lg, pred, absent, bias, fallback=(), fallback_bias=0.0):
    out = lg.copy()
    for c in absent:
        out[c] += float(bias)
    # 支持不足/不可门控类按方向22封存的全局偏置退回，不做帧级条件化。
    for c in fallback:
        out[c] += float(fallback_bias)
    return out.argmax(0).astype(np.int64)


def _apply_suppress(lg, pred, absent, fallback=(), fallback_bias=0.0):
    # 支持不足/不可门控类同样先退回方向22全局偏置，保证两臂口径一致。
    work = lg.copy()
    for c in fallback:
        work[c] += float(fallback_bias)
    base_pred = work.argmax(0).astype(np.int64)
    if not absent:
        return base_pred
    allowed = [0] + [c for c in CLASSES if c not in absent]
    arr = np.asarray(allowed, dtype=np.int64)
    mapped = arr[work[allowed].argmax(0)].astype(np.int64)
    out = base_pred.copy()
    for c in absent:
        out[base_pred == c] = mapped[base_pred == c]
    return out


def calibrate(rows, oof, device):
    """train OOF 网格：在保各类召回>=95%下最小化所有类的配对 FP 总和。"""
    gateable = _gateable_classes(oof)
    if not gateable:
        jdump(os.path.join(D25_OUT, "calibration.json"), {"status": "NO_GATEABLE_CLASS", "test_access": "forbidden"})
        return {"status": "NO_GATEABLE_CLASS"}
    smaps = _score_maps(oof, "train")
    fallback_classes = [c for c in CLASSES if c not in gateable]
    gfb = global_bias_fallback()
    combos = []
    for p in CFG["d25"]["prob_grid"]:
        combos.append({"arm": "suppress", "prob": p, "bias": None, "key": f"suppress|{p}"})
        for b in CFG["d25"]["bias_grid"]:
            combos.append({"arm": "bias", "prob": p, "bias": b, "key": f"bias|{p}|{b}"})
    tot = {x["key"]: np.zeros((20, 20), dtype=np.float64) for x in combos}
    baseline = np.zeros((20, 20), dtype=np.float64)
    model, _ = load_model(device)
    for fid in frame_ids("train"):
        ff = forward_frame(model, fid, device, "train")
        baseline += valid_cm(ff["pred"], ff["y"], ff["mask"])
        absent_by_p = {}
        for p in CFG["d25"]["prob_grid"]:
            # 分类器输出 P(present)；缺席判据为 1-P(present) >= p，即 P(present) <= 1-p。
            absent_by_p[p] = [c for c in gateable if is_absent(smaps[c].get(fid), p)]
        for combo in combos:
            absent = absent_by_p[combo["prob"]]
            if combo["arm"] == "bias":
                pred2 = _apply_bias(ff["logits"], ff["pred"], absent, combo["bias"],
                                    fallback_classes, gfb)
            else:
                pred2 = _apply_suppress(ff["logits"], ff["pred"], absent,
                                        fallback_classes, gfb)
            tot[combo["key"]] += valid_cm(pred2, ff["y"], ff["mask"])
    base_recall = {}
    for c in CLASSES:
        den = baseline[:, c].sum()
        base_recall[c] = float(baseline[c, c] / den) if den > 0 else 0.0

    def objective(cm):
        return float(sum(cm[c, :].sum() - cm[c, c] for c in gateable))

    best = {}
    detail = []
    for combo in combos:
        cm = tot[combo["key"]]
        ok = True
        recs = {}
        for c in CLASSES:
            den = cm[:, c].sum()
            r = float(cm[c, c] / den) if den > 0 else 0.0
            recs[str(c)] = r
            if base_recall[c] > 0 and r < 0.95 * base_recall[c] - 1e-9:
                ok = False
        detail.append({"combo": combo, "recall_ok": ok, "objective": objective(cm),
                       "class_recall": recs, "fp_sign_blank": int(cm[19, :].sum() - cm[19, 19])})
        if ok:
            cur = best.get(combo["arm"])
            if cur is None or objective(cm) < cur["objective"]:
                best[combo["arm"]] = {"combo": combo, "objective": objective(cm),
                                      "class_recall": recs}
    out = {"part": "D25 calibration", "gateable_classes": gateable,
           "fallback_classes": fallback_classes, "global_bias_fallback": gfb,
           "base_recall": {str(k): v for k, v in base_recall.items()},
           "best_by_arm": best, "search_detail": detail,
           "note": "只用 train OOF 标定；val 不参与选参数；预测出席类不做增强",
           "test_access": "forbidden"}
    jdump(os.path.join(D25_OUT, "calibration.json"), out)
    return out


def evaluate_val(rows, oof, cal, device):
    gateable = cal.get("gateable_classes", [])
    fallback_classes = [c for c in CLASSES if c not in gateable]
    gfb = global_bias_fallback()
    best_by_arm = cal.get("best_by_arm", {})
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    val_scores = {}
    for c in gateable:
        s = fit_predict_lr(train, val, FEATURE_KEYS, f"y_{c}")
        val_scores[c] = {r["frame_id"]: float(x) for r, x in zip(val, s)}
    z = np.load(os.path.join(V4_OUT, "val_cm.npz"))
    ids = [str(x) for x in z["ids"].tolist()]
    seqs = [str(x) for x in z["seq"].tolist()]
    base_cms = z["cm"]
    assert ids == [str(x) for x in frame_ids("val")], "val frame order mismatch"
    model, _ = load_model(device)

    def run_arm(arm):
        if arm not in best_by_arm:
            return None
        combo = best_by_arm[arm]["combo"]
        p, b = combo["prob"], combo["bias"]
        cms = []
        for fid in ids:
            ff = forward_frame(model, fid, device, "val")
            absent = [c for c in gateable if is_absent(val_scores[c].get(fid), p)]
            if arm == "bias":
                pred2 = _apply_bias(ff["logits"], ff["pred"], absent, b,
                                    fallback_classes, gfb)
            else:
                pred2 = _apply_suppress(ff["logits"], ff["pred"], absent,
                                        fallback_classes, gfb)
            cms.append(valid_cm(pred2, ff["y"], ff["mask"]))
        return np.stack(cms)

    cms = {arm: run_arm(arm) for arm in ("bias", "suppress")}
    cms = {k: v for k, v in cms.items() if v is not None}
    if not cms:
        jdump(os.path.join(D25_OUT, "decision.md"), {"part": "方向25 decision", "status": "INCONCLUSIVE",
              "reason": "无可门控类别或两臂均未标定", "test_access": "forbidden"})
        return {"status": "INCONCLUSIVE"}
    metrics = {k: metrics_from_cms(v) for k, v in cms.items()}
    stats = {k: paired_stats(v, base_cms, seqs) for k, v in cms.items()}
    jdump(os.path.join(D25_OUT, "val_metrics.json"), metrics)
    jdump(os.path.join(D25_OUT, "paired_stats.json"), stats)

    base = jload(os.path.join(V4_OUT, "val_report.json"))["baseline"]
    front = frontier_totals()
    ops = [{"arm": "raw_argmax", "point": "恒接受", "threshold": "",
            "val_recall": base["sign_recall"]["recall"], "blank_fp_total": base["blank_sign_fp"]["fp_pixels"],
            "blank_fp_mean": base["blank_sign_fp"]["fp_per_absent_frame"],
            "frames_with_fp": base["blank_sign_fp"]["frames_with_fp"], "F2": base["F2"],
            "global": base["global"], "truck_iou": base["truck_iou"], "test_access": "forbidden"}]
    gates_all = {}
    for arm, m in metrics.items():
        rec = m["sign_recall"]["recall"]
        fp = int(m["blank_sign_fp"]["fp_pixels"])
        band = recall_band(rec, base["sign_recall"]["recall"])
        covered = [] if band is None else [v for v in front[band]["frontier_fp_total"].values() if v is not None]
        all_recall_ok = True
        for c in CLASSES:
            den = base_cms[:, :, c].sum()
            br = float(base_cms[:, c, c].sum() / den) if den > 0 else 0.0
            den2 = cms[arm][:, :, c].sum()
            cr = float(cms[arm][:, c, c].sum() / den2) if den2 > 0 else 0.0
            if br > 0 and cr < CFG["gates"]["recall_floor_ratio"] * br - 1e-9:
                all_recall_ok = False
        g = {
            "all_class_recall_ge_95pct_v2b": bool(all_recall_ok),
            "sign_recall_ge_95pct_v2b": bool(rec >= CFG["gates"]["recall_floor_ratio"] * base["sign_recall"]["recall"]),
            "blank_fp_le_150": bool(fp <= CFG["gates"]["blank_fp_pixels_max"]),
            "global_drop_le_0.005": bool(m["global"] >= base["global"] - CFG["gates"]["miou_drop_tolerance"]),
            "f2_drop_le_0.005": bool(m["F2"] >= base["F2"] - CFG["gates"]["miou_drop_tolerance"]),
            "strictly_better_than_frontier": bool(covered and fp < min(covered) and fp < base["blank_sign_fp"]["fp_pixels"]),
        }
        gates_all[arm] = {"gates": g, "recall_band": band, "covered_frontier": covered,
                          "objective_train": float(best_by_arm[arm]["objective"])}
        ops.append({"arm": f"D25_{arm}", "point": "frozen train-OOF combo",
                    "threshold": best_by_arm[arm]["combo"], "val_recall": rec,
                    "blank_fp_total": fp, "blank_fp_mean": m["blank_sign_fp"]["fp_per_absent_frame"],
                    "frames_with_fp": m["blank_sign_fp"]["frames_with_fp"], "F2": m["F2"],
                    "global": m["global"], "truck_iou": m["truck_iou"], "test_access": "forbidden"})
    write_operating_points(os.path.join(D25_OUT, "operating_points.csv"), ops)

    # 按 train OOF 目标选中主臂，val 只做预指定双臂报告，不事后挑臂。
    primary = min(gates_all, key=lambda a: gates_all[a]["objective_train"])
    pass_arms = [a for a, x in gates_all.items() if all(x["gates"].values())]
    incomparable = [a for a, x in gates_all.items()
                    if x["recall_band"] is None or not x["covered_frontier"]]
    if pass_arms:
        status = "GO"
        reason = f"预指定臂 {pass_arms[0]} 全部硬门通过"
    elif len(incomparable) == len(gates_all):
        status, reason = "INCONCLUSIVE", "所有预指定臂召回带不足或前沿未覆盖，无法等召回比较"
    else:
        status = "NO_GO"
        comparable = [a for a in gates_all if a not in incomparable]
        focus = primary if primary in comparable else comparable[0]
        failed = next(k for k, v in gates_all[focus]["gates"].items() if not v)
        reason = f"可比臂均未过；主臂({focus})首个失败门: {failed}"
    savez_replace(os.path.join(D25_OUT, "val_cm.npz"), cm=cms[primary],
                  ids=np.asarray(ids), seq=np.asarray(seqs))
    decision = {"part": "方向25 decision", "status": status, "reason": reason,
                "primary_arm_by_train_objective": primary, "per_arm": gates_all,
                "metrics": metrics, "frontier": front,
                "test_access": "forbidden",
                "code_sha256": {f: sha256(os.path.join(os.path.dirname(__file__), f))
                                for f in ("common.py", "d25.py", "config.json")}}
    jdump(os.path.join(D25_OUT, "decision.md"), decision)
    print({"direction": 25, "status": status, "arms": list(cms.keys())})
    return decision


def run(device="cuda"):
    rows = build_frame_features(device)
    feas = feasibility(rows)
    oof = presence_oof(rows, feas)
    cal = calibrate(rows, oof, device)
    return evaluate_val(rows, oof, cal, device)
