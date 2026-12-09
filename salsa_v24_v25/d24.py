# -*- coding: utf-8 -*-
"""方向二十四：候选级误报验证器的单次前向部署化。

复用 V4 候选与冻结 V2b，不重跑任何跨束干预；supported/unsupported 全部候选参与。
阈值只用 train OOF 选定，val 一次性部署回退并按整数重算所有类。
"""
import os
import numpy as np

from common import (CFG, V4_CFG, V4_OUT, OUT, jload, jdump, sha256, savez_replace, frame_ids,
                    load_model, forward_frame, valid_cm, metrics_from_cms,
                    paired_stats, write_operating_points, frontier_totals,
                    recall_band)
import verifier as V

D24_OUT = os.path.join(OUT, "d24")
FEATURES = CFG["d24"]["features"]


def _imap_interventions():
    rows = jload(os.path.join(V4_OUT, "interventions.json"))["rows"]
    return {r["region_id"]: r for r in rows if r.get("status") == "ok"}


def build_features(device):
    """supported 复用 V4 Base 臂单边均值；unsupported 用原始单次前向区域像素 margin。"""
    regions = jload(os.path.join(V4_OUT, "regions.json"))["records"]
    imap = _imap_interventions()
    by_frame = {}
    for r in regions:
        by_frame.setdefault((r["split"], r["frame_id"]), []).append(r)
    model, _ = load_model(device)
    rows = []
    for (split, fid), recs in by_frame.items():
        ff = forward_frame(model, fid, device, split)
        lg = ff["logits"]
        mx_other = ff["other"].max(0)
        flat_mask = ff["mask"].ravel()
        l19 = lg[19].ravel()
        mo = mx_other.ravel()
        fb = ff["fallback"].ravel()
        for r in recs:
            it = imap.get(r["region_id"])
            if it is not None:
                oo = it.get("odd_deleted_orig_margin") or {}
                eo = it.get("even_deleted_orig_margin") or {}
                om, em = float(oo.get("mean", 0.0)), float(eo.get("mean", 0.0))
                mean_margin = (om + em) / 2.0
                max_margin = max(om, em)
            else:
                lin = np.asarray(r["region_lin"], dtype=np.int64)
                echo = flat_mask[lin] if len(lin) else np.zeros(0, dtype=bool)
                if echo.any():
                    mg = l19[lin][echo] - mo[lin][echo]
                    mean_margin, max_margin = float(mg.mean()), float(mg.max())
                else:
                    mean_margin = max_margin = 0.0
            rows.append({
                "region_id": r["region_id"], "frame_id": fid, "split": split,
                "seq": ff["seq"], "supported": it is not None,
                "tp_sign": int(r["tp_sign"]), "n_valid_sup": int(r["n_valid_sup"]),
                "fp_sign": int(r["fp_sign"]),
                "weight": float(max(int(r["tp_sign"]), 0) +
                                max(int(r["n_valid_sup"]) - int(r["tp_sign"]), 0)),
                "margin_mean": float(mean_margin), "margin_max": float(max_margin),
                "log_area": float(r["log_area"]), "dist_median": float(r["dist_median"]),
                "n_rings": int(r["n_rings"]), "row_span": int(r["row_span"]),
                "col_span": int(r["col_span"]),
                "region_lin": r["region_lin"],
            })
    jdump(os.path.join(D24_OUT, "features.json"), {
        "part": "D24 candidate features (single-forward)",
        "n": len(rows),
        "supported": sum(1 for r in rows if r["supported"]),
        "unsupported": sum(1 for r in rows if not r["supported"]),
        "feature_note": "supported 用 V4 Base 臂奇偶单边均值/较大值；unsupported 无双侧支撑，用区域原始有效回波像素 margin 的均值/最大值",
        "rows": rows,
    })
    return rows


def _supported_v4_rows(rows, imap):
    out = []
    for r in rows:
        it = imap.get(r["region_id"])
        if it is None:
            continue
        oo = it.get("odd_deleted_orig_margin") or {}
        eo = it.get("even_deleted_orig_margin") or {}
        oa = it.get("odd_deleted_interv_margin") or {}
        ea = it.get("even_deleted_interv_margin") or {}
        ro = it.get("odd_deleted_random_margin") or {}
        re_ = it.get("even_deleted_random_margin") or {}
        do = float(oa.get("mean", 0.0) - oo.get("mean", 0.0))
        de = float(ea.get("mean", 0.0) - eo.get("mean", 0.0))
        rnd_o = float(ro.get("mean", 0.0) - oo.get("mean", 0.0))
        rnd_e = float(re_.get("mean", 0.0) - eo.get("mean", 0.0))
        q = dict(r)
        q["beam_delta_mean"] = (do + de) / 2.0
        q["beam_delta_min"] = min(do, de)
        q["beam_absdiff"] = abs(do - de)
        q["rnd_delta_mean"] = (rnd_o + rnd_e) / 2.0
        q["rnd_delta_min"] = min(rnd_o, rnd_e)
        q["rnd_absdiff"] = abs(rnd_o - rnd_e)
        out.append(q)
    return out


def fit_calibrate(rows):
    train = [r for r in rows if r["split"] == "train" and r["n_valid_sup"] > 0]
    val_all = [r for r in rows if r["split"] == "val"]
    px = np.asarray([float(r["tp_sign"]) for r in train], dtype=np.float64)
    oof = V.group_oof(train, "Base")  # V.FEATURES['Base'] 与 FEATURES 同口径
    thr = V.threshold_for_recall(oof, px, CFG["gates"]["recall_floor_ratio"])
    finite = np.isfinite(oof) & (px > 0)
    achieved = float(px[finite & (oof >= thr)].sum() / px[finite].sum()) if thr is not None else None
    val_scores = V.fit_full_predict(train, "Base", val_all)
    score_map = {r["region_id"]: float(s) for r, s in zip(val_all, val_scores)}
    jdump(os.path.join(D24_OUT, "calibration.json"), {
        "part": "D24 verifier calibration", "n_fit_rows": len(train),
        "features": FEATURES, "threshold": thr,
        "candidate_tp_recall_oof": achieved,
        "oof_nonfinite": int((~np.isfinite(oof)).sum()),
        "note": "阈值只用 train OOF 的候选内 sign TP 像素保留>=95%选取；val 只评一次",
        "test_access": "forbidden",
    })
    return thr, score_map


def _rollback_cms(rows, score_maps, device, ids, thr):
    """一次 val 前向，同时算 D24 / V4 Base / V4 Beam 三个部署点。"""
    by_frame = {}
    for r in rows:
        by_frame.setdefault(r["frame_id"], []).append(r)
    model, _ = load_model(device)
    imap = _imap_interventions()
    v4cal = jload(os.path.join(V4_OUT, "calibration.json"))["thresholds"]
    s_d24, s_base, s_beam = score_maps
    cms = {"d24": [], "v4_base": [], "v4_beam": []}
    for fid in ids:
        ff = forward_frame(model, fid, device, "val")
        base_pred = ff["pred"]
        fb = ff["fallback"].ravel()
        variants = {k: base_pred.copy() for k in cms}
        for r in by_frame.get(fid, []):
            lin = np.asarray(r["region_lin"], dtype=np.int64)
            rid = r["region_id"]
            if rid in s_d24 and s_d24[rid] < thr:
                variants["d24"].ravel()[lin] = fb[lin]
            if r["supported"] and rid in s_base and s_base[rid] < v4cal["Base"]:
                variants["v4_base"].ravel()[lin] = fb[lin]
            if r["supported"] and rid in s_beam and s_beam[rid] < v4cal["Beam"]:
                variants["v4_beam"].ravel()[lin] = fb[lin]
        for k in cms:
            cms[k].append(valid_cm(variants[k], ff["y"], ff["mask"]))
    return {k: np.stack(v) for k, v in cms.items()}


def run(device="cuda"):
    rows = build_features(device)
    thr, score_map = fit_calibrate(rows)

    imap = _imap_interventions()
    sup_rows = _supported_v4_rows(rows, imap)
    sup_train = [r for r in sup_rows if r["split"] == "train" and r["n_valid_sup"] > 0]
    sup_val = [r for r in sup_rows if r["split"] == "val"]
    s_base = V.fit_full_predict(sup_train, "Base", sup_val)
    s_beam = V.fit_full_predict(sup_train, "Beam", sup_val)
    score_maps = (score_map,
                  {r["region_id"]: float(s) for r, s in zip(sup_val, s_base)},
                  {r["region_id"]: float(s) for r, s in zip(sup_val, s_beam)})

    z = np.load(os.path.join(V4_OUT, "val_cm.npz"))
    ids = [str(x) for x in z["ids"].tolist()]
    seqs = [str(x) for x in z["seq"].tolist()]
    base_cms = z["cm"]
    assert ids == [str(x) for x in frame_ids("val")], "val frame order mismatch"
    cms = _rollback_cms(rows, score_maps, device, ids, thr)

    metrics = {k: metrics_from_cms(v) for k, v in cms.items()}
    stats = paired_stats(cms["d24"], base_cms, seqs)
    savez_replace(os.path.join(D24_OUT, "val_cm.npz"), cm=cms["d24"], ids=np.asarray(ids), seq=np.asarray(seqs))
    jdump(os.path.join(D24_OUT, "paired_stats.json"), stats)
    jdump(os.path.join(D24_OUT, "v4_arms.json"), {"d24": metrics["d24"], "v4_base": metrics["v4_base"], "v4_beam": metrics["v4_beam"]})

    # coverage.csv：supported/unsupported FP 构成
    cov_rows = []
    for split in ("train", "val"):
        sub = [r for r in rows if r["split"] == split]
        for sup in (True, False):
            s = [r for r in sub if r["supported"] == sup]
            cov_rows.append({"split": split, "support": "supported" if sup else "unsupported",
                             "n_candidates": len(s), "fp_sign_pixels": sum(r["fp_sign"] for r in s),
                             "tp_sign_pixels": sum(r["tp_sign"] for r in s)})
    cov_path = os.path.join(D24_OUT, "coverage.csv")
    os.makedirs(D24_OUT, exist_ok=True)
    import csv
    with open(cov_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "support", "n_candidates", "fp_sign_pixels", "tp_sign_pixels"])
        w.writeheader()
        w.writerows(cov_rows)

    base = jload(os.path.join(V4_OUT, "val_report.json"))["baseline"]
    cand = metrics["d24"]
    rec = cand["sign_recall"]["recall"]
    fp = int(cand["blank_sign_fp"]["fp_pixels"])
    band = recall_band(rec, base["sign_recall"]["recall"])
    front = frontier_totals()
    covered = [] if band is None else [v for v in front[band]["frontier_fp_total"].values() if v is not None]
    ops = [
        {"arm": "raw_argmax", "point": "恒接受", "threshold": "", "val_recall": base["sign_recall"]["recall"],
         "blank_fp_total": base["blank_sign_fp"]["fp_pixels"], "blank_fp_mean": base["blank_sign_fp"]["fp_per_absent_frame"],
         "frames_with_fp": base["blank_sign_fp"]["frames_with_fp"], "F2": base["F2"], "global": base["global"],
         "truck_iou": base["truck_iou"], "test_access": "forbidden"},
        {"arm": "D24_verifier", "point": "0.95x recall threshold", "threshold": thr, "val_recall": rec,
         "blank_fp_total": fp, "blank_fp_mean": cand["blank_sign_fp"]["fp_per_absent_frame"],
         "frames_with_fp": cand["blank_sign_fp"]["frames_with_fp"], "F2": cand["F2"], "global": cand["global"],
         "truck_iou": cand["truck_iou"], "test_access": "forbidden"},
    ]
    for arm in ("v4_base", "v4_beam"):
        m = metrics[arm]
        ops.append({"arm": arm, "point": "V4 frozen threshold recompute", "threshold": "from V4 calibration",
                    "val_recall": m["sign_recall"]["recall"], "blank_fp_total": m["blank_sign_fp"]["fp_pixels"],
                    "blank_fp_mean": m["blank_sign_fp"]["fp_per_absent_frame"],
                    "frames_with_fp": m["blank_sign_fp"]["frames_with_fp"], "F2": m["F2"], "global": m["global"],
                    "truck_iou": m["truck_iou"], "test_access": "forbidden"})
    write_operating_points(os.path.join(D24_OUT, "operating_points.csv"), ops)

    gates = {
        "sign_recall_ge_95pct_v2b": bool(rec >= CFG["gates"]["recall_floor_ratio"] * base["sign_recall"]["recall"]),
        "blank_fp_le_150": bool(fp <= CFG["gates"]["blank_fp_pixels_max"]),
        "global_drop_le_0.005": bool(cand["global"] >= base["global"] - CFG["gates"]["miou_drop_tolerance"]),
        "f2_drop_le_0.005": bool(cand["F2"] >= base["F2"] - CFG["gates"]["miou_drop_tolerance"]),
        "strictly_better_than_frontier": bool(covered and fp < min(covered) and fp < base["blank_sign_fp"]["fp_pixels"]),
        "zero_intervention_not_worse_than_v4_beam": bool(fp <= metrics["v4_beam"]["blank_sign_fp"]["fp_pixels"]),
    }
    if band is None or not covered:
        status, reason = "INCONCLUSIVE", "召回带不足或方向22前沿未覆盖，无法等召回比较"
    elif all(gates.values()):
        status, reason = "GO", "全部预注册硬门通过"
    else:
        status = "NO_GO"
        reason = "首个失败门: " + next(k for k, v in gates.items() if not v)
    decision = {"part": "方向24 decision", "status": status, "reason": reason,
                "recall_band": band, "frontier": front, "gates": gates,
                "metrics": cand, "threshold": thr, "test_access": "forbidden",
                "code_sha256": {f: sha256(os.path.join(os.path.dirname(__file__), f))
                                for f in ("common.py", "d24.py", "config.json")}}
    jdump(os.path.join(D24_OUT, "decision.md"), decision)
    print({"direction": 24, "status": status, "recall": rec, "blank_fp": fp, "threshold": thr})
    return decision
