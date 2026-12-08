# -*- coding: utf-8 -*-
"""V3-B1 seed42 先导汇总与严格判据（只读产物，不训练、不碰 test）。"""
import os
import sys
import json
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
B1ROOT = os.path.join(OUT, "v3_b1_s42")
V3 = os.path.join(OUT, "v3_pilot_s42")
NC = 20
BOOT_SEED = 20261207

from final_test_v2b import sha256, split_path
from v3_b1_loss import jdump
from v3_compare import boot_ci

ARMS = ("full_v2", "full_lovasz_v2b", "full_lovasz_all_s42",
        "undiluted_maxp", "denom_only", "volume_only", "B1_full")


def cm_path(arm, seed=42):
    if arm == "full_lovasz_v2b":
        return os.path.join(OUT, f"v2b_seed{seed}", f"val_cm_full_lovasz_v2b_s{seed}.npz")
    if arm == "full_lovasz_all_s42":
        return os.path.join(V3, "val_cm_full_lovasz_all_s42.npz")
    if arm in ("undiluted_maxp", "denom_only", "volume_only", "B1_full"):
        return os.path.join(B1ROOT, f"val_cm_{arm}_s{seed}.npz")
    return os.path.join(OUT, f"val_cm_{arm}_s{seed}.npz")


def load_cm(arm, seed=42):
    p = cm_path(arm, seed)
    if not os.path.isfile(p):
        raise FileNotFoundError(p)
    with np.load(p) as z:
        cm = z["cm"].astype(np.float64)
        cm[..., 0] = 0.0
        d = dict(cm=cm, ids=np.asarray(z["ids"]), seq=np.asarray(z["seq"]),
                 sha=sha256(p))
        if "pred0_valid" in z.files and "valid_total" in z.files:
            vt = int(z["valid_total"])
            d["pred0_frac"] = (int(z["pred0_valid"]) / vt) if vt else None
        else:
            d["pred0_frac"] = None
        return d


def f2_frame(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    un = cm.sum(-1) + cm.sum(-2) - tp
    h, d = tp[..., 1:], un[..., 1:]
    pr = d > 0
    o = np.divide(h, d, out=np.zeros_like(h), where=pr)
    return np.where(pr.sum(-1) > 0, o.sum(-1) / np.maximum(pr.sum(-1), 1), np.nan)


def class_stats(cm, c):
    cs = cm.sum(0)
    tp = float(cs[c, c]); pred = float(cs[c, :].sum()); gt = float(cs[:, c].sum())
    fp = pred - tp; fn = gt - tp; un = pred + gt - tp
    gt_frame = cm.sum(1)[:, c]
    pos = gt_frame > 0
    rec = float(cm[pos, c, c].sum() / gt_frame[pos].sum()) if pos.any() and gt_frame[pos].sum() > 0 else None
    return dict(iou=float(tp / un) if un > 0 else None, tp=int(tp), fp=int(fp), fn=int(fn),
                support=int(gt), pred_count=int(pred), recall_pos=rec,
                no_positive=bool(gt == 0))


def metrics(d):
    cm = d["cm"]
    F = f2_frame(cm)
    cs = cm.sum(0)
    gtp = np.diag(cs); gun = cs.sum(0) + cs.sum(1) - gtp
    ok = gun > 0; ok[0] = False
    gm = float(np.mean(gtp[ok] / gun[ok])) if ok.any() else 0.0
    ex = [c for c in range(1, NC) if c != 19 and gun[c] > 0]
    excl = float(np.mean([gtp[c] / gun[c] for c in ex])) if ex else 0.0
    gt19 = cm.sum(1)[:, 19]
    absent = gt19 == 0
    fp19 = cm[absent, 19].sum(1) - cm[absent, 19, 19]
    gt16 = cm.sum(1)[:, 16]
    abs16 = gt16 == 0
    fp16 = cm[abs16, 16].sum(1) - cm[abs16, 16, 16]
    return dict(F2_mean=float(np.nanmean(F)), F_arr=F, global_miou=gm, excl_sign=excl,
                truck=class_stats(cm, 4), sign=class_stats(cm, 19),
                sign_absent_frames=int(absent.sum()),
                sign_fp_px=float(fp19.sum()), sign_trigger_frames=int((fp19 > 0).sum()),
                trunk_absent_frames=int(abs16.sum()),
                trunk_fp_px=float(fp16.sum()), trunk_trigger_frames=int((fp16 > 0).sum()),
                pred0_frac=d["pred0_frac"], cm_sha256=d["sha"])


def evaluate_strict(cand, ref, v2b, defence):
    """seed42 主候选七项硬门槛；任一失败即 NO_GO，不放宽/不排除/不四舍五入。"""
    checks = {
        "delta_F_ge_0.030": bool(cand["delta_F2"] >= 0.030),
        "truck_iou_ge_ce": bool((cand["truck"]["iou"] or 0) >= (ref["truck"]["iou"] or 0)),
        "sign_fp_le_150": bool(cand["sign_fp_px"] <= 150),
        "pred0_frac_le_1e-4": bool(cand["pred0_frac"] is not None and cand["pred0_frac"] <= 1e-4),
        "sign_recall_ge_95pct_v2b": bool(
            cand["sign"]["recall_pos"] is not None and
            cand["sign"]["recall_pos"] >= 0.95 * v2b["sign"]["recall_pos"]),
        "sign_iou_and_recall_gt_ce": bool(
            cand["sign"]["iou"] is not None and ref["sign"]["iou"] is not None and
            cand["sign"]["recall_pos"] is not None and ref["sign"]["recall_pos"] is not None and
            cand["sign"]["iou"] > ref["sign"]["iou"] and
            cand["sign"]["recall_pos"] > ref["sign"]["recall_pos"]),
        "simple_control_frontier": bool(defence.get("pass_simple_control", False)),
    }
    return dict(checks=checks, all_pass=bool(all(checks.values())),
                thresholds=dict(delta_F=0.030, sign_fp=150, pred0_frac=1e-4,
                                sign_recall_floor=0.95 * v2b["sign"]["recall_pos"],
                                ce_truck_iou=ref["truck"]["iou"],
                                ce_sign_iou=ref["sign"]["iou"],
                                ce_sign_recall=ref["sign"]["recall_pos"]))


def per_sequence(data, ids, seq):
    keys = sorted(set(str(x) for x in seq))
    out = {}
    for k in keys:
        idx = np.asarray([i for i, s in enumerate(seq) if str(s) == k])
        row = dict(n_frames=int(len(idx)))
        for arm, d in data.items():
            F = d["F_arr"][idx]
            row[arm] = dict(F2=float(np.nanmean(F)))
        out[k] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    data = {}
    for arm in ARMS:
        try:
            data[arm] = load_cm(arm, a.seed)
        except FileNotFoundError:
            continue
    if "full_v2" not in data or "full_lovasz_v2b" not in data:
        raise RuntimeError("[ABORT] missing CE or V2b reference CM")
    ids0 = data["full_v2"]["ids"]; seq0 = data["full_v2"]["seq"]
    gt0 = data["full_v2"]["cm"].sum(1)[:, 1:]
    for arm, d in data.items():
        if not (np.array_equal(ids0, d["ids"]) and np.array_equal(seq0, d["seq"])):
            raise RuntimeError(f"[ABORT] ids/seq misaligned: {arm}")
        if not np.array_equal(gt0, d["cm"].sum(1)[:, 1:]):
            raise RuntimeError(f"[ABORT] GT support misaligned: {arm}")

    M = {arm: metrics(d) for arm, d in data.items()}
    ref = M["full_v2"]; v2b = M["full_lovasz_v2b"]
    deltas = {}
    for arm in ARMS:
        if arm not in M:
            continue
        d = M[arm]["F_arr"] - ref["F_arr"]
        deltas[arm] = dict(delta_F2=float(np.nanmean(d)),
                           frame_ci=boot_ci(d, np.arange(len(ids0)), BOOT_SEED),
                           seq_ci=boot_ci(d, seq0, BOOT_SEED + 1))

    eq_path = os.path.join(B1ROOT, "equal_recall_val.json")
    eq = {}
    if os.path.isfile(eq_path):
        with open(eq_path, encoding="utf-8") as f:
            eq = json.load(f)

    raw_table = {}
    for arm in ARMS:
        if arm not in M:
            continue
        r = dict(M[arm]); r.pop("F_arr", None)
        raw_table[arm] = r

    # 严格门槛：主候选 B1_full，全部通过才允许补 seed123/2024
    cand = M.get("B1_full")
    strict = {}
    if cand is None:
        overall = "NO_GO_SEED42"
        strict["B1_full_weight_available"] = False
    else:
        defence = eq.get("comparisons", {}).get("B1_full_raw_vs_simple_frontier", {})
        cand_with_delta = dict(cand)
        cand_with_delta["delta_F2"] = deltas["B1_full"]["delta_F2"]
        strict = dict(B1_full_weight_available=True,
                      **evaluate_strict(cand_with_delta, ref, v2b, defence))
        overall = "GO_SEED42_ELIGIBLE" if strict["all_pass"] else "NO_GO_SEED42"

    res = dict(
        part="V3-B1 seed42 先导汇总（严格判据；未碰 test）",
        overall=overall,
        note=("seed42 未过任一硬线即按任务单关闭本配方；不放宽召回、不排除 truck、不四舍五入。"
              "通过才允许同配置补 seed123/2024 和后续第二骨干。"),
        strict=strict,
        three_seed_status="NOT_STARTED; only seed42 pilot is authorized; seed123/2024 require GO_SEED42_ELIGIBLE",
        cross_backbone_status="NOT_STARTED; CENet deferred until Lite three seeds pass all gates",
        raw_argmax_table=raw_table,
        delta_vs_ce=deltas,
        equal_recall_table=dict(workpoints=eq.get("workpoints", {}),
                                comparisons=eq.get("comparisons", {})),
        per_sequence_table=per_sequence(M, ids0, seq0),
        provenance=dict(split_sha256=sha256(split_path("dense_fog")),
                        cm_sha={arm: d["sha"] for arm, d in data.items()},
                        equal_recall_sha256=sha256(eq_path) if os.path.isfile(eq_path) else None),
        test_access="forbidden; no test frame was read in this pilot")
    jp = os.path.join(B1ROOT, "summary.json")
    jdump(jp, res)

    L = []; A = L.append
    A("# V3-B1 seed42 先导汇总（未碰 test）\n")
    A(f"**总体判定：{overall}**\n")
    A("## 原始 argmax 主表\n")
    A("| 臂 | F2 | ΔF vs CE | global | excl_sign | truck IoU | sign IoU | sign召回 | sign FP(32帧) | trunk FP | pred0 |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in ARMS:
        if arm not in M:
            continue
        r = M[arm]
        dF = deltas[arm]["delta_F2"] if arm in deltas else 0.0
        p0 = r["pred0_frac"] if r["pred0_frac"] is not None else float("nan")
        A(f"| {arm} | {r['F2_mean']:.5f} | {dF:+.5f} | {r['global_miou']:.5f} | "
          f"{r['excl_sign']:.5f} | {(r['truck']['iou'] or 0):.5f} | {(r['sign']['iou'] or 0):.5f} | "
          f"{(r['sign']['recall_pos'] or 0):.4f} | {r['sign_fp_px']:.0f} | "
          f"{r['trunk_fp_px']:.0f} | {p0:.2e} |")
    A("\n## 严格门槛（主候选 B1_full）\n")
    if strict.get("checks"):
        for k, v in strict["checks"].items():
            A(f"- {'PASS' if v else 'FAIL'} {k}")
    else:
        A("- FAIL B1_full 权重/CM 缺失")
    A(f"\n> {res['note']}\n")
    mp = os.path.join(B1ROOT, "summary_report.md")
    with open(mp, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(json.dumps(dict(json=jp, report=mp, overall=overall), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
