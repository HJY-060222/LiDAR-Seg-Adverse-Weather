#!/usr/bin/env python3
"""Recompute Table 6 (closed-loop mIoU_OF, formerly Table 4) directly from ce_points_test.npz.

Pure NumPy implementation (no PyTorch / GPU required), using CLI paths only.
Metrics follow the manuscript convention: 19 valid classes (1-19), zero-denominator
classes contribute 0 to the mean (not skipped by nanmean); ignore points (label 0)
are excluded from M = valid U invalid.

Example:
    python recompute_table4_from_points.py \
        --npz path/to/ce_points_test.npz \
        --out table4_recomputed.json
"""
import argparse
import json
import os
import time
import numpy as np

SEEDS = (42, 123, 2024)


def cm_of(y, pred):
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    ok = (y >= 1) & (y <= 20) & (pred >= 1) & (pred <= 20)
    return np.bincount(y[ok] * 21 + pred[ok], minlength=441).reshape(21, 21).astype(np.float64)


def miou_of(c):
    tp = np.diag(c)[1:20].astype(np.float64)
    fi = c[1:20, 20].astype(np.float64)
    fn = np.array([c[k, 1:20].sum() - c[k, k] for k in range(1, 20)], dtype=np.float64)
    fpv = np.array([c[1:20, k].sum() - c[k, k] for k in range(1, 20)], dtype=np.float64)
    fpi = c[20, 1:20].astype(np.float64)
    den = tp + fn + fi + fpv + fpi
    return float(np.divide(tp, den, out=np.zeros_like(tp), where=den > 0).mean())


def system_stats(y, pred):
    c = cm_of(y, pred)
    return {
        "miou": miou_of(c),
        "fp": int(c[20, 1:20].sum()),
        "fi": int(c[1:20, 20].sum()),
        "fn": int(c[1:20, 1:20].sum() - np.diag(c)[1:20].sum()),
        "valid_total": int(c[1:20].sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="Path to ce_points_test.npz from repro-pack-ce-20261220")
    ap.add_argument("--out", default="table4_recomputed.json", help="Output JSON path")
    ap.add_argument("--tau", type=float, default=0.60, help="Validation-frozen threshold (default 0.60)")
    ap.add_argument("--nboot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261215)
    args = ap.parse_args()

    t0 = time.time()
    d = np.load(args.npz, allow_pickle=False)
    y = d["y"].astype(np.int64)
    seq = d["seq"].astype(np.int64)
    useq = np.unique(seq)
    eval_mask = np.array([(y[seq == g] == 20).sum() > 0 for g in useq])

    q_ens = np.mean([d[f"q_s{s}"].astype(np.float64) for s in SEEDS], axis=0)
    p42 = d["pred_s42"].astype(np.int64)
    yh_gated = np.where(q_ens >= args.tau, 20, p42)

    s_norej = system_stats(y, p42)
    s_gated = system_stats(y, yh_gated)
    fi_red = s_norej["fp"] - s_gated["fp"]
    m0 = miou_of(cm_of(y, p42))
    m1 = miou_of(cm_of(y, yh_gated))

    cms_a = np.stack([cm_of(y[seq == g], yh_gated[seq == g]) for g in useq])
    cms_b = np.stack([cm_of(y[seq == g], p42[seq == g]) for g in useq])
    rng = np.random.default_rng(args.seed)
    sel = rng.integers(0, len(useq), size=(args.nboot, len(useq)))
    pool_diff = np.array([miou_of(cms_a[ix].sum(0)) - miou_of(cms_b[ix].sum(0)) for ix in sel])
    d_seq = np.array([miou_of(cms_a[i]) - miou_of(cms_b[i]) for i in range(len(useq)) if eval_mask[i]])
    rng2 = np.random.default_rng(args.seed)
    macro_boot = d_seq[rng2.integers(0, len(d_seq), size=(args.nboot, len(d_seq)))].mean(axis=1)

    # Per-seed semantic base comparison (Table 12 / formerly Table 10)
    per_base = []
    for s in SEEDS:
        b = d[f"pred_s{s}"].astype(np.int64)
        yh = np.where(q_ens >= args.tau, 20, b)
        ca = np.stack([cm_of(y[seq == g], yh[seq == g]) for g in useq])
        cb = np.stack([cm_of(y[seq == g], b[seq == g]) for g in useq])
        ds = np.array([miou_of(ca[i]) - miou_of(cb[i]) for i in range(len(useq)) if eval_mask[i]])
        r = np.random.default_rng(args.seed)
        bci = ds[r.integers(0, len(ds), size=(args.nboot, len(ds)))].mean(axis=1)
        per_base.append({
            "semantic_base_seed": s,
            "no_reject_miou_of": miou_of(cm_of(y, b)),
            "gated_miou_of": miou_of(cm_of(y, yh)),
            "pooled_paired_diff": miou_of(cm_of(y, yh)) - miou_of(cm_of(y, b)),
            "sequence_macro_diff_69": float(ds.mean()),
            "ci95_macro_69": [float(np.quantile(bci, 0.025)), float(np.quantile(bci, 0.975))],
        })

    out = {
        "source_npz_file": os.path.basename(args.npz),
        "n_points": int(len(y)),
        "n_sequences_total": int(len(useq)),
        "n_sequences_evaluable": int(eval_mask.sum()),
        "frozen_threshold": args.tau,
        "no_rejection": s_norej,
        "learned_gated": s_gated,
        "remaining_hallucination_fp": s_gated["fp"],
        "hallucination_fp_reduction": fi_red,
        "hallucination_fp_reduction_pct": 100.0 * fi_red / s_norej["fp"],
        "false_invalid_rejections": s_gated["fi"],
        "valid_retention_pct": 100.0 * (s_norej["valid_total"] - s_gated["fi"]) / s_norej["valid_total"],
        "pooled_paired_difference": m1 - m0,
        "pooled_paired_ci95_74_blocks": [float(np.quantile(pool_diff, 0.025)), float(np.quantile(pool_diff, 0.975))],
        "sequence_macro_diff": float(d_seq.mean()),
        "sequence_macro_ci95_69_resampled": [float(np.quantile(macro_boot, 0.025)), float(np.quantile(macro_boot, 0.975))],
        "per_semantic_base_seed": per_base,
        "runtime_seconds": round(time.time() - t0, 3),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: out[k] for k in (
        "remaining_hallucination_fp", "hallucination_fp_reduction",
        "hallucination_fp_reduction_pct", "false_invalid_rejections",
        "valid_retention_pct", "pooled_paired_difference",
        "pooled_paired_ci95_74_blocks")}, indent=2))


if __name__ == "__main__":
    main()
