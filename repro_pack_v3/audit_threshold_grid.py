#!/usr/bin/env python3
"""Audit validation threshold-grid coverage for learned q and uncertainty baselines.

Reproduces Section 3.5 and Table 11 (formerly Table 9) diagnostics using CLI paths only:
1. Original probability-scale grid {0.3, ..., 0.99} (validation maximization of mIoU_OF).
2. Value-range summary (min, max, mean) of each risk score on validation.
3. Validation-quantile threshold grid (rejection budgets 0.1% to 40% of validation points).

Pure NumPy implementation; all scores are used in their stored risk direction
(higher score = higher estimated invalid risk), with no sign inversion.

Example:
    python audit_threshold_grid.py --val-npz path/to/ce_points_val.npz --out grid_audit.json
"""
import argparse
import json
import numpy as np

SEEDS = (42, 123, 2024)
GRID = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]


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


def score_dict(d):
    out = {"learned_q": np.mean([d[f"q_s{s}"].astype(np.float64) for s in SEEDS], axis=0)}
    for name, key in (("msp", "msp"), ("entropy", "entropy"), ("maxlogit", "maxlogit"), ("energy", "energy")):
        out[name] = np.mean([d[f"{key}_s{s}"].astype(np.float64) for s in SEEDS], axis=0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-npz", required=True, help="Path to ce_points_val.npz from repro-pack-ce-20261220")
    ap.add_argument("--out", default="grid_audit.json")
    args = ap.parse_args()

    d = np.load(args.val_npz, allow_pickle=False)
    y = d["y"].astype(np.int64)
    base = d["pred_s42"].astype(np.int64)
    m_no_rej = miou_of(cm_of(y, base))
    scores = score_dict(d)
    qs = np.round(np.concatenate([
        np.linspace(0.001, 0.01, 10),
        np.linspace(0.015, 0.05, 8),
        np.linspace(0.06, 0.40, 35),
    ]), 4)

    report = {
        "validation_no_rejection_miou_of": m_no_rej,
        "original_grid": GRID,
        "quantile_grid_rejection_fractions": [float(q) for q in qs],
        "scores": {},
    }
    for name, sc in scores.items():
        vres = []
        for t in GRID:
            m = miou_of(cm_of(y, np.where(sc >= t, 20, base)))
            vres.append((m, float(t), int((sc >= t).sum())))
        best_orig = max(vres, key=lambda x: (x[0], x[1]))
        qres = []
        for r in qs:
            t = float(np.quantile(sc, 1.0 - r))
            m = miou_of(cm_of(y, np.where(sc >= t, 20, base)))
            qres.append((m, t, int((sc >= t).sum())))
        best_q = max(qres, key=lambda x: (x[0], x[1]))
        report["scores"][name] = {
            "val_min": float(sc.min()),
            "val_max": float(sc.max()),
            "val_mean": float(sc.mean()),
            "candidates_rejecting_zero_points_in_original_grid": sum(1 for x in vres if x[2] == 0),
            "original_grid_best": {"miou_of": best_orig[0], "tau": best_orig[1], "rejected_points": best_orig[2]},
            "quantile_grid_best": {"miou_of": best_q[0], "tau": best_q[1], "rejected_points": best_q[2]},
            "quantile_grid_beats_no_rejection": bool(best_q[0] > m_no_rej),
        }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report["scores"], indent=2))


if __name__ == "__main__":
    main()
