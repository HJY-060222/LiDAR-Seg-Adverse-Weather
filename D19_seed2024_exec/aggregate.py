"""Paired validation statistics, conditional on the three frozen training seeds."""
import argparse
import json
from pathlib import Path

import numpy as np


def f2(cm):
    # Input axes: frame, prediction, truth. Class zero remains in the sums.
    tp = cm.diagonal(axis1=-2, axis2=-1)
    union = cm.sum(-1) + cm.sum(-2) - tp
    hit, denom = tp[..., 1:], union[..., 1:]
    present = denom > 0
    if np.any(present.sum(-1) == 0):
        raise ValueError("Frame without eligible classes")
    return np.divide(hit, denom, out=np.zeros_like(hit, dtype=float), where=present).sum(-1) / present.sum(-1)


def interval(delta, groups):
    # Sample units uniformly with replacement; retain actual frame counts per unit.
    _, idx = np.unique(groups, return_inverse=True)
    sizes = np.bincount(idx)
    totals = np.bincount(idx, weights=delta)
    rng = np.random.default_rng(20261207)
    draws = rng.integers(len(sizes), size=(10000, len(sizes)))
    return np.quantile(totals[draws].sum(1) / sizes[draws].sum(1), [.025, .975]).tolist()


def summarize(folder):
    keys = targets = seqs = None
    deltas, rows, fp_diag = [], [], []
    for seed in (42, 123, 2024):
        with np.load(folder / f"f2_s{seed}.npz", allow_pickle=False) as z:
            order = np.argsort(z["ids"])
            ids, groups = z["ids"][order], z["seq"][order]
            a, b = z["full"][order], z["pair"][order]
        if a.shape != (78, 20, 20) or b.shape != a.shape or len(set(ids)) != 78 or len(set(groups)) != 21:
            raise ValueError(f"Unexpected frame population for seed {seed}")
        gt = a.sum(1)
        if keys is None:
            keys, targets, seqs = ids, gt, groups
        if not (np.array_equal(keys, ids) and np.array_equal(seqs, groups) and
                np.array_equal(gt, targets) and np.array_equal(gt, b.sum(1))):
            raise ValueError(f"Unpaired frames or ground truth for seed {seed}")
        diff = f2(b) - f2(a)
        glob = float(f2(b.sum(0)) - f2(a.sum(0)))
        row = dict(seed=seed, delta_F2=float(diff.mean()), delta_global=glob)
        audit_path = folder / ("part2_recheck.json" if seed == 42 else f"part2_recheck_s{seed}.json")
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        ref = audit["check_2_3"]["F2_union_present"]["paired_mean_delta"]
        if not np.isclose(diff.mean(), ref, atol=1e-10, rtol=0):
            raise ValueError(f"Independent F2 disagrees for seed {seed}")
        row["gate"] = audit["check_2_4"]["gate"]
        row["clean"] = audit["check_2_4"]["overlap_vs_clean"]["clean_no_overlap"]
        rows.append(row)
        deltas.append(diff)
        for c in (5, 6, 19):
            absent = gt[:, c] == 0
            diagnostic = dict(seed=seed, class_id=c, validation_frames_without_class=int(absent.sum()))
            for model, cm in (("full", a), ("pair", b)):
                fp = cm[absent, c].sum(1)
                diagnostic[model] = dict(false_positive_pixels=int(fp.sum()), frames_with_fp=int((fp > 0).sum()))
            fp_diag.append(diagnostic)
    paired = np.mean(deltas, axis=0)
    return dict(per_seed=rows, n_frames=len(keys), n_sequences=len(set(seqs)),
                F2_mean=float(paired.mean()), frame_CI95=interval(paired, keys),
                sequence_CI95=interval(paired, seqs),
                global_mean=float(np.mean([r["delta_global"] for r in rows])),
                absent_class_diagnostics=fp_diag, test_executed=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    result = summarize(folder)
    output = folder / "three_seed_val.json"
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(output, result["F2_mean"], result["frame_CI95"], result["sequence_CI95"])
