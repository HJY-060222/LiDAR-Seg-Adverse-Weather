"""Sequence-excluded relation fitting, diagnostics and segmentation statistics."""

import csv

import numpy as np
import relations as rel

DRAWS = 10000
SEED = 20261215


def group_sum(values, keys, n):
    result = np.zeros((n, *values.shape[1:]), np.float64)
    np.add.at(result, keys, values)
    return result


def folds(data, fitter=rel.fit):
    """One table per validation sequence. Never see held-out counts when fitting."""
    train = data["train"]
    val = ~train
    seq = data["seq"]
    weather = data["weather"]
    raw = data["counts"]
    control = rel.null_counts(raw)
    labels, index = np.unique(seq[val], return_inverse=True)
    result = {
        k: [] for k in ("shared", "marginal", "conditional", "anchors", "train_n")
    }
    size = (val.sum(), 3, 3, 19, 5)
    observed = np.zeros(size)
    shuffled = np.zeros(size)
    weights = np.zeros((val.sum(), 4))
    for i, label in enumerate(labels):
        use = train & (seq != label)
        w = weather[use]
        sizes = np.bincount(w, minlength=4)
        if (sizes == 0).any():
            raise ValueError(f"No non-overlapping training scans for {label}: {sizes}")
        fitted = fitter(group_sum(raw[use], w, 4))
        null = fitter(group_sum(control[use], w, 4))
        for k, item in zip(("shared", "marginal", "conditional"), fitted):
            result[k].append(item)
        result["anchors"].append(group_sum(data["anchors"][use], w, 4))
        result["train_n"].append(sizes)
        for j in np.flatnonzero(index == i):
            pos = np.flatnonzero(val)[j]
            weights[j] = rel.sensor_weights(
                data["signature"][use], w, data["signature"][pos]
            )
            observed[j] = rel.losses(fitted, weather[pos], raw[pos])
            shuffled[j] = rel.losses(null, weather[pos], control[pos])
    return dict(
        fold=index,
        fold_sequence=labels,
        sensor_weights=weights,
        observed=observed,
        shuffled=shuffled,
        **{k: np.stack(v) for k, v in result.items()},
    )


def transition_csv(path, data):
    """Long format on the target rows. Full 19x19 matrices live in the NPZ."""
    with path.open("w", encoding="utf-8", newline="") as file:
        w = csv.writer(file)
        w.writerow(
            [
                "split",
                "weather",
                "range_m",
                "side",
                "center",
                "neighbor",
                "valid_centers",
                "raw_supported",
                "labeled_supported",
                "neighbor_mass",
                "p_raw_support",
                "p_neighbor_given_support",
            ]
        )
        for tr, split in [(True, "train"), (False, "val")]:
            for i, name in enumerate(rel.WEATHER):
                take = (data["weather"] == i) & (data["train"] == tr)
                a, p, c = [
                    data[k][take].sum(0) for k in ("anchors", "physical", "counts")
                ]
                for r, meters in enumerate(rel.RANGES):
                    for j, side in enumerate(rel.REL):
                        for center in rel.TARGETS:
                            k = center - 1
                            total = int(a[r, k])
                            support = int(p[r, j, k])
                            freq = c[r, j, k]
                            n = round(freq.sum())
                            for label in range(1, 20):
                                mass = freq[label - 1]
                                w.writerow(
                                    [
                                        split,
                                        name,
                                        meters,
                                        side,
                                        center,
                                        label,
                                        total,
                                        support,
                                        n,
                                        mass,
                                        support / total if total else None,
                                        mass / n if n else None,
                                    ]
                                )


def summarize(value, groups):
    """Paired cluster bootstrap. Keep all frames of the resampled sequence."""
    usable = np.isfinite(value)
    if not usable.any():
        return {"frames": 0, "sequences": 0, "mean": None, "ci95": None}
    keys, idx = np.unique(groups[usable], return_inverse=True)
    sizes = np.bincount(idx)
    sums = np.bincount(idx, weights=value[usable])
    ci = None
    if len(keys) >= 2:
        draws = np.random.default_rng(SEED).multinomial(
            len(keys), np.ones(len(keys)) / len(keys), size=DRAWS
        )
        ci = np.quantile((draws @ sums) / (draws @ sizes), [0.025, 0.975]).tolist()
    return {
        "frames": int(usable.sum()),
        "sequences": len(keys),
        "mean": float(value[usable].mean()),
        "ci95": ci,
        "positive_sequences": int((sums > 0).sum()),
    }


def losses_by_frame(x, side, targets):
    # The sequence and scan, not the individual neighbor, are replication units.
    raw = x[:, :, side, :, :]
    if targets:
        raw = raw[..., np.asarray(rel.TARGETS) - 1, :]
    sums = raw.sum(axis=(1, 2, 3))
    return np.divide(
        sums[:, 1:],
        sums[:, :1],
        out=np.full_like(sums[:, 1:], np.nan),
        where=sums[:, :1] > 0,
    )


def macro_interval(values, weather, seq):
    """Cluster multiplier bootstrap. One positive weight per physical sequence."""
    _, keys = np.unique(seq, return_inverse=True)
    n = int(keys.max() + 1)
    draws = np.random.default_rng(SEED).exponential(size=(DRAWS, n))
    macro = np.zeros(DRAWS)
    for i in range(4):
        take = (weather == i) & np.isfinite(values)
        if np.unique(keys[take]).size < 2:
            return None
        count = np.bincount(keys[take], minlength=n)
        total = np.bincount(keys[take], weights=values[take], minlength=n)
        macro += (draws @ total) / (draws @ count) / 4
    return np.quantile(macro, [0.025, 0.975]).tolist()


def common_strata(models, weather):
    """Equal weight across the same distance, side and anchor-class cells.

    Diagnostic only. No validation support information enters the fitted tables.
    """
    cells = []
    for r, meters in enumerate(rel.RANGES):
        for j in (1, 2):
            for c in range(19):
                values = []
                for i in range(4):
                    real = models["observed"][weather == i, r, j, c, :].sum(0)
                    if real[0] < 32 - 1e-7:
                        break
                    null = models["shuffled"][weather == i, r, j, c, :].sum(0)
                    gain = (real[2] - real[3]) / real[0]
                    negative = (null[2] - null[3]) / null[0]
                    values.append([round(real[0]), float(gain), float(gain - negative)])
                if len(values) == 4:
                    cells.append(
                        {
                            "range": meters,
                            "side": rel.REL[j],
                            "class_id": c + 1,
                            "by_weather": values,
                        }
                    )
    macro = None
    if cells:
        arr = np.asarray([v["by_weather"] for v in cells])
        macro = {
            "marginal_minus_weather": float(arr[:, :, 1].mean()),
            "excess_over_null": float(arr[:, :, 2].mean()),
        }
    return {"eligible_strata": len(cells), "macro": macro, "cells": cells}


def relation_summary(data, models):
    val = ~data["train"]
    weather = data["weather"][val]
    groups = data["seq"][val]
    result = {}
    for label, side, subset in (
        ("cross", slice(1, 3), False),
        ("same", slice(0, 1), False),
        ("cross_targets", slice(1, 3), True),
    ):
        real = losses_by_frame(models["observed"], side, subset)
        null = losses_by_frame(models["shuffled"], side, subset)
        primary = real[:, 1] - real[:, 2]
        negative = null[:, 1] - null[:, 2]
        metrics = {
            "marginal_minus_weather": primary,
            "shared_minus_weather": real[:, 0] - real[:, 2],
            "wrong_minus_weather": real[:, 3] - real[:, 2],
            "null_marginal_minus_weather": negative,
            "excess_over_null": primary - negative,
        }
        detail = {}
        for i, name in enumerate(rel.WEATHER):
            mask = weather == i
            detail[name] = {
                key: summarize(x[mask], groups[mask]) for key, x in metrics.items()
            }
            detail[name]["sensor_accuracy"] = float(
                (models["sensor_weights"][mask].argmax(1) == i).mean()
            )
        macro = {}
        for key in metrics:
            means = [x[key]["mean"] for x in detail.values()]
            macro[key] = float(np.mean(means)) if None not in means else None
        result[label] = {
            "by_weather": detail,
            "macro": macro,
            "macro_ci95": {
                k: macro_interval(v, weather, groups) for k, v in metrics.items()
            },
        }
    result["matched_cross"] = common_strata(models, weather)
    return result


def miou(cm):
    tp = cm.diagonal(axis1=-2, axis2=-1)[..., 1:]
    union = (cm.sum(-1) + cm.sum(-2))[..., 1:] - tp
    return rel.divide(tp, union).sum(-1) / np.maximum(1, (union > 0).sum(-1))


def ratio(x, n):
    return float(x / n) if n > 0 else None


def segment_summary(data, runs):
    val = ~data["train"]
    w = data["weather"][val]
    seq = data["seq"][val]
    clean = ~np.isin(seq, data["seq"][data["train"]])
    f = {k: miou(x) for k, x in runs.items()}
    pairs = [
        ("point", "v2b"),
        ("weather", "point"),
        ("weather", "prior"),
        ("weather", "marginal"),
        ("weather", "wrong"),
        ("blind", "point"),
        ("blind", "weather"),
        ("blind", "same_only"),
        ("blind", "cross_only"),
        ("blind", "blind_raw"),
        ("blind", "blind_marginal"),
        ("blind", "blind_prior"),
        ("blind", "uniform"),
        ("blind", "v2b"),
    ]
    output = {}
    for i, name in enumerate(rel.WEATHER):
        mask = w == i
        g = {k: miou(x[:, mask].sum(1)) for k, x in runs.items()}
        detail = {}
        for key, x in runs.items():
            per_seed = []
            for j, cm in enumerate(x[:, mask]):
                total = cm.sum(0)
                r = {
                    "F": float(f[key][j, mask].mean()),
                    "global": float(g[key][j]),
                    "vegetation_to_trunk": int(total[16, 15]),
                    "vegetation_to_trunk_rate": ratio(
                        total[16, 15], total[:, 15].sum()
                    ),
                }
                for c in rel.TARGETS:
                    empty = cm[:, :, c].sum(1) == 0
                    tp = total[c, c]
                    fp = total[c].sum() - tp
                    fn = total[:, c].sum() - tp
                    r[str(c)] = {
                        "tp": int(tp),
                        "fp": int(fp),
                        "fn": int(fn),
                        "iou": ratio(tp, tp + fp + fn),
                        "recall": ratio(tp, tp + fn),
                        "absent_frames": int(empty.sum()),
                        "absent_fp_pixels": int(cm[empty, c, :].sum()),
                    }
                per_seed.append(r)
            detail[key] = per_seed
        differences = {}
        for a, b in pairs:
            df = f[a] - f[b]
            differences[a + "_vs_" + b] = {
                "F": summarize(df[:, mask].mean(0), seq[mask]),
                "by_seed_F": df[:, mask].mean(1).tolist(),
                "by_seed_global": (g[a] - g[b]).tolist(),
                "clean_F": summarize(df[:, mask & clean].mean(0), seq[mask & clean]),
            }
        output[name] = {"metrics": detail, "deltas": differences}
    macro = {}
    for a, b in pairs:
        k = a + "_vs_" + b
        items = [row["deltas"][k] for row in output.values()]
        macro[k] = {
            "F_ci95": macro_interval((f[a] - f[b]).mean(0), w, seq),
            "delta_F": float(np.mean([v["by_seed_F"] for v in items])),
            "delta_global": float(np.mean([v["by_seed_global"] for v in items])),
        }
    return {"by_weather": output, "macro": macro}


def equal_recall(row, weather):
    """Expected vegetation FP at Point's fixed TP count, with tie interpolation.

    Includes immutable predictions. No inferred threshold is used by a model.
    """
    result = {}
    editable = np.repeat(weather, np.diff(row["offset"]))
    for w, label in enumerate(rel.WEATHER):
        mask = weather == w
        use = editable == w
        y = row["truth"][use]
        base = row["point"][mask].sum(0)
        target = int(base[16, 16])
        gt = int(base[:, 16].sum())
        gt_veg = int(base[:, 15].sum())
        output = {}
        for i, k in enumerate(rel.ARMS[1:]):
            original = row["trunk"][use, i]
            cm = row[k][mask].sum(0)
            fixed_tp = int(cm[16, 16] - np.sum(original & (y == 16)))
            fixed_fp = int(cm[16, 15] - np.sum(original & (y == 15)))
            margin = row["margin"][use, i]
            need = target - fixed_tp
            if fixed_tp < 0 or fixed_fp < 0 or not 0 <= need <= (y == 16).sum():
                raise ValueError("Unreachable matched recall")
            if not gt or not gt_veg or not (y == 16).any():
                output[k] = None
                continue
            if need:
                threshold = np.partition(margin[y == 16], -need)[-need]
                high = margin > threshold
                tied = margin == threshold
                above = int((high & (y == 16)).sum())
                tp_ties = int((tied & (y == 16)).sum())
                fraction = (need - above) / tp_ties
                fp_min = fixed_fp + int((high & (y == 15)).sum())
                fp_max = fp_min + int((tied & (y == 15)).sum())
            else:
                threshold = None
                above = tp_ties = 0
                fp_min = fp_max = fixed_fp
                fraction = 0.0
            expected = fp_min + fraction * (fp_max - fp_min)
            output[k] = {
                "threshold": None if threshold is None else float(threshold),
                "TP_bounds": [fixed_tp + above, fixed_tp + above + tp_ties],
                "vegetation_FP_bounds": [fp_min, fp_max],
                "tie_fraction": float(fraction),
                "expected_vegetation_FP": float(expected),
                "expected_rate": float(expected / gt_veg),
            }
        result[label] = {
            "point_tp": target,
            "gt_trunk": gt,
            "gt_vegetation": gt_veg,
            "point_recall": ratio(target, gt),
            "arms": output,
        }
    return result
