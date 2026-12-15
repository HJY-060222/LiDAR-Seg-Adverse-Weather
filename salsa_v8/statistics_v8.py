"""Fixed endpoints and paired sequence-weighted uncertainty for E1-E4."""

from collections import defaultdict

import numpy as np
import probe as p

DRAWS = 10000
PRIMARY = "E2_harm_minus_repair"
METRICS = (
    "E1_error_gap",
    PRIMARY,
    "E2_stratified",
    "E2_harm_abs",
    "E2_repair_abs",
    "E2_harm_donor_L1",
    "E2_repair_donor_L1",
    "E2_harm_signed",
    "E2_repair_signed",
    "E2_undo_harm",
    "E2_undo_repair",
    "E3_spread_accuracy_gain",
    "E3_spread_veg_FP_change",
    "E3_spread_trunk_TP_change",
    "E4_block_accuracy_loss",
    "E4_block_abs_sensitivity",
    "E4_block_veg_FP_change",
)


def frame_terms(data, rows):
    # Each column stores a numerator and a denominator, not a mean of frame means.
    n = len(data["ids"])
    terms = np.zeros((n, len(METRICS), 2, 2))
    labels = {k: j for j, k in enumerate(METRICS)}

    def add(frame, key, value, weight=1.0, group=0):
        terms[frame, labels[key], group] += [weight * value, weight]

    for i, frame in enumerate(data["strata"]):
        for a, x, b, y in frame:
            if min(a, b) > 0:
                add(i, "E1_error_gap", y / b - x / a, min(a, b))
    groups = defaultdict(lambda: [[], []])
    for row in rows:
        i = int(row["frame"])
        truth = int(row["truth"])
        if truth not in (15, 16):
            continue
        if row["panel"] == 2:
            kind = "harm" if truth == 15 else "repair"
            delta = abs(row["point_margin"] - row["center_margin"]) - abs(
                row["point_margin"] - row["placebo_margin"]
            )
            add(i, PRIMARY, delta, group=truth - 15)
            add(
                i,
                "E2_" + kind + "_donor_L1",
                row["center_donor_l1"] - row["placebo_donor_l1"],
            )
            add(i, "E2_" + kind + "_abs", delta)
            add(
                i,
                "E2_" + kind + "_signed",
                row["placebo_margin"] - row["center_margin"],
            )
            add(
                i,
                "E2_undo_" + kind,
                float(row["center_pred"] != 16) - float(row["placebo_pred"] != 16),
            )
            key = (
                data["seq"][i],
                np.digitize(row["distance"], [15.0, 35.0]),
                row["boundary"],
                np.digitize(row["confidence"], [0.6, 0.9]),
                np.digitize(row["below"] + row["above"], [3, 8]),
            )
            groups[key][truth - 15].append((i, delta))
        else:

            def hits(arm, label=truth, row=row):
                return float(row[arm + "_pred"] == label)

            add(i, "E3_spread_accuracy_gain", hits("spread") - hits("compact"))
            add(
                i,
                "E3_spread_veg_FP_change"
                if truth == 15
                else "E3_spread_trunk_TP_change",
                hits("spread", 16) - hits("compact", 16),
            )
            add(i, "E4_block_accuracy_loss", hits("random") - hits("block"))
            add(
                i,
                "E4_block_abs_sensitivity",
                abs(row["point_margin"] - row["block_margin"])
                - abs(row["point_margin"] - row["random_margin"]),
            )
            if truth == 15:
                add(i, "E4_block_veg_FP_change", hits("block", 16) - hits("random", 16))
    for left, right in groups.values():
        if left and right:
            # Both sets belong to the same sequence. Attribute the whole stratum to it.
            add(
                left[0][0],
                "E2_stratified",
                np.mean([x[1] for x in left]) - np.mean([x[1] for x in right]),
                min(len(left), len(right)),
            )
    return terms


def aggregate(seeds, weather, seq):
    """One random weight per sequence, shared across methods, seeds and weather."""
    groups, index = np.unique(seq, return_inverse=True)
    draws = np.random.default_rng(20261215).exponential(size=(DRAWS, len(groups)))
    results = {}
    for j, key in enumerate(METRICS):
        arms = 2 if key == PRIMARY else 1
        by_weather = {}
        all_values = []
        sample_means = []
        for w, name in enumerate(p.WEATHERS):
            take = weather == w
            used = np.unique(index[take])
            per_seed = []
            estimates = []
            weights = []
            nseq = []
            for values in seeds:
                counts = np.zeros((len(groups), arms, 2))
                np.add.at(counts, index[take], values[take, j, :arms])
                totals = counts.sum(0)
                denom = totals[:, 1]
                n = (counts[:, :, 1] > 0).sum(0)
                weights.append(denom.astype(int).tolist())
                nseq.append(n.tolist())
                if (denom == 0).any():
                    per_seed.append(None)
                    continue
                avg = totals[:, 0] / denom
                per_seed.append(float(avg[0] - avg[1] if arms == 2 else avg[0]))
                if min(n) >= 2:
                    sample = (
                        draws[:, used] @ counts[used].reshape(len(used), -1)
                    ).reshape(DRAWS, arms, 2)
                    mean = sample[:, :, 0] / sample[:, :, 1]
                    estimates.append(
                        mean[:, 0] - mean[:, 1] if arms == 2 else mean[:, 0]
                    )
            point = float(np.mean(per_seed)) if None not in per_seed else None
            ci = None
            if len(estimates) == len(seeds):
                est = np.mean(estimates, axis=0)
                ci = np.quantile(est, [0.025, 0.975]).tolist()
                sample_means.append(est)
            by_weather[name] = {
                "by_seed": per_seed,
                "denominators": weights,
                "supported_sequences": nseq,
                "mean": point,
                "ci95": ci,
            }
            all_values.append(point)
        results[key] = {
            "by_weather": by_weather,
            "macro": float(np.mean(all_values)) if None not in all_values else None,
            "macro_ci95": np.quantile(
                np.mean(sample_means, axis=0), [0.025, 0.975]
            ).tolist()
            if len(sample_means) == len(p.WEATHERS)
            else None,
        }
    return results
