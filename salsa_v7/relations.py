"""V7. Directed conditional distributions on observed returns, using NumPy only."""

import numpy as np

WEATHER = ("dense_fog", "light_fog", "rain", "snow")
REL = ("same", "below", "above")
RANGES = ("0-15", "15-35", "35+")
CELL = (0.35, 0.35, 0.40)
TARGETS = (15, 16, 18, 19)
SHRINK = 128.0
STRENGTH = 0.5
ARMS = (
    "v2b",
    "point",
    "prior",
    "marginal",
    "weather",
    "wrong",
    "blind",
    "cross_only",
    "same_only",
    "blind_prior",
    "blind_marginal",
    "blind_raw",
    "uniform",
)
SWAP = (1, 0, 3, 2)


def divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=np.float64), where=b > 0)


def normalize(x):
    return divide(x, x.sum(axis=-1, keepdims=True))


def ranges(xyz):
    return np.digitize(np.linalg.norm(xyz, axis=1), [15.0, 35.0])


def signature(xyz, intensity, area):
    """Eight per-scan sensor summaries, no semantic predictions or weather input."""
    r = np.linalg.norm(xyz, axis=1)
    return np.r_[
        len(xyz) / area,
        np.quantile(r, [0.1, 0.5, 0.9]),
        np.quantile(intensity, [0.1, 0.5, 0.9]),
        (r < 15).mean(),
    ]


def neighbors(xyz, values):
    """Return [point, same/below/above, feature]. Every query excludes itself."""
    if not len(xyz):
        return np.zeros((0, 3, values.shape[1]))
    if xyz.shape != (len(values), 3) or not np.isfinite(xyz).all():
        raise ValueError("Invalid coordinates")
    cells = np.floor(xyz.astype(np.float32) / np.asarray(CELL, np.float32)).astype(
        np.int64
    )
    cells -= cells.min(axis=0)
    _, ny, nz = cells.max(axis=0) + 1
    key = (cells[:, 0] * ny + cells[:, 1]) * nz + cells[:, 2]
    order = key.argsort(kind="stable")
    keys = key[order]
    idx = np.arange(len(keys))

    def edges(sorted_keys):
        starts = np.r_[0, np.flatnonzero(np.diff(sorted_keys)) + 1]
        lengths = np.diff(np.r_[starts, len(idx)])
        left = np.repeat(starts, lengths)
        return left, left + np.repeat(lengths, lengths)

    lo, hi = edges(keys // nz)
    a, b = edges(keys)
    ordered = values[order].astype(np.float64)
    prefix = np.vstack([np.zeros(values.shape[1]), ordered.cumsum(axis=0)])
    result = np.empty((len(order), 3, values.shape[1]))
    result[order, 0] = prefix[b] - prefix[a] - ordered
    result[order, 1] = prefix[a] - prefix[lo]
    result[order, 2] = prefix[hi] - prefix[b]
    return np.maximum(0.0, result)


def observe(xyz, truth):
    """GT-based descriptive statistics only. Invalid labels keep physical occupancy."""
    if len(truth) != len(xyz) or not np.isin(truth, np.arange(21)).all():
        raise ValueError("Expected SemanticSTF labels 0..20")
    known = (truth > 0) & (truth < 20)
    votes = np.eye(20)[np.where(known, truth, 0)]
    near = neighbors(xyz, votes)
    r = ranges(xyz)
    size = (3, 3, 19)
    counts = np.zeros((*size, 19))
    physical = np.zeros(size)
    anchors = np.zeros((3, 19))
    for i in range(3):
        ok = (r == i) & known
        labels = truth[ok] - 1
        anchors[i] = np.bincount(labels, minlength=19)
        for j in range(3):
            block = near[ok, j]
            physical[i, j] = np.bincount(
                labels, weights=(block.sum(1) > 0).astype(float), minlength=19
            )
            prob = normalize(block[:, 1:])
            np.add.at(counts[i, j], labels, prob)
    return counts, physical, anchors


def null_counts(x):
    """Expected table after permuting entire neighbor distributions among
    supported anchors in the same scan, range bin and relation."""
    return x.sum(-1, keepdims=True) * normalize(x.sum(-2, keepdims=True))


def fit(counts):
    """Fit shared, weather-marginal and weather x anchor interaction models.

    Input [weather,range,relation,anchor,neighbor]. Raking changes each
    neighbor's popularity by weather, preserving shared conditional odds ratios.
    """
    pooled = counts.sum(0, keepdims=True)
    shared = normalize(pooled + 0.5)
    smoothed = counts + 8 * shared
    rows = smoothed.sum(-1, keepdims=True)
    desired = smoothed.sum(-2, keepdims=True)
    marginal = np.broadcast_to(shared, counts.shape).copy()
    # Solve the column intercept score equations with Newton updates.
    # Plain proportional updates can stall when most labels are self-neighbors.
    for _ in range(100):
        mass = marginal * rows
        current = mass.sum(-2, keepdims=True)
        delta = (desired - current)[..., 0, :]
        scale = desired.sum(-1, keepdims=True)
        done = (np.abs(delta) < 1e-9 * scale[..., 0, :]).all(-1)
        if done.all():
            break
        k = pooled.shape[-1]
        hessian = np.eye(k) * current - marginal.swapaxes(-2, -1) @ mass
        # A constant shift has no effect. Fix the gauge on that one dimension.
        hessian += scale / (k * k)
        step = np.linalg.solve(hessian[~done], delta[~done, ..., None])[..., 0]
        step /= np.maximum(1, np.max(np.abs(step), axis=-1, keepdims=True) / 2)
        marginal[~done] = normalize(marginal[~done] * np.exp(step[:, None, :]))
    else:
        raise ValueError("Marginal model did not converge")
    conditional = normalize(counts + SHRINK * marginal)
    return np.broadcast_to(shared, counts.shape), marginal, conditional


def losses(tables, weather, counts):
    """Sum of proper log losses in nats per stratum, plus their support."""
    shared, marginal, conditional = tables
    out = [counts.sum(-1)]
    for t, w in (
        (shared, weather),
        (marginal, weather),
        (conditional, weather),
        (conditional, SWAP[weather]),
    ):
        out.append(-(counts * np.log(t[w])).sum(-1))
    return np.stack(out, axis=-1)


def sensor_weights(training, weather, query):
    """Equal-prior distance to train-only per-weather prototypes."""
    scale = np.maximum(training.std(0), 1e-5)
    prototypes = np.stack([training[weather == w].mean(0) for w in range(4)])
    logits = -0.5 * np.square((prototypes - query) / scale).sum(1)
    return normalize(np.exp(logits - logits.max()))


def interaction(log_ratio, reference):
    """An additive row + column score yields exactly zero up to rounding."""
    centered = log_ratio - (log_ratio * reference[..., None, :]).sum(-1, keepdims=True)
    return centered - centered.mean(-2, keepdims=True)


def evidence(tables, anchors, weather, weights):
    shared, marginal, full = tables
    classes = np.asarray(TARGETS) - 1
    # Reference shared across candidate labels. No validation frequencies.
    baseline = shared[0][:, :, classes]
    reference = baseline.mean(-2)
    pair = interaction(
        np.log(full[..., classes, :] / marginal[..., classes, :]), reference
    )
    prior = normalize(anchors + 1.0)
    pooled_prior = normalize(anchors.sum(0) + 1.0)
    bias = np.log(prior[..., classes] / pooled_prior[:, classes])
    main = np.log(marginal[..., classes, :] / baseline)
    raw = np.log(full[..., classes, :] / baseline)

    def mix(values):
        return np.tensordot(weights, values, axes=1)

    values = {
        "blind": mix(pair),
        "blind_prior": mix(bias),
        "blind_marginal": mix(main),
        "blind_raw": mix(raw),
        "uniform": pair.mean(0),
        "prior": bias[weather],
        "marginal": main[weather],
        "weather": pair[weather],
        "wrong": pair[SWAP[weather]],
    }
    return {k: x.clip(-2, 2) for k, x in values.items()}


def correct(point, xyz, probs, active, tables, anchors, weather, weights):
    """No semantic truth argument. Score the same four candidates as Point."""
    if point.shape != (len(active), 4) or probs.shape != (len(xyz), 19):
        raise ValueError("Incompatible Point features")
    # Drop void mass and renormalize over all other projected returns per side.
    votes = neighbors(xyz, probs)[active]
    votes[votes < 1e-10] = 0.0
    q = normalize(votes)
    denom = np.maximum(1, (q.sum(2) > 0).sum(1))[:, None]
    bins = ranges(xyz[active])
    result = {"point": point}
    for name, t in evidence(tables, anchors, weather, weights).items():
        if name in ("prior", "blind_prior"):
            adjustment = t[bins]
        else:
            per_side = np.zeros((len(point), 3, 4), dtype=np.float64)
            for i in range(3):
                take = bins == i
                per_side[take] = np.einsum("nrj,rcj->nrc", q[take], t[i])
            adjustment = per_side.sum(1) / denom
            if name == "blind":
                result["same_only"] = point + STRENGTH * per_side[:, 0] / denom
                result["cross_only"] = point + STRENGTH * per_side[:, 1:].sum(1) / denom
        result[name] = point + STRENGTH * adjustment
    return result
