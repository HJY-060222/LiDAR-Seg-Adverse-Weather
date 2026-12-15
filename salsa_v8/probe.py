"""Frozen, single-scan interventions. No labels are passed to plan() or intervene()."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "salsa_v7"))
import experiment as ex
import relations as rel

ev = ex.ev
require = ex.require
LIMIT = 32
SEARCH = 128
N_DONORS = 12
PAIR_LIMIT = 24
CLASSES = np.array(ev.CLASSES)
SEEDS = ex.old.SEEDS
WEATHERS = rel.WEATHER
ARMS = ("point", "center", "placebo", "compact", "spread", "block", "random")


def rng_for(fid, stage):
    digest = hashlib.sha256(("probe-v1/" + stage + "/" + fid).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def boundary_map(mask, truth):
    """Only for descriptive stratification; never inputs to predictions."""
    y = np.zeros(mask.shape, dtype=np.int64)
    y[mask] = truth
    b = np.zeros_like(mask)
    for axis in (0, 1):
        l, r = (
            (slice(None, -1), slice(None))
            if axis == 0
            else (slice(None), slice(None, -1))
        )
        j, k = (
            (slice(1, None), slice(None))
            if axis == 0
            else (slice(None), slice(1, None))
        )
        a, c = y[l, r], y[j, k]
        valid = (a > 0) & (a < 20) & (c > 0) & (c < 20) & (a != c)
        b[l, r] |= valid
        b[j, k] |= valid
    return b[mask]


def dependence(xyz, truth, pred, conf, boundary):
    """E1: same-scan standardized contrast. A center contributes once."""
    veg = truth == 15
    values = np.stack([veg, veg & (pred == 16)], axis=1)
    pairs = rel.neighbors(xyz, values)[:, 1:].sum(1)
    n = pairs[:, 0]
    eligible = veg & (n > 0) & np.isin(pred, [15, 16])
    risk = rel.divide(pairs[:, 1], n)
    strata = (
        (rel.ranges(xyz) * 3 + np.digitize(conf, [0.6, 0.9])) * 2 + boundary
    ) * 3 + np.digitize(n, [3, 8])
    cells = []
    for label in (15, 16):
        keep = eligible & (pred == label)
        bins = strata[keep]
        cells.extend(
            [
                np.bincount(bins, minlength=54),
                np.bincount(bins, weights=risk[keep], minlength=54),
            ]
        )
    return np.stack(cells, axis=1)


def columns(xyz):
    cell = np.floor(xyz / np.asarray(ev.CELL, np.float32)).astype(np.int64)
    xy = cell[:, :2] - cell[:, :2].min(0)
    key = xy[:, 0] * (xy[:, 1].max() + 1) + xy[:, 1]
    order = key.argsort(kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(key[order])) + 1]
    inverse = np.empty(len(key), int)
    inverse[order] = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(key)]))
    edges = np.r_[starts, len(order)]

    def sides(i):
        g = inverse[i]
        group = order[edges[g] : edges[g + 1]]
        diff = cell[group, 2] - cell[i, 2]
        return group[diff < 0], group[diff > 0]

    return key, sides


def match_placebo(i, donors, xy, grid, depth, pred, key):
    """One nearby raw return in a different column, also predicted vegetation."""
    row, col = xy[i]
    nearby = grid[max(0, row - 4) : row + 5, max(0, col - 4) : col + 5].ravel()
    v = nearby[nearby >= 0]
    v = v[
        (key[v] != key[i])
        & (pred[v] == 15)
        & (abs(depth[v] - depth[i]) <= max(1.0, 0.1 * depth[i]))
    ]
    if not len(v):
        return None
    dist = np.linalg.norm(xy[donors] - xy[i], axis=1)
    candidate = np.linalg.norm(xy[v, None, :] - xy[donors], axis=-1)
    difference = np.abs(candidate - dist).mean(1)
    j = difference.argmin()
    if difference[j] > 1.5:
        return None
    return int(v[j]), float(difference[j])


def choose_pairs(i, group, xy, xyz, conf, rng):
    if len(group) < 4:
        return None
    pick = (
        group if len(group) <= N_DONORS else rng.choice(group, N_DONORS, replace=False)
    )
    left, right = np.triu_indices(len(pick), 1)
    pairs = np.stack((pick[left], pick[right]), axis=1)
    gap = np.linalg.norm(xy[pairs[:, 0]] - xy[pairs[:, 1]], axis=1)
    tight, wide = np.flatnonzero(gap <= np.sqrt(2)), np.flatnonzero(gap >= 3)
    if not len(tight) or not len(wide):
        return None
    distance = np.linalg.norm(xyz[pairs] - xyz[i], axis=-1).mean(1)
    confidence = conf[pairs].mean(1)
    dx = abs(distance[tight, None] - distance[wide])
    dc = abs(confidence[tight, None] - confidence[wide])
    eligible = np.argwhere((dx <= 0.4) & (dc <= 0.1))
    if not len(eligible):
        return None
    # Uniformly choose among feasible matches; never optimize on semantic scores.
    a, b = eligible[rng.integers(len(eligible))]
    j, k = tight[a], wide[b]
    # Uniform two-return deletion, including a possible exact match to block.
    random = rng.choice(group, 2, replace=False)
    return (
        pairs[j],
        pairs[k],
        random,
        float(dx[a, b]),
        float(dc[a, b]),
        float(gap[j]),
        float(gap[k]),
    )


def plan(fid, indices, shape, xyz, pred, point, conf, active, allowed):
    """Build two separate panels. All indices below refer to raw occupied RV cells."""
    key, sides = columns(xyz)
    xy = np.stack(np.unravel_index(indices, shape), axis=1)
    grid = np.full(shape, -1, int)
    grid.flat[indices] = np.arange(len(xyz))
    depth = np.linalg.norm(xyz, axis=1)
    rng = rng_for(fid, "mask")
    flips = np.flatnonzero((pred[active] == 15) & (point[active] == 16))
    jobs = []
    counts = [len(flips), 0, 0, 0, 0, 0]
    for j in rng.permutation(flips)[:SEARCH]:
        i = active[j]
        src = sides(i)
        counts[1] += 1
        matched = match_placebo(i, np.concatenate(src), xy, grid, depth, pred, key)
        if matched is None:
            continue
        control, diff = matched
        jobs.append(
            {
                "panel": 2,
                "j": j,
                "i": i,
                "src": src,
                "control": control,
                "pixel_difference": diff,
            }
        )
        counts[2] += 1
        if counts[2] >= LIMIT:
            break
    rng = rng_for(fid, "pairs")
    candidates = np.flatnonzero(pred[active] == 15) if allowed[1] else []
    counts[3] = len(candidates)
    for j in rng.permutation(candidates)[:SEARCH]:
        counts[4] += 1
        i = active[j]
        src = sides(i)
        for side in rng.permutation(2):
            chosen = choose_pairs(i, src[side], xy, xyz, conf, rng)
            if chosen is None:
                continue
            compact, spread, random, dx, dc, small, large = chosen
            jobs.append(
                {
                    "panel": 3,
                    "j": j,
                    "i": i,
                    "src": src,
                    "side": side,
                    "compact": compact,
                    "spread": spread,
                    "random": random,
                    "distance_difference": dx,
                    "confidence_difference": dc,
                    "small": small,
                    "large": large,
                }
            )
            counts[5] += 1
            break
        if counts[5] >= PAIR_LIMIT:
            break
    return jobs, np.asarray(counts)


def replace_votes(original, src, prob, removed=(), replace_side=None, pair=None):
    """Change the semantic slots, keeping all eight geometry channels fixed."""
    context = original.copy()
    for side, ids in enumerate(src):
        if replace_side is not None:
            if side != replace_side:
                continue
            ids = pair
        elif len(removed):
            ids = ids[~np.isin(ids, removed)]
        if len(ids):
            context[side * 8 : side * 8 + 4] = prob[ids].mean(0, dtype=np.float64)
        elif len(src[side]):
            raise ValueError("Unexpected loss of an entire side")
    return context


def masked_probs(model, x, indices, removed):
    perturbed = x.contiguous().clone()
    perturbed.flatten(1)[:, indices[removed]] = 0.0
    z, _ = model.forward_with_d1(perturbed[None])
    prob = z[0].flatten(1).T[indices].float().softmax(1)[:, list(ev.CLASSES)]
    require(torch.isfinite(prob).all(), "Nonfinite masked prediction")
    return prob.cpu().numpy()


@torch.inference_mode()
def intervene(model, head, x, ids, fields, prob, jobs):
    """Return per-query head scores. No intervention ever replaces local logits."""
    if not jobs:
        return []
    contexts = fields["point"].cpu().numpy()
    index = torch.as_tensor(ids, device=x.device)
    rows = []
    metadata = []
    for t, job in enumerate(jobs):
        i, j, src = job["i"], job["j"], job["src"]
        context = contexts[j]
        restored = replace_votes(context, src, prob)
        np.testing.assert_allclose(
            restored,
            context,
            atol=2e-6,
            rtol=1e-5,
            err_msg="Unmodified donor reconstruction",
        )
        conditions = {"point": context}
        if job["panel"] == 2:
            for arm, loc in (("center", i), ("placebo", job["control"])):
                masked = masked_probs(model, x, index, [loc])
                donors = np.concatenate(src)
                job[arm + "_donor_l1"] = float(
                    np.abs(masked[donors] - prob[donors]).sum(1).mean()
                )
                conditions[arm] = replace_votes(context, src, masked)
        else:
            for arm in ("compact", "spread"):
                conditions[arm] = replace_votes(
                    context, src, prob, replace_side=job["side"], pair=job[arm]
                )
            for arm, pair in (("block", job["compact"]), ("random", job["random"])):
                masked = masked_probs(model, x, index, pair.tolist())
                conditions[arm] = replace_votes(context, src, masked, removed=pair)
        for k, data in conditions.items():
            rows.append(data)
            metadata.append((t, j, k))
    positions = torch.tensor([j for _, j, _ in metadata], device=x.device)
    scores = head(
        fields["local"][positions],
        torch.as_tensor(np.stack(rows), device=x.device),
        fields["base"][positions],
    )
    require(torch.isfinite(scores).all(), "Nonfinite intervention scores")
    scores = scores.masked_fill(~fields["allowed"], -torch.inf).cpu().numpy()
    results = [{} for _ in jobs]
    for (t, j, k), vec in zip(metadata, scores):
        margin = float(vec[1] - max(vec[0], vec[2], vec[3]))
        results[t][k] = (int(CLASSES[vec.argmax()]), margin)
    return results


def event_rows(frame, jobs, outputs, truth, boundary, ids, xyz, confidence, point):
    def pixel(pair):
        return [int(ids[j]) for j in pair]

    rows = []
    for job, scores in zip(jobs, outputs, strict=True):
        i = job["i"]
        require(
            scores["point"][0] == point[i],
            "Point prediction mismatch in batched readout",
        )
        record = {
            "frame": frame,
            "panel": job["panel"],
            "pixel": int(ids[i]),
            "truth": int(truth[i]),
            "boundary": int(boundary[i]),
            "distance": float(np.linalg.norm(xyz[i])),
            "confidence": float(confidence[i]),
            "below": len(job["src"][0]),
            "above": len(job["src"][1]),
        }
        if job["panel"] == 2:
            record.update(
                control=int(ids[job["control"]]),
                pixel_difference=job["pixel_difference"],
                center_donor_l1=job["center_donor_l1"],
                placebo_donor_l1=job["placebo_donor_l1"],
            )
        else:
            for name in (
                "side",
                "distance_difference",
                "confidence_difference",
                "small",
                "large",
            ):
                record[name] = float(job[name])
            for arm in ("compact", "spread", "random"):
                record[arm + "_a"], record[arm + "_b"] = pixel(job[arm])
        for k, (choice, margin) in scores.items():
            record[k + "_pred"] = choice
            record[k + "_margin"] = margin
        rows.append(record)
    return rows


@torch.inference_mode()
def scan(model, head, sample, fid, frame, device):
    x, truth, mask, dense = sample
    x = x.to(device)
    logits, d1 = model.forward_with_d1(x[None])
    z = logits[0]
    require(torch.isfinite(z).all(), "Nonfinite backbone scores")
    fields = ev.scan_inputs(z, d1[0], dense, mask, with_control=True)
    ids = np.flatnonzero(mask.numpy().ravel())
    xyz = dense[mask.numpy()]
    flat = fields["index"].cpu().numpy()
    active = np.searchsorted(ids, flat)
    np.testing.assert_array_equal(ids[active], flat)
    selected = z.flatten(1).T[torch.as_tensor(ids, device=device)].float()
    pred = selected.argmax(1).cpu().numpy()
    point = pred.copy()
    score = head(fields["local"], fields["point"], fields["base"])
    point[active] = ev.winners(score, fields["allowed"]).cpu().numpy()
    full = selected.softmax(1)
    confidence = full.amax(1).cpu().numpy()
    prob = full[:, list(ev.CLASSES)].cpu().numpy()
    jobs, counts = plan(
        fid,
        ids,
        mask.shape,
        xyz,
        pred,
        point,
        confidence,
        active,
        fields["allowed"].cpu().numpy(),
    )
    if frame == 0:
        unchanged = masked_probs(model, x, torch.as_tensor(ids, device=device), [])
        np.testing.assert_allclose(
            prob,
            unchanged,
            atol=1e-6,
            rtol=1e-6,
            err_msg="No-op changed neighbor probabilities",
        )
    outputs = intervene(model, head, x, ids, fields, prob, jobs)
    # GT is only used from here onward.
    boundary = boundary_map(mask.numpy(), truth)
    rows = event_rows(
        frame, jobs, outputs, truth, boundary, ids, xyz, confidence, point
    )
    valid = (truth > 0) & (truth < 20)
    require(valid.any(), "Empty frame")
    values = {
        "v2b": ex.v.confusion(pred[valid], truth[valid]),
        "point": ex.v.confusion(point[valid], truth[valid]),
        "strata": dependence(xyz, truth, pred, confidence, boundary),
        "coverage": counts,
    }
    return values, rows
