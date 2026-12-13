"""One-scan leave-height-out semantic evidence for frozen SalsaNextLite."""

import hashlib

import numpy as np
import torch
from torch import nn


CLASSES = (15, 16, 18, 19)  # vegetation, trunk, pole, traffic-sign
CELL = (0.35, 0.35, 0.40)
SIDE_WIDTH = 8
CONTEXT = 2 * SIDE_WIDTH


def column_votes(xyz, scores, *, point_weighted=False):
    """Each distinct height band gets one vote, regardless of its point count.

    Inputs contain occupied returns from one scan. Group by horizontal cell and
    z band. Prefix sums over sorted occupied bands exclude the entire query band.
    """
    if xyz.shape != (len(scores), 3) or scores.shape[1:] != (4,):
        raise ValueError("Expected xyz [N,3] and group probabilities [N,4]")
    if len(xyz) == 0:
        return scores.new_empty((0, CONTEXT))
    cells = torch.floor(xyz / xyz.new_tensor(CELL)).long()
    cells = cells - cells.amin(0)
    _, ny, nz = cells.amax(0) + 1
    key = (cells[:, 0] * ny + cells[:, 1]) * nz + cells[:, 2]
    sorted_key, order = torch.sort(key, stable=True)
    occupied, sorted_inverse, count = torch.unique_consecutive(
        sorted_key, return_inverse=True, return_counts=True
    )
    inverse = torch.empty_like(sorted_inverse)
    inverse[order] = sorted_inverse
    columns, levels = occupied // nz, occupied % nz
    _, col, size = torch.unique_consecutive(
        columns, return_inverse=True, return_counts=True
    )
    ends = size.cumsum(0)
    left, right = (ends - size)[col], ends[col]
    # Centroid relative to the cell origin avoids cancellation at long range.
    xy = torch.remainder(xyz[:, :2], CELL[0])
    point = torch.cat((scores, xy), dim=1)
    # A deterministic grouped reduction also avoids atomic fp32 sums on GPU.
    edges = count.cumsum(0)
    cumulative = nn.functional.pad(point[order].double().cumsum(0), (0, 0, 1, 0))
    means = ((cumulative[edges] - cumulative[edges - count]) / count[:, None]).float()
    statistics = torch.cat((means, means[:, 4:].square().sum(1, keepdim=True)), dim=1)
    # Accumulate in double so changing a distant column cannot shift local moments.
    prefix = nn.functional.pad(statistics.double().cumsum(0), (0, 0, 1, 0))
    if point_weighted:
        # Change only the four semantic channels. Keep all geometry identical.
        point_sum = nn.functional.pad(
            (means[:, :4].double() * count[:, None]).cumsum(0), (0, 0, 1, 0)
        )
        total = nn.functional.pad(edges, (1, 0))
    position = torch.arange(len(occupied), device=xyz.device)
    sides = []
    for start, stop, far in ((left, position, left), (position + 1, right, right - 1)):
        n = stop - start
        avg = ((prefix[stop] - prefix[start]) / n.clamp_min(1)[:, None]).float()
        if point_weighted:
            denom = (total[stop] - total[start]).clamp_min(1)
            avg[:, :4] = (point_sum[stop] - point_sum[start]) / denom[:, None]
        centroid = avg[:, 4:6]
        spread = (avg[:, 6] - centroid.square().sum(1)).clamp_min(0).sqrt()
        span = (levels - levels[far]).abs() * CELL[2]
        distance = (centroid[inverse] - xy).norm(dim=1)
        side = torch.cat(
            (avg[:, :4], torch.stack((n.float().log1p(), span, spread), dim=1)), dim=1
        )
        block = torch.cat((side[inverse], distance[:, None]), dim=1)
        sides.append(block.masked_fill((n[inverse] == 0)[:, None], 0))
    return torch.cat(sides, dim=1)


def scan_inputs(logits, d1, xyz, mask, *, with_control=False):
    """Label-free extraction. No promotion to a class absent from raw predictions."""
    xyz = torch.as_tensor(xyz, device=logits.device, dtype=torch.float32)
    mask = torch.as_tensor(mask, device=logits.device, dtype=torch.bool)
    ids = torch.nonzero(mask.flatten()).flatten()
    z = logits.flatten(1).T[ids].float()
    original = z.argmax(1)
    group = torch.tensor(CLASSES, device=z.device)
    allowed = (original[:, None] == group).any(0)
    coords = xyz.reshape(-1, 3)[ids]
    probabilities = z.softmax(1)[:, group]
    votes = column_votes(coords, probabilities)
    supported = (votes[:, 4] + votes[:, SIDE_WIDTH + 4]) > 0
    use = supported & (original[:, None] == group).any(1)
    active = ids[use]
    result = dict(
        index=active,
        local=d1.flatten(1).T[active].float(),
        votes=votes[use],
        distance=coords[use].norm(dim=1),
        base=z[use][:, group],
        allowed=allowed,
    )
    if with_control:
        result["point"] = column_votes(coords, probabilities, point_weighted=True)[use]
    return result


def donors(votes, distance, fid):
    """Shuffle whole contexts within the scan and matched support/range strata."""
    seed = int.from_bytes(hashlib.sha256(("v6:" + fid).encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    result = np.arange(len(votes))
    support = (votes[:, 4] > 0).astype(int) + 2 * (votes[:, SIDE_WIDTH + 4] > 0)
    bands = np.digitize(distance, [15.0, 35.0]) * 4 + support
    for band in np.unique(bands):
        ids = rng.permutation(np.flatnonzero(bands == band))
        if len(ids) > 1:
            result[ids] = np.roll(ids, 1)
    return result


class Readout(nn.Module):
    """Residual logits within the four-way competition. Zero start reproduces V2b."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(20 + CONTEXT, 48), nn.ReLU(), nn.Linear(48, 4)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, local, votes, base):
        return base + self.net(torch.cat((local, votes), dim=1))


def winners(scores, allowed):
    group = torch.tensor(CLASSES, device=scores.device)
    return group[scores.masked_fill(~allowed, -torch.inf).argmax(1)]


def bounded_winners(scores, base, allowed):
    """Cap each foreground count over *all* editable returns, before GT masking.

    For each foreground winner retain up to its original count, ranked by
    advantage over vegetation. Rejected points revert to vegetation. If that
    fallback is unavailable, preserve the entire scan's original decisions.
    """
    original = base.argmax(1)
    proposed = scores.masked_fill(~allowed, -torch.inf).argmax(1)
    result = torch.zeros_like(original)
    for c in range(1, len(CLASSES)):
        credit = (original == c).sum()
        gain = (scores[:, c] - scores[:, 0]).masked_fill(proposed != c, -torch.inf)
        order = torch.argsort(gain, descending=True, stable=True)
        keep = (torch.arange(len(order), device=scores.device) < credit) & (
            proposed[order] == c
        )
        result[order] = torch.where(keep, c, result[order])
    chosen = torch.where(allowed[0], result, original)
    return torch.tensor(CLASSES, device=scores.device)[chosen]


@torch.no_grad()
def predict(model, head, x, xyz, mask, *, capacity=False):
    """Inference on a single scan. No ground truth is accepted."""
    logits, d1 = model.forward_with_d1(x[None])
    inputs = scan_inputs(logits[0], d1[0], xyz, mask, with_control=capacity)
    context = inputs["point"] if capacity else inputs["votes"]
    scores = head(inputs["local"], context, inputs["base"])
    pred = logits[0].argmax(0)
    if capacity:
        choices = bounded_winners(scores, inputs["base"], inputs["allowed"])
    else:
        choices = winners(scores, inputs["allowed"])
    pred.flatten()[inputs["index"]] = choices
    return pred
