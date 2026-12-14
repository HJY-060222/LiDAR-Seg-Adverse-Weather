"""Predeclared, separately fitted controls. The V6.2 source stays unchanged."""

import evidence as ev
import numpy as np
import pilot
import torch

ARMS = ("local", "mismatch", "geometry", "height", "inclusive", "undirected", "pillar")


def semantic_controls(xyz, prob):
    """Pool original projected echoes. Geometry and support stay fixed.

    inclusive: add the query band to each previously occupied side.
    undirected: all other bands pooled together. pillar: include every band.
    """
    if not len(xyz):
        return {name: prob.new_empty((0, 2, 4)) for name in ARMS[-3:]}
    cells = torch.floor(xyz / xyz.new_tensor(ev.CELL)).long()
    cells -= cells.amin(0)
    _, ny, nz = cells.amax(0) + 1
    keys = (cells[:, 0] * ny + cells[:, 1]) * nz + cells[:, 2]
    key, order = keys.sort(stable=True)
    column = key // nz

    def bounds(index):
        _, inverse, counts = torch.unique_consecutive(
            index, return_inverse=True, return_counts=True
        )
        end = counts.cumsum(0)
        return (end - counts)[inverse], end[inverse]

    lo, hi = bounds(column)
    a, b = bounds(key)
    prefix = torch.nn.functional.pad(prob[order].double().cumsum(0), (0, 0, 1, 0))
    total = prefix[hi] - prefix[lo]
    others = total - (prefix[b] - prefix[a])

    def mean(s, n):
        return (s / n.clamp_min(1)[:, None]).float()

    def pair(lower, upper):
        sides = torch.stack((lower, upper), 1)
        sides.masked_fill_(torch.stack((a == lo, b == hi), 1)[:, :, None], 0)
        result = torch.empty_like(sides)
        result[order] = sides
        return result

    pooled = mean(others, hi - lo - (b - a))
    full = mean(total, hi - lo)
    return {
        "inclusive": pair(
            mean(prefix[b] - prefix[lo], b - lo), mean(prefix[hi] - prefix[a], hi - a)
        ),
        "undirected": pair(pooled, pooled),
        "pillar": pair(full, full),
    }


class Capture:
    """Decorate the one frozen forward call without changing training inputs."""

    def __init__(self, model):
        self.model = model

    def forward_with_d1(self, x):
        z, d = self.model.forward_with_d1(x)
        self.logits = z[0]
        return z, d


@torch.no_grad()
def extract(model, sample, fid, device):
    capture = Capture(model)
    row = pilot.extract(capture, sample, fid, device, capacity=True)
    _, _, mask, meta = sample
    ids = mask.to(device).flatten().nonzero().flatten()
    xyz = torch.as_tensor(meta["xyz"], device=device).reshape(-1, 3)[ids].float()
    z = capture.logits.flatten(1).T[ids].float()
    classes = torch.tensor(ev.CLASSES, device=device)
    p = z.softmax(1)[:, classes]
    cells = torch.floor(xyz / xyz.new_tensor(ev.CELL)).long()
    # Only cells with at least two occupied bands are editable.
    if len(cells):
        xy = cells[:, :2] - cells[:, :2].amin(0)
        _, col = torch.unique(
            xy[:, 0] * (xy[:, 1].max() + 1) + xy[:, 1], return_inverse=True
        )
        levels = cells[:, 2]
        lower = levels.clone().scatter_reduce_(
            0, col, levels, "amin", include_self=False
        )
        upper = levels.clone().scatter_reduce_(
            0, col, levels, "amax", include_self=False
        )
        active = (lower[col] < upper[col]) & (z.argmax(1)[:, None] == classes).any(1)
    else:
        active = torch.zeros(0, dtype=torch.bool, device=device)
    np.testing.assert_array_equal(
        z[active][:, classes].cpu().numpy(), row["base"], err_msg=fid
    )
    contexts = semantic_controls(xyz, p)
    for name in (*contexts, "geometry"):
        features = row["point"].copy()
        view = features.reshape(len(features), 2, 8)
        view[:, :, :4] = contexts[name][active].cpu().numpy() if name in contexts else 0
        row[name] = features
    return row
