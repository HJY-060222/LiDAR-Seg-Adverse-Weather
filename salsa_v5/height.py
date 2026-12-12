"""Sparse cross-height evidence. All geometry is computed per scan without labels."""

import hashlib

import numpy as np
import torch
from torch import nn


VEG, TRUNK = 15, 16
XY_METRES = 0.35
Z_METRES = 0.40
CONTEXT_DIM = 12


def height_evidence(xyz, margin):
    """For each occupied voxel, read only strictly lower and higher voxels.

    A side contributes log point count, height span to its farthest point,
    mean and standard deviation of log odds, horizontal centroid distance,
    and RMS spread around that centroid. The center's z band is excluded.
    """
    if not len(xyz):
        return np.empty((0, CONTEXT_DIM), np.float32), np.empty(0, bool)
    if not np.isfinite(xyz).all() or not np.isfinite(margin).all():
        raise ValueError("Nonfinite coordinates or margins")
    coords = np.floor(xyz / np.array([XY_METRES, XY_METRES, Z_METRES])).astype(np.int64)
    cells, inverse = np.unique(coords, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    # Unique rows are ordered by x, then y, then height.
    start = np.r_[0, 1 + np.flatnonzero(np.any(np.diff(cells[:, :2], axis=0), axis=1))]
    end = np.r_[start[1:], len(cells)]
    column = np.repeat(np.arange(len(start)), end - start)
    x, y = xyz[:, :2].astype(np.float64).T
    m = margin.astype(np.float64)
    stats = np.column_stack(
        [
            np.bincount(inverse, weights=v)
            for v in (np.ones(len(x)), m, m * m, x, y, x * x + y * y)
        ]
    )
    prefix = np.vstack((np.zeros((1, stats.shape[1])), stats.cumsum(axis=0)))
    lower = prefix[:-1] - prefix[start[column]]
    upper = prefix[end[column]] - prefix[1:]
    bounds = (start[column], end[column] - 1)
    features = []
    for side, extreme in zip((lower, upper), bounds):
        count, total, squared, sx, sy, radial_sq = side.T
        denom = count.clip(min=1)
        center_x, center_y = sx / denom, sy / denom
        mean = total / denom
        std = np.sqrt(np.maximum(squared / denom - mean**2, 0))
        spread = np.sqrt(np.maximum(radial_sq / denom - center_x**2 - center_y**2, 0))
        span = np.abs(cells[extreme, 2] - cells[:, 2]) * Z_METRES
        offset = np.hypot(x - center_x[inverse], y - center_y[inverse])
        part = np.column_stack((np.log1p(count), span, mean, std, spread))[inverse]
        block = np.column_stack((part, offset))
        block[count[inverse] == 0] = 0
        features.append(block)
    supported = (lower[:, 0] + upper[:, 0] > 0)[inverse]
    return np.hstack(features).astype(np.float32), supported


def mismatch(context, distance, frame_id):
    """Derange within range and support groups; singletons retain their context."""
    salt = hashlib.sha256(("v5-s42:" + frame_id).encode()).digest()
    rng = np.random.default_rng(int.from_bytes(salt[:8], "big"))
    support = (context[:, 0] > 0).astype(int) + 2 * (context[:, 6] > 0)
    strata = np.digitize(distance, [15.0, 35.0]) * 4 + support
    donor = np.arange(len(context))
    for group in np.unique(strata):
        indices = rng.permutation(np.flatnonzero(strata == group))
        if len(indices) > 1:
            donor[indices] = np.roll(indices, 1)
    return context[donor], (context[donor] != context).any(axis=1)


class ResidualHead(nn.Module):
    """Identical capacity across readouts; the d1-only control receives zero context."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(20 + CONTEXT_DIM, 32), nn.ReLU(), nn.Linear(32, 1)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features):
        return self.net(features).squeeze(-1)


def adjust_pair(logits, delta):
    """Change only the pair's conditional odds, holding its softmax mass fixed."""
    v, t = logits[..., VEG], logits[..., TRUNK]
    pair = torch.logaddexp(v, t)
    margin = t - v + delta
    out = logits.clone()
    out[..., VEG] = pair - nn.functional.softplus(margin)
    out[..., TRUNK] = pair - nn.functional.softplus(-margin)
    return out


def apply_readout(logits, d1, xyz, raw_mask, head):
    """Single scan, tensors [20,H,W], [20,H,W], [H,W,3], [H,W]."""
    idx = torch.nonzero(raw_mask.flatten()).flatten()
    z = logits.flatten(1).T[idx].float()
    coords = xyz.reshape(-1, 3)[idx].detach().cpu().numpy()
    evidence, support = height_evidence(
        coords, (z[:, TRUNK] - z[:, VEG]).detach().cpu().numpy()
    )
    pred = z.argmax(1)
    active = torch.from_numpy(support).to(idx.device) & ((pred == VEG) | (pred == TRUNK))
    keep = idx[active]
    inputs = torch.cat(
        (
            d1.flatten(1).T[keep].float(),
            torch.from_numpy(evidence).to(idx.device)[active],
        ),
        dim=1,
    )
    corrected = logits.float().flatten(1).clone()
    corrected[:, keep] = adjust_pair(z[active], head(inputs)).T
    return corrected.reshape_as(logits)
