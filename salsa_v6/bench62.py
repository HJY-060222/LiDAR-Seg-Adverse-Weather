"""Val-only, batch-one, RAM raw scan to original point labels on CPU."""

import math
import time
from pathlib import Path

import evidence as ev
import numpy as np
import pilot
import torch

H, W = 64, 2048
REPEATS = 5
WARMUP = 50


def project(raw, device):
    t = torch.from_numpy(raw).to(device)
    xyz = t[:, :3]
    row = H - 1 - t[:, 4].long()
    # Match data.project_stf_points' double precision around azimuth seams.
    yaw = -torch.atan2(xyz[:, 1].double(), xyz[:, 0].double())
    col = ((yaw + math.pi) / (2 * math.pi) * W).floor().long() % W
    valid = (row >= 0) & (row < H)
    pixel = torch.where(valid, row * W + col, 0)
    depth = xyz.norm(dim=1).masked_fill(~valid, torch.inf)
    best = depth.new_full((H * W,), torch.inf)
    best.scatter_reduce_(0, pixel, depth, "amin")
    ids = torch.arange(len(t), device=device)
    winner = pixel.new_full((H * W,), len(t))
    winner.scatter_reduce_(
        0, pixel, torch.where(valid & (depth == best[pixel]), ids, len(t)), "amin"
    )
    mask = winner < len(t)
    idx = winner.masked_fill(~mask, 0)
    inputs = torch.stack((best, t[idx, 3] / 255.0)).masked_fill(~mask[None], 0)
    return inputs.view(2, H, W), mask, idx, pixel, valid, xyz


def refine(z, d1, xyz, mask, head):
    """Point only, no height/cap/rank or controls computed on the timed path."""
    index = mask.flatten().nonzero().flatten()
    scores = z.flatten(1).T[index].float()
    pred = z.argmax(0).contiguous()
    group = torch.tensor(ev.CLASSES, device=z.device)
    members = scores.argmax(1)[:, None] == group
    context = ev.column_votes(xyz, scores.softmax(1)[:, group], point_weighted=True)
    use = members.any(1) & ((context[:, 4] + context[:, 12]) > 0)
    editable = index[use]
    residual = head(
        d1.flatten(1).T[editable].float(), context[use], scores[use][:, group]
    )
    pred.view(-1)[editable] = ev.winners(residual, members.any(0))
    return pred


@torch.no_grad()
def infer(raw, model, head, amp, device="cuda", audit=False):
    x, mask, idx, pixel, valid, xyz = project(raw, device)
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
        z, d = model.forward_with_d1(x[None])
    pred = (
        refine(z[0], d[0], xyz[idx[mask]], mask, head)
        if head is not None
        else z[0].argmax(0)
    )
    labels = torch.where(valid, pred.flatten()[pixel], 0).cpu().numpy()
    if audit:
        if not torch.isfinite(z).all() or not torch.isfinite(d).all():
            raise ValueError("Nonfinite inference")
        return (
            labels,
            pred.cpu().numpy(),
            x.cpu().numpy(),
            mask.cpu().numpy(),
            idx.cpu().numpy(),
        )
    return labels


def latency(ms):
    values = np.asarray(ms)
    if not np.isfinite(values).all() or not (values > 0).all():
        raise ValueError("Bad timing series")
    return dict(
        n=values.size,
        **{f"p{p}_ms": float(np.percentile(values, p)) for p in (50, 95, 99)},
    )


@torch.no_grad()
def run(model, head, val, reference, folder):
    raw = [
        np.fromfile(Path(val.raw_dir) / (fid + ".bin"), dtype=np.float32).reshape(-1, 5)
        for fid in val.ids
    ]
    for fid, scan in zip(val.ids, raw):
        if not len(scan) or not np.isfinite(scan).all() or (scan[:, 4] % 1 != 0).any():
            raise ValueError("Invalid raw scan: " + fid)
    arrays = {"ids": np.asarray(val.ids)}
    report = {
        "seed": 42,
        "test_access": False,
        "warmup": WARMUP,
        "repeats": REPEATS,
        "input": "RAM float32 Nx5",
        "output": "CPU int64 N",
        "paths": {},
    }
    for amp in (False, True):
        modes = {"v2b": None, "point": head}
        dtype = "amp" if amp else "fp32"
        times = {k: [] for k in modes}
        peaks = {k: [] for k in modes}
        for name, h in modes.items():
            key = name + "_" + dtype
            cms, differences = [], []
            for i, scan in enumerate(raw):
                x, y, mask, meta = val[i]
                labels, pred, rx, rm, ri = infer(scan, model, h, amp, audit=True)
                if len(labels) != len(scan):
                    raise ValueError("Backprojection length mismatch")
                with np.load(val.files[i], allow_pickle=False) as data:
                    index = data["point_idx"].reshape(-1)
                different = (rm != mask.numpy().reshape(-1)) | (rm & (ri != index))
                differences.append(
                    [
                        int(different.sum()),
                        float(np.max(np.abs(rx[0] - x[0].numpy()))),
                        float(np.max(np.abs(rx[1] - x[1].numpy()))),
                    ]
                )
                valid = mask.numpy() & (y.numpy() > 0) & (y.numpy() < 20)
                cms.append(pilot.confusion(pred[valid], y.numpy()[valid]))
                if not amp and h is not None:
                    z, d = model.forward_with_d1(x[None].cuda())
                    cached = refine(
                        z[0],
                        d[0],
                        torch.as_tensor(meta["xyz"][mask.numpy()], device="cuda"),
                        mask.cuda(),
                        h,
                    )
                    np.testing.assert_array_equal(
                        pilot.confusion(cached.cpu().numpy()[valid], y.numpy()[valid]),
                        reference[name][i],
                        err_msg=val.ids[i],
                    )
            cm = np.stack(cms)
            arrays[key + "_cm"] = cm
            arrays[key + "_projection"] = np.array(differences)
            report["paths"][key] = {
                "F": pilot.frame_miou(cm),
                "global_iou": pilot.global_miou(cm.sum(0))[0],
                "changed_cm_frames": int(
                    (cm != reference[name]).any(axis=(1, 2)).sum()
                ),
                "projection_mismatch_pixels": int(sum(v[0] for v in differences)),
            }
            for i in range(WARMUP):
                infer(raw[i % len(raw)], model, h, amp)
        torch.cuda.synchronize()
        # Alternate the first method across consecutive scans, keep each call synchronized.
        for j in range(REPEATS):
            for i, scan in enumerate(raw):
                for name in list(modes) if (i + j) % 2 == 0 else list(reversed(modes)):
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter_ns()
                    infer(scan, model, modes[name], amp)
                    torch.cuda.synchronize()
                    times[name].append((time.perf_counter_ns() - start) / 1e6)
                    peaks[name].append(torch.cuda.max_memory_allocated() / 2**20)
        for name in modes:
            key = name + "_" + dtype
            arrays[key + "_ms"] = np.asarray(times[name]).reshape(REPEATS, len(raw))
            data = report["paths"][key]
            data.update(latency(times[name]), peak_allocated_mib=max(peaks[name]))
            data["timing_le_30ms"] = data["p95_ms"] <= 30
            data["exact_cm_and_index"] = (
                data["changed_cm_frames"] == 0
                and data["projection_mismatch_pixels"] == 0
            )
    np.savez_compressed(folder / "timing.npz", **arrays)
    pilot.write(folder / "bench.json", report)
