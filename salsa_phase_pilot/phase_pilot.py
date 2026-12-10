"""Frozen SemanticSTF validation pilot for geometry-weighted azimuth phases."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


SEED42 = "07d1c9bf5d57c5f0654a529568e734dad9c392c622ff0c421a36be7689b8ce65"
METHODS = ("v2b", "shift4", "uniform", "geometry", "occupancy", "center_only","single_phase",
           "wrong_phase", "correct_if_available")


def phase_weight(ranges, mask, shift, *, use_depth=True):
    """Agreement of target return with two adjacent horizontal stride-4 lattice centers."""
    width = ranges.shape[-1]
    if width % 4:
        raise ValueError("Width must be divisible by total encoder stride 4")
    col = torch.arange(width, device=ranges.device)
    fraction = ((col + shift) % 4) / 4
    left = col - ((col + shift) % 4)
    weight = torch.zeros_like(ranges)
    for anchor, coeff in ((left, 1 - fraction), (left + 4, fraction)):
        idx = anchor % width
        distance = ranges[..., idx]
        scale = torch.maximum(distance, ranges).clamp_min(1)
        similarity = torch.exp(-((distance - ranges).abs() / scale) / 0.10) if use_depth else 1.0
        weight += coeff * mask[..., idx] * similarity
    return 0.1 + weight * mask


def choose_phase(weights):
    """Pick the phase with greatest total agreement on pixels where phases differ.

    Down-weighting identical weights has no effect on argmax; the spread gives
    proportionally more influence to the cells where a phase can matter.
    """
    spread = weights.amax(0) - weights.amin(0)
    return (weights * spread).sum(dim=(-2,-1)).argmax(0)


@torch.inference_mode()
def single_forward(model, x, mask):
    """Deployment candidate for one scan: input-only selection and one forward."""
    if x.shape[0] != 1:
        raise ValueError("single_forward expects one scan")
    ws = torch.stack([phase_weight(x[:,0],mask,s) for s in range(4)])
    s = int(choose_phase(ws).item())
    z,_ = model(x.roll(s,-1))
    return z.roll(-s,-1),s


@torch.inference_mode()
def proposals(model, x, mask):
    logits = []
    weights, occupancies = [], []
    for shift in range(5):
        z, _ = model(x.roll(shift, -1))
        logits.append(z.float().roll(-shift, -1))
        if shift < 4:
            weights.append(phase_weight(x[:, 0], mask, shift))
            occupancies.append(phase_weight(x[:, 0], mask, shift, use_depth=False))
    zs = torch.stack(logits[:4])
    ws = torch.stack(weights).unsqueeze(2)
    occ = torch.stack(occupancies).unsqueeze(2)
    # Select the prediction whose stride-4 center is exactly this column.
    # This is a geometry-free control; the rollout alignment has already been undone.
    col = torch.arange(x.shape[-1], device=x.device)
    exact_center = torch.stack([col.remainder(4) == (-s) % 4 for s in range(4)])
    exact_center = exact_center[:, None, None, None, :]
    scores = {"v2b": zs[0], "shift4": logits[4], "uniform": zs.mean(0),
              "geometry": (zs * ws).sum(0) / ws.sum(0),
              "occupancy": (zs * occ).sum(0) / occ.sum(0),
              "center_only": (zs * exact_center).sum(0),
              "wrong_phase": (zs * ws.roll(2, 0)).sum(0) / ws.sum(0)}
    selection = choose_phase(ws.squeeze(2))
    scores["single_phase"] = zs[selection,torch.arange(len(x),device=x.device)]
    return {k: s.argmax(1) for k, s in scores.items()}, zs.argmax(2)


def confusion(pred, truth, valid):
    return np.bincount(20 * pred[valid] + truth[valid], minlength=400).reshape(20, 20)


def score(cm):
    tp = cm.diagonal(axis1=-2, axis2=-1)
    union = cm.sum(-1) + cm.sum(-2) - tp
    return np.nanmean(np.divide(tp, union, out=np.full(tp.shape, np.nan), where=union > 0)[..., 1:], axis=-1)


def compare(cm, ref, seq):
    delta = score(cm) - score(ref)
    _, inv = np.unique(seq, return_inverse=True)
    n = np.bincount(inv)
    sums = np.bincount(inv, weights=delta)
    ix = np.random.default_rng(42).integers(len(n), size=(10000, len(n)))
    interval = np.quantile(sums[ix].sum(1) / n[ix].sum(1), [.025, .975])
    blank = ref[:, :, 19].sum(1) == 0
    return dict(F=float(score(cm).mean()), global_iou=float(score(cm.sum(0))),
                delta_F=float(delta.mean()), delta_global=float(score(cm.sum(0))-score(ref.sum(0))),
                sequence_delta_F_CI95=interval.tolist(), blank_sign_fp=int(cm[blank,19].sum()),
                sign_recall=float(cm[:,19,19].sum()/cm[:,:,19].sum()) if cm[:,:,19].sum() else None)


def decision(report):
    """Apply the original screening rule before interpreting depth specificity."""
    full, interior = report["full"], report["interior"]
    passed = (full["geometry"]["delta_F"] >= .010
              and full["geometry"]["delta_global"] > 0
              and all(full["geometry_vs_"+k]["delta_F"] >= .003
                      and interior["geometry_vs_"+k]["delta_F"] > 0
                      for k in ("uniform", "wrong_phase")))
    if not passed:
        return "STOP_CURRENT_FORMULA"
    controls = ("uniform", "wrong_phase", "occupancy", "center_only")
    if any(full["geometry_vs_"+k]["delta_F"] <= 0 for k in controls):
        return "DEPTH_SPECIFIC_GAIN_UNSUPPORTED"
    if any(full["geometry_vs_"+k]["sequence_delta_F_CI95"][0] <= 0 for k in controls):
        return "INCONCLUSIVE_SEQUENCE_INTERVAL"
    return "ELIGIBLE_FOR_FROZEN_REPLICATION"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "root", "weights", "reference", "out"):
        ap.add_argument("--"+name, type=Path, required=True)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()
    if hashlib.sha256(args.weights.read_bytes()).hexdigest() != SEED42:
        raise ValueError("Expected frozen V2b seed42 weights")
    sys.path.insert(0, str(args.source.resolve()))
    from models.salsa_full import SalsaNextLite
    from data import ShapeRangeViewDataset
    ds = ShapeRangeViewDataset(str(args.root), "dense_fog", "val", need_xyz=False)
    with np.load(args.reference, allow_pickle=False) as z:
        # The original seed-42 archive used a label rather than a file hash;
        # weight bytes above and all per-frame CM values below are independently checked.
        if str(z["weight_sha256"]) not in (SEED42,"v2b_s42") or set(ds.ids) != set(z["ids"]) or len(ds)!=78 or len(z["ids"])!=78:
            raise ValueError("Reference frame IDs or checkpoint mismatch")
        reference = dict(zip(z["ids"], z["cm"]))
        if not np.isclose(score(z["cm"]).mean(),0.33237729,rtol=0,atol=1e-6):
            raise ValueError("Unexpected seed42 reference F2")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = SalsaNextLite().to(args.device).eval()
    model.load_state_dict(torch.load(args.weights,map_location="cpu",weights_only=True),strict=True)
    full = {k: [] for k in METHODS}
    interior = {k: [] for k in METHODS}
    flips = []
    single_phase_matrices = []
    for fid, (x,y,m,_) in zip(ds.ids,ds,strict=True):
        pred, phase_preds = proposals(model,x[None].to(args.device),m[None].to(args.device))
        predictions = {k:v[0].cpu().numpy() for k,v in pred.items()}
        truth = y.numpy()
        valid = m.numpy() & (truth>0) & (truth<20)
        inner = valid.copy()
        inner[:,:256] = False
        inner[:,-256:] = False
        hit = (phase_preds[:,0].cpu().numpy()==truth).any(0)
        single_phase_matrices.append([confusion(v,truth,valid) for v in phase_preds[:,0].cpu().numpy()])
        predictions["correct_if_available"] = np.where(hit,truth,predictions["v2b"])
        for k,v in predictions.items():
            full[k].append(confusion(v,truth,valid))
            interior[k].append(confusion(v,truth,inner))
        if not np.array_equal(full["v2b"][-1], reference[fid]):
            raise ValueError(f"Baseline CM parity failed: {fid}; check source/precision before interpreting")
        flips.append(int(np.count_nonzero(inner & (predictions["shift4"]!=predictions["v2b"]))))
    seq = [f.rsplit("_",1)[0] for f in ds.ids]
    report = {"seed":42, "split":"dense_fog/val", "interior_shift4_flips":sum(flips)}
    all_arrays = {"ids":np.asarray(ds.ids),"seq":np.asarray(seq)}
    for region,rows in (("full",full),("interior",interior)):
        matrices = {k:np.stack(v) for k,v in rows.items()}
        all_arrays.update({region+"_"+k:v for k,v in matrices.items()})
        report[region] = {k:compare(v,matrices["v2b"],seq) for k,v in matrices.items()}
        for control in ("uniform","wrong_phase","occupancy","center_only"):
            report[region]["geometry_vs_"+control] = compare(matrices["geometry"],matrices[control],seq)
    report["screen"] = decision(report)
    # True F2 upper bound for any selector that picks ONE complete phase per frame.
    # This bound does not apply to pixelwise fusion or to a retrained network.
    stacked = np.stack(single_phase_matrices)
    phase_scores = score(stacked)
    report["single_phase_frame_oracle_delta_F"] = float((phase_scores.max(1)-phase_scores[:,0]).mean())
    report["fixed_phase_F"] = phase_scores.mean(0).tolist()
    all_arrays["full_four_individual_phases"] = stacked
    report["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report["reference_sha256"] = hashlib.sha256(args.reference.read_bytes()).hexdigest()
    report["model_sha256"] = SEED42
    report["device"] = str(args.device)
    report["torch_version"] = str(torch.__version__)
    args.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.out/"frames.npz",**all_arrays)
    (args.out/"result.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(report["screen"], json.dumps(report["full"]["geometry_vs_uniform"]))


if __name__=="__main__":
    main()
