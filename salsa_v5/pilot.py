"""Train and score a frozen-backbone V5 pilot. Only dense_fog train and val are read."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from height import (
    VEG,
    TRUNK,
    ResidualHead,
    adjust_pair,
    apply_readout,
    height_evidence,
    mismatch,
)

SOURCE = Path(__file__).resolve().parents[1] / "salsa_v2"
sys.path.insert(0, str(SOURCE))
from data import ShapeRangeViewDataset  # noqa: E402
from models.salsa_full import SalsaNextLite  # noqa: E402
from metrics import frame_miou, global_miou, per_class_iou, tp_fp_fn_from_cm  # noqa: E402

WEIGHT_SHA = "07d1c9bf5d57c5f0654a529568e734dad9c392c622ff0c421a36be7689b8ce65"
SPLIT_SHA = "7f066d0919e2fb78f41a0b4b019be9af878292a882857e4e3ff0d32f8607d72e"
ARMS = ("d1", "mismatch", "height")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def cm(pred, truth):
    return np.bincount(20 * pred + truth, minlength=400).reshape(20, 20)


def summary(cms):
    matrix = cms.sum(0)
    return dict(
        F=frame_miou(cms),
        global_iou=global_miou(matrix)[0],
        iou=per_class_iou(matrix),
        counts=tp_fp_fn_from_cm(matrix),
    )


@torch.no_grad()
def extract_one(model, sample, fid, device, verify_head=None):
    x, y, mask, meta = sample
    if not torch.equal(meta["gather_ok"], mask):
        raise ValueError(f"Missing point index: {fid}")
    xyz = meta["xyz"][mask]
    if not torch.allclose(xyz.norm(dim=1), x[0][mask], atol=1e-4, rtol=1e-5):
        raise ValueError(f"Point index and range disagree: {fid}")
    logits, d1 = model.forward_with_d1(x[None].to(device))
    z = logits[0].cpu().permute(1, 2, 0)[mask]
    pred = z.argmax(1).numpy()
    target = y[mask].numpy()
    valid = (target > 0) & (target < 20)
    evidence, supported = height_evidence(
        xyz.numpy(), (z[:, TRUNK] - z[:, VEG]).numpy()
    )
    eligible = supported & np.isin(pred, (VEG, TRUNK))
    other, shuffled = mismatch(
        evidence[eligible], xyz.norm(dim=1).numpy()[eligible], fid
    )
    # Labels enter only when scoring or supervising the readout.
    take = eligible & valid
    data = dict(
        id=fid,
        base=cm(pred[valid], target[valid]),
        y=target[take],
        logits=z.numpy()[take],
        d1=d1[0].cpu().permute(1, 2, 0)[mask].numpy()[take],
        height=evidence[take],
        mismatch=other[valid[eligible]],
        shuffled=shuffled[valid[eligible]],
    )
    if verify_head is not None:
        out = apply_readout(
            logits[0], d1[0], meta["xyz"].to(device), mask.to(device), verify_head
        )
        data["direct"] = cm(
            out.argmax(0).cpu().numpy()[mask.numpy()][valid], target[valid]
        )
    return data


def features(row, arm):
    context = np.zeros_like(row["height"]) if arm == "d1" else row[arm]
    return torch.from_numpy(np.concatenate((row["d1"], context), axis=1))


def train_head(rows, arm, device):
    torch.manual_seed(42)
    head = ResidualHead().to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=1e-4)
    rng = np.random.default_rng(42)
    xs, ms, labels = [], [], []
    for row in rows:
        keep = np.isin(row["y"], (VEG, TRUNK))
        xs.append(features(row, arm)[keep])
        ms.append(
            torch.from_numpy((row["logits"][:, TRUNK] - row["logits"][:, VEG])[keep])
        )
        labels.append(torch.from_numpy((row["y"][keep] == TRUNK).astype(np.float32)))
    x, m, y = (torch.cat(values) for values in (xs, ms, labels))
    if not (0 < y.sum() < len(y)):
        raise ValueError("Missing train support for one of the two classes")
    history = []
    for _ in range(12):
        losses = []
        for indices in torch.from_numpy(rng.permutation(len(y))).split(16384):
            target = y[indices].to(device)
            margin = m[indices].to(device) + head(x[indices].to(device))
            loss = F.binary_cross_entropy_with_logits(margin, target)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
    return head.eval(), history


def recoverable(rows):
    matrices = []
    for row in rows:
        base = row["base"].copy()
        pred, y = row["logits"].argmax(1), row["y"]
        fix = (pred == VEG) & (y == TRUNK)
        base[VEG, TRUNK] -= int(fix.sum())
        base[TRUNK, TRUNK] += int(fix.sum())
        matrices.append(base)
    return np.stack(matrices)


@torch.no_grad()
def evaluate(rows, arm, head, device):
    cms, scores, truth = [], [], []
    changed = np.zeros((20, 20, 20), dtype=np.int64)
    for r in rows:
        z = torch.from_numpy(r["logits"]).to(device)
        old = z.argmax(1).cpu().numpy()
        out = adjust_pair(z, head(features(r, arm).to(device)))
        pred = out.argmax(1).cpu().numpy()
        target = r["y"]
        cms.append(r["base"] - cm(old, target) + cm(pred, target))
        np.add.at(changed, (old, pred, target), 1)
        # Score for crossing the strongest competing class, including third classes.
        strongest = torch.cat((out[:, :TRUNK], out[:, TRUNK + 1 :]), 1).amax(1)
        gap = (out[:, TRUNK] - strongest).cpu().numpy()
        scores.append(gap[old == VEG])
        truth.append(target[old == VEG])
    return np.stack(cms), np.concatenate(scores), np.concatenate(truth), changed


def recovery_curve(scores, truth):
    """Descriptive validation curve: complete tie groups only, no threshold fitting."""
    if len(scores) == 0:
        return np.zeros(1, dtype=int), np.zeros(1, dtype=int)
    order = np.argsort(-scores, kind="stable")
    end = np.r_[scores[order][1:] != scores[order][:-1], True]
    tp = np.r_[0, np.cumsum(truth[order] == TRUNK)[end]]
    fp = np.r_[0, np.cumsum(truth[order] == VEG)[end]]
    return tp, fp


def at_cost(scores, truth, budget):
    tp, fp = recovery_curve(scores, truth)
    idx = np.searchsorted(fp, budget, side="right") - 1
    return dict(recovered=int(tp[idx]), false_vegetation=int(fp[idx]))


def paired_delta(a, b, seq):
    diff = np.array([global_miou(x)[0] - global_miou(y)[0] for x, y in zip(a, b)])
    _, groups = np.unique(seq, return_inverse=True)
    sizes = np.bincount(groups)
    sums = np.bincount(groups, weights=diff)
    picks = np.random.default_rng(42).integers(len(sizes), size=(10000, len(sizes)))
    interval = np.quantile(sums[picks].sum(1) / sizes[picks].sum(1), [0.025, 0.975])
    return dict(
        delta_F=float(diff.mean()),
        sequence_CI95=interval.tolist(),
        delta_global=float(global_miou(a.sum(0))[0] - global_miou(b.sum(0))[0]),
    )


def run(args):
    split_path = args.root / "02_processed" / "splits" / "dense_fog_split.json"
    if sha(split_path) != SPLIT_SHA or sha(args.weights) != WEIGHT_SHA:
        raise ValueError(
            "Expected the frozen dense_fog split and V2b seed42 checkpoint"
        )
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = SalsaNextLite().eval().to(args.device)
    model.load_state_dict(
        torch.load(args.weights, map_location="cpu", weights_only=True), strict=True
    )
    val = ShapeRangeViewDataset(args.root, "dense_fog", "val", raw_root=args.raw_root)
    train = ShapeRangeViewDataset(
        args.root, "dense_fog", "train", raw_root=args.raw_root
    )
    if len(val) != 78 or len(train) != 403 or set(train.ids) & set(val.ids):
        raise ValueError("Split population or overlap mismatch")
    with np.load(args.reference, allow_pickle=False) as ref:
        if len(ref["ids"]) != 78 or set(ref["ids"]) != set(val.ids):
            raise ValueError("Validation ID mismatch")
        reference = dict(zip(ref["ids"], ref["cm"]))
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, fid in enumerate(val.ids):
        row = extract_one(model, val[i], fid, args.device)
        if not np.array_equal(row["base"], reference[fid]):
            raise ValueError(f"Frozen CM mismatch at {fid}")
        rows.append(row)
    base = np.stack([r["base"] for r in rows])
    seq = np.array([fid.rsplit("_", 1)[0] for fid in val.ids])
    train_sequences = {fid.rsplit("_", 1)[0] for fid in train.ids}
    clean = np.array([s not in train_sequences for s in seq])
    report = dict(
        seed=42,
        split="dense_fog/val",
        weights=WEIGHT_SHA,
        split_hash=SPLIT_SHA,
        code_sha256={
            f: sha(Path(__file__).parent / f) for f in ("pilot.py", "height.py")
        },
        device=str(args.device),
        torch_version=str(torch.__version__),
        reference_sha=sha(args.reference),
        v2b=summary(base),
        clean_frames=int(clean.sum()),
        n_sequences=len(set(seq)),
        eligible_points=sum(len(r["y"]) for r in rows),
        changed_donors=sum(int(r["shuffled"].sum()) for r in rows),
        supported_missed_trunk=sum(
            int(((r["y"] == TRUNK) & (r["logits"].argmax(1) == VEG)).sum())
            for r in rows
        ),
        missed_trunk=int(base[:, VEG, TRUNK].sum()),
        ideal_recovery=paired_delta(recoverable(rows), base, seq),
    )
    if not np.isclose(report["v2b"]["F"], 0.3323772933, atol=1e-6, rtol=0):
        raise ValueError("Reference F2 mismatch")
    write(args.out / "coverage.json", report)
    if report["ideal_recovery"]["delta_F"] < 0.005:
        report["decision"] = "STOP_TARGET_COVERAGE"
        np.savez_compressed(
            args.out / "frames.npz",
            ids=np.asarray(val.ids),
            seq=seq,
            v2b=base,
            ideal_recovery=recoverable(rows),
        )
        write(args.out / "result.json", report)
        return report
    train_rows = []
    for i, fid in enumerate(train.ids):
        train_rows.append(extract_one(model, train[i], fid, args.device))
        if (i + 1) % 50 == 0:
            print(f"Frozen training features: {i + 1}/{len(train)}", flush=True)
    matrices = {"v2b": base}
    arrays = {"ids": np.array(val.ids), "seq": seq}
    curves = {}
    report["arms"] = {}
    for arm in ARMS:
        head, history = train_head(train_rows, arm, args.device)
        torch.save(head.state_dict(), args.out / f"{arm}.pth")
        cms, margin, y, changed = evaluate(rows, arm, head, args.device)
        matrices[arm] = cms
        arrays[f"transitions_{arm}"] = changed
        curves[arm] = (margin, y)
        report["arms"][arm] = dict(
            **summary(cms),
            **paired_delta(cms, base, seq),
            training_loss=history,
            recovered=int(changed[VEG, TRUNK, TRUNK]),
            false_vegetation=int(changed[VEG, TRUNK, VEG]),
            clean_delta_F=frame_miou(cms[clean])-frame_miou(base[clean]) if clean.any() else None,
            reverse_harm=int(changed[TRUNK,VEG,TRUNK]),
            reverse_recovery=int(changed[TRUNK,VEG,VEG]),
        )
        if arm == "height":
            for i in (0, len(val) // 2, len(val) - 1):
                direct = extract_one(model, val[i], val.ids[i], args.device, head)[
                    "direct"
                ]
                if not np.array_equal(direct, cms[i]):
                    raise RuntimeError(f"Online/replay CM mismatch: {val.ids[i]}")
    old_logits = np.concatenate(
        [r["logits"][r["logits"].argmax(1) == VEG] for r in rows]
    )
    curves["logit_gap"] = (old_logits[:, TRUNK] - old_logits[:, VEG], curves["d1"][1])
    candidate = report["arms"]["height"]
    budget = candidate["false_vegetation"]
    report["at_candidate_cost"] = {
        k: at_cost(s, y, budget) for k, (s, y) in curves.items()
    }
    with (args.out / "recovery_curve.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["arm", "allowed_vegetation_errors", "actual_errors", "recovered_trunk"]
        )
        for arm, (scores, truth) in curves.items():
            tp, fp = recovery_curve(scores, truth)
            for limit in sorted(
                set([0, 10, 25, 50, 100, 250, 500, 1000, 2000, 5000, budget])
            ):
                i = np.searchsorted(fp, limit, side="right") - 1
                writer.writerow([arm, limit, fp[i], tp[i]])
    report["against_controls"] = {
        k: paired_delta(matrices["height"], matrices[k], seq)
        for k in ("d1", "mismatch")
    }
    beats = all(
        candidate["recovered"] > report["at_candidate_cost"][k]["recovered"]
        for k in ("d1", "mismatch", "logit_gap")
    )
    report["decision"] = "STOP_CURRENT_READOUT"
    if candidate["delta_F"] >= 0.005 and candidate["delta_global"] > 0 and beats:
        report["decision"] = "ELIGIBLE_FOR_REPLICATION"
        if candidate["sequence_CI95"][0] <= 0 or any(
            v["sequence_CI95"][0] <= 0 for v in report["against_controls"].values()
        ):
            report["decision"] = "INCONCLUSIVE_SEQUENCE_INTERVAL"
    if report["changed_donors"] == 0:
        report["decision"] = "INCONCLUSIVE_NO_DISTINCT_CONTROL"
    np.savez_compressed(args.out / "frames.npz", **arrays, **matrices)
    write(args.out / "result.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "weights", "reference", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    print(run(parser.parse_args())["decision"])
