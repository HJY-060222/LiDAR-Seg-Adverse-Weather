"""V6 seed-42 validation pilot. Only the matched readout heads are trained."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from evidence import (
    CLASSES,
    Readout,
    bounded_winners,
    donors,
    predict,
    scan_inputs,
    winners,
)

V2 = Path(__file__).resolve().parents[1] / "salsa_v2"
sys.path.insert(0, str(V2))
from data import ShapeRangeViewDataset  # noqa: E402
from models.salsa_full import SalsaNextLite  # noqa: E402
from metrics import frame_miou, global_miou, per_class_iou, tp_fp_fn_from_cm  # noqa: E402

WEIGHTS = "07d1c9bf5d57c5f0654a529568e734dad9c392c622ff0c421a36be7689b8ce65"
SPLIT = "7f066d0919e2fb78f41a0b4b019be9af878292a882857e4e3ff0d32f8607d72e"
ARMS = ("local", "mismatch", "point", "height")
SEED = 42
REFERENCE_F = 0.3323772933
REFERENCE_BLANK_FP = 808
EPOCHS = 12
BATCH = 8


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    part = path.with_suffix(".tmp")
    part.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8"
    )
    os.replace(part, path)


def confusion(pred, target):
    return np.bincount(pred * 20 + target, minlength=400).reshape(20, 20)


@torch.no_grad()
def extract(model, sample, fid, device, *, capacity=False):
    x, y, mask, meta = sample
    # The V2 dataset returns tensor x/y/mask but NumPy xyz and gather_ok.
    xyz = torch.as_tensor(meta["xyz"], dtype=torch.float32)
    ok = torch.as_tensor(meta["gather_ok"], dtype=torch.bool)
    if not torch.equal(ok, mask) or not torch.allclose(
        xyz[mask].norm(dim=1), x[0][mask], rtol=1e-5, atol=1e-4
    ):
        raise ValueError(
            f"{fid}: missing or inconsistent xyz; verify point_idx and the original .bin"
        )
    logits, d1 = model.forward_with_d1(x[None].to(device))
    if not torch.isfinite(logits).all():
        raise ValueError(f"{fid}: nonfinite logits")
    fields = scan_inputs(logits[0], d1[0], xyz, mask, with_control=True)
    fields = {k: v.cpu().numpy() for k, v in fields.items()}
    donor = donors(fields["votes"], fields["distance"], fid)
    # Compute both features and their permutation before applying the scoring mask.
    idx = fields["index"]
    truth = y.numpy().reshape(-1)
    valid = mask.numpy().reshape(-1) & (truth > 0) & (truth < 20)
    pred = logits[0].argmax(0).cpu().numpy().reshape(-1)
    selected = valid[idx]
    active = idx[selected]
    baseline = confusion(pred[valid], truth[valid])
    fixed = baseline - confusion(pred[active], truth[active])
    votes = fields["point"] if capacity else fields["votes"]
    # Counts and ranking operate on raw returns. Only scoring may see GT validity.
    use = np.ones(len(idx), dtype=bool) if capacity else selected
    return dict(
        fid=fid,
        baseline=baseline,
        fixed=fixed,
        allowed=fields["allowed"],
        old=pred[active],
        truth=truth[active],
        selected=selected if capacity else np.ones(len(active), dtype=bool),
        local=fields["local"][use],
        base=fields["base"][use],
        point=fields["point"][use],
        height=fields["votes"][use],
        mismatch=votes[donor[use]],
    )


def tensors(row, arm, device):
    context = np.zeros_like(row["height"]) if arm == "local" else row[arm]
    return tuple(
        torch.from_numpy(x).to(device) for x in (row["local"], context, row["base"])
    )


def frame_loss(scores, truth, fixed):
    """Soft per-frame Jaccard including immutable pixels and all competing negatives."""
    labels = torch.tensor(CLASSES, device=scores.device)
    gt = (truth[:, None] == labels).float()
    prob = scores.softmax(1)
    hits = gt.sum(0)
    ce = -(gt * scores.log_softmax(1)).sum() / hits.sum().clamp_min(1)
    frozen_tp = fixed.diagonal()[labels]
    inter = frozen_tp + (gt * prob).sum(0)
    total_gt = fixed.sum(0)[labels] + hits
    union = total_gt + fixed.sum(1)[labels] + prob.sum(0) - inter
    # Only GT-present classes contribute; an absent class can still incur CE competition.
    present = (total_gt > 0).float()
    jaccard = (
        (1 - inter / union.clamp_min(1)) * present
    ).sum() / present.sum().clamp_min(1)
    return ce + 0.5 * jaccard


def allocation_loss(scores, truth, base):
    """Loss-augmented top-k regret, with the same competition as bounded_winners.

    k uses only the supervised part of the training scan. At inference, the
    count constraint uses the complete raw support and no labels.
    """
    terms = []
    old = base.argmax(1)
    for c in range(1, len(CLASSES)):
        positive = truth == CLASSES[c]
        k = int(torch.minimum((old == c).sum(), positive.sum()).item())
        if k == 0:
            continue
        gain = scores[:, c] - scores[:, 0]
        correct = gain[positive].topk(k).values
        augmented = (gain + (~positive).float() * 0.5).topk(k).values
        terms.append((augmented - correct).mean())
    return torch.stack(terms).mean() if terms else scores.sum() * 0


def fit(rows, arm, device, *, rank=False, seed=SEED):
    torch.manual_seed(seed)
    model = Readout().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
    order = np.random.default_rng(seed)
    history = []
    for _ in range(EPOCHS):
        losses = []
        indices = order.permutation(len(rows))
        for j in range(0, len(rows), BATCH):
            opt.zero_grad(set_to_none=True)
            batch = []
            for i in indices[j : j + BATCH]:
                row = rows[i]
                if not len(row["truth"]):
                    continue
                inputs = tensors(row, arm, device)
                selected = torch.as_tensor(row["selected"], device=device)
                # Match V6's supervised matrix dimensions even when raw echoes
                # also include unlabeled returns. Inference sees the entire scan.
                z = model(*(value[selected] for value in inputs))
                y = torch.as_tensor(row["truth"], device=device)
                fixed = torch.as_tensor(
                    row["fixed"], device=device, dtype=torch.float32
                )
                objective = frame_loss(z, y, fixed)
                if rank:
                    objective = objective + 0.10 * allocation_loss(
                        z, y, inputs[2][selected]
                    )
                batch.append(objective)
            if not batch:
                continue
            loss = torch.stack(batch).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{arm}: nonfinite loss")
            loss.backward()
            opt.step()
            losses.append(loss.item())
        if not losses:
            raise ValueError("No supervised updates")
        history.append(float(np.mean(losses)))
    return model.eval(), history


def oracle(row):
    allowed = np.asarray(CLASSES)[row["allowed"]]
    pred = np.where(np.isin(row["truth"], allowed), row["truth"], row["old"])
    return row["fixed"] + confusion(pred, row["truth"])


@torch.no_grad()
def evaluate(rows, head, arm, device, guard=True, *, bounded=False):
    matrices = []
    changes = np.zeros((20, 20, 20), dtype=np.int64)
    for row in rows:
        inputs = tensors(row, arm, device)
        scores = head(*inputs)
        allowed = torch.as_tensor(row["allowed"], device=device)
        if not guard:
            allowed = torch.ones_like(allowed)
        raw = (
            bounded_winners(scores, inputs[2], allowed)
            if bounded
            else winners(scores, allowed)
        )
        if bounded:
            labels = torch.tensor(CLASSES, device=device)
            before = labels[inputs[2].argmax(1)]
            after_counts = (raw[:, None] == labels[1:]).sum(0)
            before_counts = (before[:, None] == labels[1:]).sum(0)
            if (after_counts > before_counts).any():
                raise RuntimeError(f"Raw count limit violated on {row['fid']}")
        pred = raw.cpu().numpy()[row["selected"]]
        if guard and not np.isin(pred, np.asarray(CLASSES)[row["allowed"]]).all():
            raise RuntimeError("A prediction escaped the original scan vocabulary")
        matrices.append(row["fixed"] + confusion(pred, row["truth"]))
        np.add.at(changes, (row["old"], pred, row["truth"]), 1)
    return np.stack(matrices), changes


def write_comparison(path, report):
    """Keep event counts and image-level means in separate columns."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "model",
                "frame_miou",
                "delta_frame",
                "global_miou",
                "delta_global",
                "class_id",
                "iou",
                "tp",
                "fp",
                "fn",
                "blank_frames",
                "blank_fp_pixels_total",
                "blank_frames_with_fp",
            ]
        )
        for name, arm in report["arms"].items():
            for c in CLASSES:
                counts = arm["counts"][c]
                blank = arm["blank"][c]
                writer.writerow(
                    [
                        name,
                        arm["F"],
                        arm["delta_F"],
                        arm["global_iou"],
                        arm["delta_global"],
                        c,
                        arm["iou"][c],
                        counts["tp"],
                        counts["fp"],
                        counts["fn"],
                        blank["frames"],
                        blank["fp_pixels"],
                        blank["trigger_frames"],
                    ]
                )


def delta(cms, reference, seq):
    if not np.array_equal(cms.sum(1), reference.sum(1)):
        raise ValueError("Frame-level ground truth changed")
    diff = np.array(
        [global_miou(a)[0] - global_miou(b)[0] for a, b in zip(cms, reference)]
    )
    _, idx = np.unique(seq, return_inverse=True)
    counts = np.bincount(idx)
    sums = np.bincount(idx, weights=diff)
    draws = np.random.default_rng(SEED).integers(len(counts), size=(10000, len(counts)))
    ci = np.quantile(sums[draws].sum(1) / counts[draws].sum(1), [0.025, 0.975])
    return dict(
        delta_F=float(diff.mean()),
        delta_global=global_miou(cms.sum(0))[0] - global_miou(reference.sum(0))[0],
        sequence_F_CI95=ci.tolist(),
        wins=int((diff > 0).sum()),
        losses=int((diff < 0).sum()),
    )


def summarize(cms, base, seq, clean):
    total = cms.sum(0)
    out = dict(
        F=frame_miou(cms),
        global_iou=global_miou(total)[0],
        iou=per_class_iou(total),
        counts=tp_fp_fn_from_cm(total),
        blank={},
        **delta(cms, base, seq),
    )
    out["clean_delta_F"] = (
        frame_miou(cms[clean]) - frame_miou(base[clean]) if clean.any() else None
    )
    for c in CLASSES:
        blank = cms[:, :, c].sum(1) == 0
        fp = cms[blank, c].sum(1)
        out["blank"][c] = dict(
            frames=int(blank.sum()),
            fp_pixels=int(fp.sum()),
            trigger_frames=int((fp > 0).sum()),
        )
    return out


def verdict(report):
    result = report["arms"]["height"]
    controls = report["height_minus"]
    if not report["different_contexts"]:
        return "INCONCLUSIVE_NO_DISTINCT_CONTROL"
    if result["delta_F"] < 0.005 or result["delta_global"] <= 0:
        return "STOP_ACCURACY"
    if any(controls[k]["delta_F"] <= 0 for k in ("local", "mismatch")):
        return "STOP_NO_CONTEXT_GAIN"
    if controls["point"]["delta_F"] <= 0:
        return "BAND_WEIGHTING_UNSUPPORTED"
    if any(
        result["blank"][c]["fp_pixels"] > report["arms"]["v2b"]["blank"][c]["fp_pixels"]
        for c in (16, 19)
    ):
        return "HOLD_BLANK_FP"
    if (
        min(
            result["sequence_F_CI95"][0],
            *(
                controls[k]["sequence_F_CI95"][0]
                for k in ("local", "mismatch", "point")
            ),
        )
        <= 0
    ):
        return "INCONCLUSIVE_SEQUENCE_INTERVAL"
    return "ELIGIBLE_FOR_REPLICATION"


def capacity_verdict(report):
    primary = report["arms"]["rank_cap"]
    base = report["arms"]["v2b"]
    controls = report["rank_cap_minus"]
    if not report["different_contexts"]:
        return "INCONCLUSIVE_NO_DISTINCT_CONTROL"
    if primary["delta_F"] < 0.005 or primary["delta_global"] <= 0:
        return "STOP_ACCURACY"
    if any(
        primary["blank"][c]["fp_pixels"] > base["blank"][c]["fp_pixels"]
        for c in (16, 19)
    ):
        return "HOLD_BLANK_FP"
    if any(
        controls[k]["delta_F"] <= 0
        for k in ("point", "point_cap", "shuffled_cap", "local_cap")
    ):
        return "STOP_NO_INCREMENT"
    if (
        min(
            primary["sequence_F_CI95"][0],
            *(
                controls[k]["sequence_F_CI95"][0]
                for k in ("point", "point_cap", "shuffled_cap", "local_cap")
            ),
        )
        <= 0
    ):
        return "INCONCLUSIVE_SEQUENCE_INTERVAL"
    return "ELIGIBLE_FOR_REPLICATION"


def verify_replay(model, head, val, expected, device, *, capacity):
    for i in (0, 39, 77):
        x, y, m, meta = val[i]
        direct = (
            predict(model, head, x.to(device), meta["xyz"], m, capacity=capacity)
            .cpu()
            .numpy()
        )
        valid = m.numpy() & (y.numpy() > 0) & (y.numpy() < 20)
        if not np.array_equal(confusion(direct[valid], y.numpy()[valid]), expected[i]):
            raise ValueError(f"Direct/cached mismatch {val.ids[i]}")


def capacity_trial(args, model, val, rows, train_rows, arrays, report, seq, clean):
    # Same initialization and frame order. Each fitted model has just 1,972 parameters.
    arms = (
        ("point", "point", False),
        ("local", "local", True),
        ("shuffled", "mismatch", True),
        ("rank", "point", True),
    )
    report["history"] = {}
    for name, feature, rank in arms:
        start = time.monotonic()
        head, losses = fit(train_rows, feature, args.device, rank=rank)
        torch.save(head.state_dict(), args.out / f"{name}.pth")
        report["history"][name] = dict(loss=losses, seconds=time.monotonic() - start)
        for bounded in (False, True):
            arm = name + "_cap" if bounded else name
            cms, changes = evaluate(rows, head, feature, args.device, bounded=bounded)
            np.testing.assert_array_equal(
                cms.sum(0) - arrays["v2b"].sum(0), changes.sum(0) - changes.sum(1)
            )
            arrays[arm] = cms
            arrays["transitions_" + arm] = changes
            report["arms"][arm] = summarize(cms, arrays["v2b"], seq, clean)
            metrics = report["arms"][arm]
            print(
                f"{arm}: F={metrics['F']:.6f} dF={metrics['delta_F']:+.6f}", flush=True
            )
        if name == "rank":
            verify_replay(
                model, head, val, arrays["rank_cap"], args.device, capacity=True
            )
    report["rank_cap_minus"] = {
        k: delta(arrays["rank_cap"], arrays[k], seq)
        for k in ("point", "point_cap", "rank", "local_cap", "shuffled_cap")
    }
    # Paired difference of per-frame confusion counts, not an estimate of
    # physical objects. Count any extra foreground-to-vegetation fallback.
    report["cap_effect"] = {}
    for arm in ("rank", "point", "local", "shuffled"):
        before = arrays[arm]
        after = arrays[arm + "_cap"]
        report["cap_effect"][arm] = {
            "delta": delta(after, before, seq),
            "changed_frames": int(np.any(after != before, axis=(1, 2)).sum()),
            "fallback_pixels": int((after[:, 15, :] - before[:, 15, :]).sum()),
        }
    report["decision"] = capacity_verdict(report)


def run(args):
    capacity = getattr(args, "capacity", False)
    split = args.root / "02_processed" / "splits" / "dense_fog_split.json"
    if sha(split) != SPLIT or sha(args.weights) != WEIGHTS:
        raise ValueError("Frozen seed 42 split or weight SHA mismatch")
    with np.load(args.reference, allow_pickle=False) as z:
        matrices = z["cm"] if "cm" in z else z["v2b"]
        if len(z["ids"]) != 78 or matrices.shape != (78, 20, 20):
            raise ValueError("Expected 78 reference frames")
        ref = dict(zip(z["ids"], matrices))
    val = ShapeRangeViewDataset(args.root, "dense_fog", "val", raw_root=args.raw_root)
    train = ShapeRangeViewDataset(
        args.root, "dense_fog", "train", raw_root=args.raw_root
    )
    if (
        len(train) != 403
        or len(val) != 78
        or set(val.ids) != set(ref)
        or set(train.ids) & set(val.ids)
    ):
        raise ValueError("Unexpected train/val split or reference")
    seq = np.array([fid.rsplit("_", 1)[0] for fid in val.ids])
    train_seq = {fid.rsplit("_", 1)[0] for fid in train.ids}
    clean = np.array([s not in train_seq for s in seq])
    if len(set(seq)) != 21 or clean.sum() != 11:
        raise ValueError("Unexpected sequence IDs")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = SalsaNextLite().to(args.device).eval().requires_grad_(False)
    model.load_state_dict(
        torch.load(args.weights, map_location="cpu", weights_only=True), strict=True
    )
    args.out.mkdir(parents=True, exist_ok=False)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    rows = []
    for i, fid in enumerate(val.ids):
        row = extract(model, val[i], fid, args.device, capacity=capacity)
        if not np.array_equal(row["baseline"], ref[fid]):
            raise ValueError(f"{fid}: frozen baseline CM mismatch")
        rows.append(row)
    base = np.stack([r["baseline"] for r in rows])
    ideal = np.stack([oracle(r) for r in rows])
    report = dict(
        seed=SEED,
        variant="v6.1_capacity" if capacity else "v6_original",
        split="dense_fog val",
        test_access=False,
        weights_sha256=WEIGHTS,
        split_sha256=SPLIT,
        reference_sha256=sha(args.reference),
        torch=str(torch.__version__),
        device=args.device,
        clean_frames=int(clean.sum()),
        sequence_count=len(set(seq)),
        code={
            name: sha(Path(__file__).with_name(name))
            for name in ("pilot.py", "evidence.py")
        },
        eligible=sum(len(r["old"]) for r in rows),
        different_contexts=sum(
            int(
                (r["point" if capacity else "height"] != r["mismatch"])[r["selected"]]
                .any(1)
                .sum()
            )
            for r in rows
        ),
        arms={"v2b": summarize(base, base, seq, clean)},
        ideal=delta(ideal, base, seq),
    )
    baseline = report["arms"]["v2b"]
    if (
        not np.isclose(baseline["F"], REFERENCE_F, rtol=0, atol=1e-6)
        or baseline["blank"][19]["fp_pixels"] != REFERENCE_BLANK_FP
    ):
        raise ValueError("Unexpected V2b baseline")
    write(args.out / "coverage.json", report)
    arrays = dict(ids=np.asarray(val.ids), seq=seq, v2b=base, ideal=ideal)
    if report["ideal"]["delta_F"] < 0.005 or report["different_contexts"] == 0:
        report["decision"] = (
            "STOP_COVERAGE"
            if report["ideal"]["delta_F"] < 0.005
            else "INCONCLUSIVE_NO_DISTINCT_CONTROL"
        )
    else:
        train_rows = []
        for i, fid in enumerate(train.ids):
            train_rows.append(
                extract(model, train[i], fid, args.device, capacity=capacity)
            )
            if (i + 1) % 50 == 0:
                print(f"Frozen backbone {i + 1}/403", flush=True)
        report["history"] = {}
        if capacity:
            capacity_trial(
                args, model, val, rows, train_rows, arrays, report, seq, clean
            )
        else:
            original_trial(
                args, model, val, rows, train_rows, arrays, report, seq, clean
            )
    if args.device == "cuda":
        report["peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        report["device_name"] = torch.cuda.get_device_name()
    np.savez_compressed(args.out / "frames.npz", **arrays)
    write_comparison(args.out / "comparison.csv", report)
    write(args.out / "result.json", report)
    return report


def original_trial(args, model, val, rows, train_rows, arrays, report, seq, clean):
    base = arrays["v2b"]
    for arm in ARMS:
        start = time.monotonic()
        head, losses = fit(train_rows, arm, args.device)
        torch.save(head.state_dict(), args.out / f"{arm}.pth")
        report["history"][arm] = dict(loss=losses, seconds=time.monotonic() - start)
        modes = [(arm, True)]
        if arm == "height":
            modes.append(("unguarded", False))
        for name, guard in modes:
            cms, changes = evaluate(rows, head, arm, args.device, guard)
            arrays[name] = cms
            arrays["transitions_" + name] = changes
            report["arms"][name] = summarize(cms, base, seq, clean)
        if arm == "height":
            verify_replay(
                model, head, val, arrays["height"], args.device, capacity=False
            )
    report["height_minus"] = {
        k: delta(arrays["height"], arrays[k], seq)
        for k in ("local", "mismatch", "point", "unguarded")
    }
    report["decision"] = verdict(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "weights", "reference", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument(
        "--capacity", action="store_true", help="Run the V6.1 point allocation trial"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    print(run(parser.parse_args())["decision"])
