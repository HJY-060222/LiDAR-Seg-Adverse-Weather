"""V6.2 dense-fog train/validation confirmation on frozen V2b."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

import pilot as v6
from evidence import CLASSES, Readout, winners
from point62 import decisions, predict_scan

SEEDS = (42, 123, 2024)
WEIGHTS = {
    42: v6.WEIGHTS,
    123: "0dd98e6d074b7beed9c4f09032a5238cd96bbf5bb17a0b8ba9268ea7942de3c6",
    2024: "86bb9fea9c153009a29d619f0f7333d7015430758e8181800f4fa9aa5a1cfc4e",
}
METHODS = ("point", "point_cap", "supported", "matched", "permuted")
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "salsa_v2" / "outputs"
REPLAY_42 = {"point": 0.337095, "point_cap": 0.336092}
REFERENCE_F = {42: 0.3323773, 123: 0.3186234, 2024: 0.3276688}


def input_paths(args, seed):
    folder = args.weights_root / f"v2b_seed{seed}"
    ckpt = folder / f"best_full_lovasz_v2b_s{seed}.pth"
    name = f"val_cm_full_lovasz_v2b_s{seed}.npz"
    candidates = (
        [args.reference_dir / name]
        if args.reference_dir
        else [folder / name, args.weights_root / name]
    )
    ref = next((f for f in candidates if f.is_file()), None)
    if ref is None:
        raise FileNotFoundError(
            f"Missing {name}. Pass --reference-dir pointing to the archived three V2b CM files."
        )
    if v6.sha(ckpt) != WEIGHTS[seed]:
        raise ValueError(f"Wrong seed {seed} checkpoint: {ckpt}")
    return ckpt, ref


def reference_by_id(path, seed, ids):
    with np.load(path, allow_pickle=False) as data:
        hashes = {WEIGHTS[seed]}
        if seed == 42:
            hashes.add("v2b_s42")
        if str(data["weight_sha256"]) not in hashes:
            raise ValueError(f"Unexpected checkpoint metadata for {seed}")
        if len(data["ids"]) != len(ids) or set(data["ids"]) != set(ids):
            raise ValueError("Validation IDs or population differ")
        if data["cm"].shape != (len(ids), 20, 20):
            raise ValueError("Bad reference matrix shape")
        mapping = dict(zip(data["ids"], data["cm"]))
        cm = np.stack([mapping[fid] for fid in ids])
        if not np.isclose(v6.frame_miou(cm), REFERENCE_F[seed], atol=1e-6, rtol=0):
            raise ValueError(f"Reference score mismatch for {seed}")
        return cm


def point_head(args, seed, model, train, folder):
    if seed == 42 and args.point42 is not None:
        head = Readout()
        head.load_state_dict(
            torch.load(args.point42, map_location="cpu", weights_only=True), strict=True
        )
        if not all(torch.isfinite(p).all() for p in head.parameters()):
            raise ValueError("Nonfinite archived point weights")
        info = dict(source="V6.1 point.pth", source_sha256=v6.sha(args.point42))
        head = head.eval().to(args.device)
    else:
        rows = []
        for i, fid in enumerate(train.ids):
            row = v6.extract(model, train[i], fid, args.device, capacity=True)
            # Only point features enter training. Release unused controls promptly.
            rows.append(
                {
                    k: row[k]
                    for k in ("local", "point", "base", "selected", "truth", "fixed")
                }
            )
            if (i + 1) % 50 == 0:
                print(f"seed {seed}: frozen backbone {i + 1}/{len(train)}", flush=True)
        head, losses = v6.fit(rows, "point", args.device, seed=seed)
        info = dict(source="matched training", loss=losses)
    torch.save(head.state_dict(), folder / "point.pth")
    return head, info


@torch.no_grad()
def evaluate(rows, head, device):
    matrices = {name: [] for name in METHODS}
    transitions = {name: np.zeros((20, 20, 20), dtype=np.int64) for name in METHODS}
    diagnostics = dict(
        changed_contexts=0,
        release_by_class={c: 0 for c in CLASSES[1:]},
        differing_assignments=0,
        eligible_scored=0,
    )
    for row in rows:
        local, point, base = v6.tensors(row, "point", device)
        allowed = torch.as_tensor(row["allowed"], device=device)
        score = head(local, point, base)
        if not torch.isfinite(score).all():
            raise ValueError(f"Nonfinite head scores at {row['fid']}")
        outputs = decisions(score, base, allowed, point)
        wrong = torch.as_tensor(row["mismatch"], device=device)
        outputs["permuted"] = winners(head(local, wrong, base), allowed)
        labels = torch.tensor(CLASSES, device=device)
        old = labels[base.argmax(1)]
        for c in CLASSES[1:]:
            counts = {
                name: int((output == c).sum()) for name, output in outputs.items()
            }
            if counts["supported"] != counts["matched"] or counts["point_cap"] > int(
                (old == c).sum()
            ):
                raise ValueError(f"Invalid per-class budget at {row['fid']}, class {c}")
            diagnostics["release_by_class"][c] += (
                counts["supported"] - counts["point_cap"]
            )
        selected = row["selected"]
        diagnostics["changed_contexts"] += int(
            (row["point"] != row["mismatch"])[selected].any(1).sum()
        )
        diagnostics["eligible_scored"] += len(row["old"])
        diagnostics["differing_assignments"] += int(
            (outputs["supported"] != outputs["matched"]).cpu().numpy()[selected].sum()
        )
        for name, output in outputs.items():
            pred = output.cpu().numpy()[selected]
            matrices[name].append(row["fixed"] + v6.confusion(pred, row["truth"]))
            np.add.at(transitions[name], (row["old"], pred, row["truth"]), 1)
    base = np.stack([r["baseline"] for r in rows])
    arrays = dict(v2b=base)
    for name, stack in matrices.items():
        cm = np.stack(stack)
        t = transitions[name]
        np.testing.assert_array_equal(cm.sum(1), base.sum(1))
        np.testing.assert_array_equal(cm.sum(0) - base.sum(0), t.sum(0) - t.sum(1))
        arrays[name] = cm
        arrays["transitions_" + name] = t
    return arrays, diagnostics


def one_seed(args, seed, files, reference, train, val, seq, clean, folder):
    ckpt, ref = files
    model = v6.SalsaNextLite().to(args.device).eval().requires_grad_(False)
    model.load_state_dict(
        torch.load(ckpt, map_location="cpu", weights_only=True), strict=True
    )
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    rows = []
    for i, fid in enumerate(val.ids):
        row = v6.extract(model, val[i], fid, args.device, capacity=True)
        if not np.array_equal(row["baseline"], reference[i]):
            raise ValueError(f"Seed {seed}: frozen baseline mismatch at {fid}")
        rows.append(row)
    head, info = point_head(args, seed, model, train, folder)
    arrays, diag = evaluate(rows, head, args.device)
    for i in (0, len(val) // 2, len(val) - 1):
        x, y, mask, meta = val[i]
        direct = predict_scan(model, head, x.to(args.device), meta["xyz"], mask)
        valid = mask.numpy() & (y.numpy() > 0) & (y.numpy() < 20)
        for name, output in direct.items():
            np.testing.assert_array_equal(
                v6.confusion(output.cpu().numpy()[valid], y.numpy()[valid]),
                arrays[name][i],
                err_msg=f"Online replay {val.ids[i]} / {name}",
            )
    report = dict(
        seed=seed,
        test_access=False,
        training=info,
        weight_sha256=v6.sha(ckpt),
        reference_sha256=v6.sha(ref),
        diagnostics=diag,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20
        if args.device == "cuda"
        else None,
        arms={
            name: v6.summarize(arrays[name], reference, seq, clean)
            for name in ("v2b", *METHODS)
        },
    )
    if seed == 42:
        for arm, expected in REPLAY_42.items():
            if abs(report["arms"][arm]["F"] - expected) > 5e-5:
                raise ValueError(
                    f"Seed 42 {arm} fails V6.1 replay: {report['arms'][arm]['F']}; check point.pth"
                )
    np.savez_compressed(
        folder / "frames.npz", **arrays, ids=np.asarray(val.ids), seq=seq, clean=clean
    )
    v6.write_comparison(folder / "comparison.csv", report)
    v6.write(folder / "result.json", report)


def stats(cm):
    tp = cm.diagonal(axis1=-2, axis2=-1)
    union = cm.sum(-1) + cm.sum(-2) - tp
    return tp[..., 1:], union[..., 1:]


def mean_iou(tp, union):
    ratio = np.divide(tp, union, out=np.zeros_like(tp, dtype=float), where=union > 0)
    return ratio.sum(-1) / np.maximum((union > 0).sum(-1), 1)


def paired(candidate, reference, seq, clean, *, repeats=10000):
    """[seed, frame, prediction, truth]; use the same sampled scans for every seed."""
    if not np.array_equal(candidate.sum(2), reference.sum(2)):
        raise ValueError("Truth changed between methods")
    a, b = stats(candidate), stats(reference)
    frame_diff = mean_iou(*a) - mean_iou(*b)
    global_diff = mean_iou(*(x.sum(1) for x in a)) - mean_iou(*(x.sum(1) for x in b))
    per_seed = frame_diff.mean(1)
    loo = [
        float(frame_diff[:, seq != g].mean())
        for g in np.unique(seq)
        if (seq != g).any()
    ]
    result = dict(
        loso_min_delta_F=min(loo) if loo else None,
        delta_F=float(per_seed.mean()),
        delta_global=float(global_diff.mean()),
        by_seed_F=per_seed.tolist(),
        by_seed_global=global_diff.tolist(),
        clean_delta_F=float(frame_diff[:, clean].mean()) if clean.any() else None,
        seed_sd_F=float(per_seed.std(ddof=1)),
        seed_sd_global=float(global_diff.std(ddof=1)),
    )
    # Linear sufficient statistics for each draw. Recompute IoU BEFORE averaging seeds.
    values = np.stack((*a, *b), axis=2).transpose(1, 0, 2, 3)
    for label, groups in (("frame", np.arange(len(seq))), ("sequence", seq)):
        _, index = np.unique(groups, return_inverse=True)
        sizes = np.bincount(index)
        sums = np.bincount(index, weights=frame_diff.mean(0))
        blocks = np.zeros((len(sizes), *values.shape[1:]), float)
        np.add.at(blocks, index, values)
        rng = np.random.default_rng(20261214)
        f_draws, g_draws = [], []
        for start in range(0, repeats, 256):
            weights = rng.multinomial(
                len(sizes),
                np.full(len(sizes), 1 / len(sizes)),
                size=min(256, repeats - start),
            )
            f_draws.extend((weights @ sums) / (weights @ sizes))
            totals = (weights @ blocks.reshape(len(sizes), -1)).reshape(
                len(weights), *blocks.shape[1:]
            )
            g_draws.extend(
                (
                    mean_iou(totals[:, :, 0], totals[:, :, 1])
                    - mean_iou(totals[:, :, 2], totals[:, :, 3])
                ).mean(1)
            )
        result[label + "_F_CI95"] = np.quantile(f_draws, [0.025, 0.975]).tolist()
        result[label + "_global_CI95"] = np.quantile(g_draws, [0.025, 0.975]).tolist()
    return result


def conclusion(all_seeds, replication):
    if all_seeds["delta_F"] <= 0 or all_seeds["delta_global"] <= 0:
        return "NO_JOINT_GAIN"
    if replication["delta_F"] <= 0 or replication["delta_global"] <= 0:
        return "NOT_REPLICATED_ON_NEW_SEEDS"
    if min(*replication["by_seed_F"], *replication["by_seed_global"]) <= 0:
        return "MIXED_NEW_SEEDS"
    if (
        min(
            all_seeds[key][0]
            for key in (
                "sequence_F_CI95",
                "sequence_global_CI95",
                "frame_F_CI95",
                "frame_global_CI95",
            )
        )
        <= 0
    ):
        return "POSITIVE_BUT_UNCERTAIN"
    return "POSITIVE_VALIDATION_EVIDENCE"


def aggregate(folder, clean, seq, ids):
    arrays = {name: [] for name in ("v2b", *METHODS)}
    for seed in SEEDS:
        with np.load(folder / f"s{seed}" / "frames.npz", allow_pickle=False) as data:
            if not (
                np.array_equal(ids, data["ids"])
                and np.array_equal(seq, data["seq"])
                and np.array_equal(clean, data["clean"])
            ):
                raise ValueError("Physical frame, split or sequence mismatch")
            for name in arrays:
                cm = data[name]
                if not np.array_equal(cm.sum(1), data["v2b"].sum(1)):
                    raise ValueError(f"Truth mismatch {seed}/{name}")
                arrays[name].append(cm)
    stacked = {k: np.stack(v) for k, v in arrays.items()}
    baseline = stacked["v2b"]
    for other in baseline[1:]:
        np.testing.assert_array_equal(other.sum(1), baseline[0].sum(1))
    comparisons = {}
    for left, right in (
        ("point", "v2b"),
        ("point_cap", "v2b"),
        ("point_cap", "point"),
        ("point", "permuted"),
        ("supported", "point"),
        ("supported", "point_cap"),
        ("supported", "matched"),
        ("supported", "v2b"),
    ):
        a, b = stacked[left], stacked[right]
        result = paired(a, b, seq, clean)
        new = paired(a[1:], b[1:], seq, clean)
        comparisons[f"{left}_vs_{right}"] = dict(
            all_seeds=result, new_seeds=new, evidence=conclusion(result, new)
        )
    totals = {}
    for name, c in stacked.items():
        totals[name] = dict(
            F=mean_iou(*stats(c)).mean(1).tolist(),
            global_iou=mean_iou(*stats(c.sum(1))).tolist(),
        )
        total = c.sum(1)
        tp, unions = stats(total)
        full_tp, full_unions = stats(baseline.sum(1))
        # Keep confusion costs but exclude the sign IoU term itself.
        included = full_unions[:, :-1] > 0
        excl = mean_iou(tp[:, :-1] * included, unions[:, :-1] * included)
        ref_excl = mean_iou(full_tp[:, :-1], full_unions[:, :-1])
        totals[name]["excl_sign_delta"] = (excl - ref_excl).tolist()
        for cls in CLASSES:
            absent = baseline[0, :, :, cls].sum(1) == 0
            sums = c[:, :, cls, :].sum(-1)
            tp = total[:, cls, cls]
            gt = total[:, :, cls].sum(1)
            totals[name][str(cls)] = dict(
                absent_frames=int(absent.sum()),
                fp_pixels=sums[:, absent].sum(1).tolist(),
                triggers=(sums[:, absent] > 0).sum(1).tolist(),
                recall=(tp / gt).tolist(),
                iou=(tp / (gt + total[:, cls, :].sum(1) - tp)).tolist(),
            )
    return dict(
        seeds=list(SEEDS),
        new_seeds=list(SEEDS[1:]),
        test_access=False,
        primary="point_vs_v2b",
        comparisons=comparisons,
        metrics=totals,
    )


def run(args):
    split = args.root / "02_processed" / "splits" / "dense_fog_split.json"
    if v6.sha(split) != v6.SPLIT:
        raise ValueError("Frozen split changed")
    val = v6.ShapeRangeViewDataset(
        args.root, "dense_fog", "val", raw_root=args.raw_root
    )
    train = v6.ShapeRangeViewDataset(
        args.root, "dense_fog", "train", raw_root=args.raw_root
    )
    if len(val) != 78 or len(train) != 403 or set(val.ids) & set(train.ids):
        raise ValueError("Expected 403/78 non-overlapping frames")
    seq = np.array([fid.rsplit("_", 1)[0] for fid in val.ids])
    clean = np.array([s not in {f.rsplit("_", 1)[0] for f in train.ids} for s in seq])
    if len(set(seq)) != 21 or clean.sum() != 11:
        raise ValueError("Unexpected validation sequence metadata")
    files = {s: input_paths(args, s) for s in SEEDS}
    refs = {s: reference_by_id(files[s][1], s, val.ids) for s in SEEDS}
    for seed in SEEDS[1:]:
        np.testing.assert_array_equal(refs[seed].sum(1), refs[42].sum(1))
    if args.point42 is not None and not args.point42.is_file():
        raise FileNotFoundError(args.point42)
    if args.device == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    sources = [
        Path(__file__),
        Path(__file__).with_name("point62.py"),
        Path(v6.__file__),
        Path(__file__).with_name("evidence.py"),
        v6.V2 / "data.py",
        v6.V2 / "models/salsa_full.py",
        v6.V2 / "metrics.py",
    ]
    manifest = dict(
        variant="v6.2",
        split="dense_fog train/val",
        test_access=False,
        code={p.name: v6.sha(p) for p in sources},
        split_sha=v6.SPLIT,
        torch=str(torch.__version__),
        python=sys.version,
        device=args.device,
        gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
        weights=WEIGHTS,
        references={s: v6.sha(files[s][1]) for s in SEEDS},
        point42=v6.sha(args.point42) if args.point42 else None,
        head=dict(epochs=v6.EPOCHS, batch=v6.BATCH, lr=0.002, weight_decay=0.0001),
    )
    args.out.mkdir(exist_ok=True, parents=True)
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != json.loads(
            json.dumps(manifest)
        ):
            raise ValueError("Existing manifest differs; choose a new output directory")
    elif any(args.out.iterdir()):
        raise ValueError("Output folder has no V6.2 manifest")
    else:
        v6.write(manifest_path, manifest)
    for seed in SEEDS:
        directory = args.out / f"s{seed}"
        directory.mkdir(exist_ok=True)
        done = directory / "complete.json"
        if done.exists():
            hashes = json.loads(done.read_text(encoding="utf-8"))
            if set(hashes) != {
                "point.pth",
                "result.json",
                "comparison.csv",
                "frames.npz",
            } or any(v6.sha(directory / k) != v for k, v in hashes.items()):
                raise ValueError(f"Changed seed outputs: {directory}")
            continue
        print(f"Running frozen V2b + Point for seed {seed}", flush=True)
        one_seed(args, seed, files[seed], refs[seed], train, val, seq, clean, directory)
        v6.write(
            done,
            {
                p.name: v6.sha(p)
                for p in [
                    directory / n
                    for n in (
                        "point.pth",
                        "result.json",
                        "comparison.csv",
                        "frames.npz",
                    )
                ]
            },
        )
    report = aggregate(args.out, clean, seq, np.array(val.ids))
    v6.write(args.out / "three_seed_val_v62.json", report)
    print(json.dumps(report["comparisons"]["point_vs_v2b"], indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "out"):
        ap.add_argument("--" + arg, required=True, type=Path)
    ap.add_argument("--weights-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--reference-dir", type=Path)
    ap.add_argument("--raw-root", type=Path)
    ap.add_argument("--point42", type=Path)
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    run(ap.parse_args())
