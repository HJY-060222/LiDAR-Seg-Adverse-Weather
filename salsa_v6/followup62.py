"""V6.2 validation only. The original return is mandatory, never retrained."""

import argparse
import hashlib
import json
import platform
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import bench62
import check_v62_package as archive
import confirm62 as old
import controls62 as ctl
import numpy as np
import pilot as v
import torch
from evidence import Readout

HERE = Path(__file__).resolve().parent
SEEDS = old.SEEDS
MODELS = ("v2b", "point", *ctl.ARMS)
SEED_FILES = ("comparison.csv", "result.json", "frames.npz", "heads.pth")
ROOT_FILES = (
    "manifest.json",
    "audit.json",
    "comparisons.json",
    "timing.npz",
    "bench.json",
)
FILES = [
    *ROOT_FILES,
    *(f"s{s}/{n}" for s in SEEDS for n in (*SEED_FILES, "complete.json")),
]
SOURCES = [
    HERE / n
    for n in (
        "pilot.py",
        "evidence.py",
        "point62.py",
        "confirm62.py",
        "controls62.py",
        "bench62.py",
        "followup62.py",
        "check_v62_package.py",
        "run_followup62.ps1",
    )
] + [v.V2 / n for n in ("models/salsa_full.py", "data.py", "metrics.py")]


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def same(a, b, key="report"):
    if isinstance(a, dict):
        archive.require(isinstance(b, dict) and a.keys() == b.keys(), key + " keys")
        for k in a:
            same(a[k], b[k], key + "." + str(k))
    elif isinstance(a, list):
        archive.require(isinstance(b, list) and len(a) == len(b), key + " length")
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, key + str(i))
    elif isinstance(a, float):
        archive.require(
            isinstance(b, (int, float)) and np.isclose(a, b, atol=1e-10, rtol=0),
            key + " differs",
        )
    else:
        archive.require(type(a) is type(b) and a == b, key + " differs")


def hashes(folder, names):
    return {n: v.sha(folder / n) for n in names}


def digest_options(p):
    data = p.read_bytes().replace(b"\r\n", b"\n")
    return {hashlib.sha256(x).hexdigest() for x in (data, data.replace(b"\n", b"\r\n"))}


def original_files():
    return [
        "manifest.json",
        "three_seed_val_v62.json",
        *(
            f"s{s}/{n}"
            for s in SEEDS
            for n in sorted(archive.FILES | {"complete.json"})
        ),
    ]


def recover(folder):
    target = Path(str(folder) + ".zip")
    package(folder, target, original_files(), archive.check)
    print("RECOVERED", target, v.sha(target))


def package(folder, target, names, validate):
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        path = Path(tmp) / "return.zip"
        with ZipFile(path, "x", ZIP_DEFLATED) as z:
            for name in names:
                z.write(folder / name, name)
        validate(path)
        path.rename(target)


def audit(source, raw, ids, seq, clean, refs):
    archive.check(source)
    with ZipFile(source) as z:
        for name in original_files():
            dst = raw / name
            dst.parent.mkdir(exist_ok=True, parents=True)
            dst.write_bytes(z.read(name))
    info = read(raw / "manifest.json")
    same({str(s): old.WEIGHTS[s] for s in SEEDS}, info["weights"])
    archive.require(info["split_sha"] == v.SPLIT, "Original split mismatch")
    expected = {
        "confirm62.py",
        "point62.py",
        "evidence.py",
        "pilot.py",
        "data.py",
        "salsa_full.py",
        "metrics.py",
    }
    archive.require(set(info["code"]) == expected, "Unexpected original source set")
    for p in SOURCES:
        if p.name in expected:
            archive.require(
                info["code"][p.name] in digest_options(p),
                "Restore original source " + str(p),
            )
    for s in SEEDS:
        d = raw / f"s{s}"
        meta = read(d / "result.json")
        archive.require(
            meta["weight_sha256"] == old.WEIGHTS[s]
            and meta["reference_sha256"] == info["references"][str(s)],
            "Source mismatch " + str(s),
        )
        with np.load(d / "frames.npz", allow_pickle=False) as f:
            np.testing.assert_array_equal(f["v2b"], refs[s])
            for name in archive.ARMS:
                computed = json.loads(
                    json.dumps(v.summarize(f[name], refs[s], seq, clean))
                )
                same(computed, meta["arms"][name], f"s{s}.{name}")
    result = old.aggregate(raw, clean, seq, ids)
    same(result, read(raw / "three_seed_val_v62.json"))
    return {
        "test_access": False,
        "original_sha256": v.sha(source),
        "original_manifest": info,
        "original_metrics": result,
        "validated": True,
    }


def load_model(path, kind, device):
    obj = kind()
    obj.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True), strict=True
    )
    archive.require(
        all(torch.isfinite(p).all() for p in obj.parameters()), "Nonfinite checkpoint"
    )
    return obj.to(device).eval().requires_grad_(False)


def run_seed(seed, model, head, source, train, val, seq, clean, dest, device):
    dest.mkdir(exist_ok=True)
    rows = [ctl.extract(model, val[i], fid, device) for i, fid in enumerate(val.ids)]
    cm, changes = v.evaluate(rows, head, "point", device)
    base = np.stack([r["baseline"] for r in rows])
    arrays = {"v2b": base, "point": cm, "transitions_point": changes}
    with np.load(source / "frames.npz", allow_pickle=False) as f:
        for key, x in arrays.items():
            np.testing.assert_array_equal(x, f[key], err_msg=f"Replay s{seed}/{key}")
    print("REPLAY_OK", seed, flush=True)
    training = []
    for i, fid in enumerate(train.ids):
        row = ctl.extract(model, train[i], fid, device)
        training.append(
            {
                k: row[k]
                for k in (*ctl.ARMS[1:], "base", "truth", "fixed", "local", "selected")
            }
        )
        if (i + 1) % 100 == 0:
            print(seed, "train extraction", i + 1, flush=True)
    losses, weights = {}, {}
    for arm in ctl.ARMS:
        trained, history = v.fit(training, arm, device, seed=seed)
        losses[arm] = history
        weights[arm] = {k: t.detach().cpu() for k, t in trained.state_dict().items()}
        arrays[arm], arrays["transitions_" + arm] = v.evaluate(
            rows, trained, arm, device
        )
        print(seed, arm, "F", v.frame_miou(arrays[arm]), flush=True)
    report = {
        "seed": seed,
        "test_access": False,
        "point_replay": True,
        "training_loss": losses,
        "arms": {k: v.summarize(arrays[k], base, seq, clean) for k in MODELS},
    }
    torch.save(weights, dest / "heads.pth")
    np.savez_compressed(
        dest / "frames.npz", ids=np.asarray(val.ids), seq=seq, clean=clean, **arrays
    )
    v.write_comparison(dest / "comparison.csv", report)
    v.write(dest / "result.json", report)
    v.write(dest / "complete.json", hashes(dest, SEED_FILES))


def simultaneous_interval(a, b, seq):
    """Seven two-sided family intervals for the F contrasts, fixed seed set."""
    diff = (old.mean_iou(*old.stats(a)) - old.mean_iou(*old.stats(b))).mean(0)
    _, index = np.unique(seq, return_inverse=True)
    counts = np.bincount(index)
    sums = np.bincount(index, weights=diff)
    n = len(counts)
    weights = np.random.default_rng(20261214).multinomial(
        n, np.full(n, 1 / n), size=10000
    )
    estimates = (weights @ sums) / (weights @ counts)
    tail = 0.025 / len(ctl.ARMS)
    return np.quantile(estimates, [tail, 1 - tail]).tolist()


def aggregate(folder):
    series = {k: [] for k in MODELS}
    for s in SEEDS:
        d = folder / f"s{s}"
        same(hashes(d, SEED_FILES), read(d / "complete.json"))
        report = read(d / "result.json")
        archive.require(
            report["seed"] == s
            and report["test_access"] is False
            and report["point_replay"] is True,
            "seed report",
        )
        for arm in ctl.ARMS:
            loss = report["training_loss"][arm]
            archive.require(
                len(loss) == v.EPOCHS and np.isfinite(loss).all(), "Loss history " + arm
            )
        with np.load(d / "frames.npz", allow_pickle=False) as f:
            if s == 42:
                ids, seq, clean = f["ids"], f["seq"], f["clean"]
                archive.require(
                    len(ids) == len(set(ids)) == 78
                    and len(set(seq)) == 21
                    and clean.sum() == 11
                    and len(set(seq[clean])) == 5,
                    "Invalid split",
                )
            for k, x in zip(("ids", "seq", "clean"), (ids, seq, clean)):
                np.testing.assert_array_equal(x, f[k])
            for k in MODELS:
                x = f[k]
                archive.require(
                    x.shape == (78, 20, 20) and x.dtype.kind in "iu" and (x >= 0).all(),
                    k,
                )
                np.testing.assert_array_equal(
                    x.sum(1),
                    series["v2b"][0].sum(1) if series["v2b"] else f["v2b"].sum(1),
                )
                if k != "v2b":
                    t = f["transitions_" + k]
                    archive.require(
                        t.shape == (20, 20, 20) and (t >= 0).all(), "Transitions " + k
                    )
                    np.testing.assert_array_equal(
                        x.sum(0) - f["v2b"].sum(0), t.sum(0) - t.sum(1)
                    )
                series[k].append(x)
                same(
                    json.loads(json.dumps(v.summarize(x, f["v2b"], seq, clean))),
                    report["arms"][k],
                    k,
                )
    pairs = {}
    for k in ("v2b", *ctl.ARMS):
        a, b = np.stack(series["point"]), np.stack(series[k])
        pairs["point_vs_" + k] = {
            "all_seeds": old.paired(a, b, seq, clean),
            "family_sequence_F_CI95": simultaneous_interval(a, b, seq)
            if k in ctl.ARMS
            else None,
            "replication": old.paired(a[1:], b[1:], seq, clean),
            "by_sequence_F": {
                str(g): float(
                    (
                        old.mean_iou(*old.stats(a[:, seq == g]))
                        - old.mean_iou(*old.stats(b[:, seq == g]))
                    ).mean()
                )
                for g in np.unique(seq)
            },
        }
    return {
        "test_access": False,
        "seeds": list(SEEDS),
        "primary": "point_vs_local",
        "comparisons": pairs,
    }


def verify(path, original=None):
    with ZipFile(path) as z, tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        archive.require(
            len(z.namelist()) == len(FILES) + 1
            and set(z.namelist()) == set(FILES + ["sha256.json"])
            and z.testzip() is None,
            "ZIP names or CRC",
        )
        for n in FILES:
            (root / n).parent.mkdir(exist_ok=True, parents=True)
            (root / n).write_bytes(z.read(n))
        same(hashes(root, FILES), json.loads(z.read("sha256.json")))
        manifest = read(root / "manifest.json")
        audit_result = read(root / "audit.json")
        archive.require(
            manifest["test_access"] is False
            and audit_result["validated"] is True
            and audit_result["original_sha256"] == manifest["original_sha256"]
            and audit_result["test_access"] is False,
            "Audit metadata",
        )
        if original is not None:
            archive.check(original)
            same(v.sha(original), manifest["original_sha256"])
            import io

            with ZipFile(original) as src:
                for seed in SEEDS:
                    name = f"s{seed}/frames.npz"
                    with (
                        np.load(io.BytesIO(src.read(name)), allow_pickle=False) as base,
                        np.load(root / name, allow_pickle=False) as new,
                    ):
                        for k in (
                            "ids",
                            "seq",
                            "clean",
                            "v2b",
                            "point",
                            "transitions_point",
                        ):
                            np.testing.assert_array_equal(base[k], new[k])
        comparisons = aggregate(root)
        same(comparisons, read(root / "comparisons.json"))
        same(
            comparisons["comparisons"]["point_vs_v2b"]["all_seeds"],
            audit_result["original_metrics"]["comparisons"]["point_vs_v2b"][
                "all_seeds"
            ],
        )
        bench = read(root / "bench.json")
        archive.require(
            bench["test_access"] is False
            and bench["seed"] == 42
            and bench["warmup"] == 50
            and bench["repeats"] == 5,
            "Bench protocol",
        )
        with (
            np.load(root / "timing.npz", allow_pickle=False) as f,
            np.load(root / "s42/frames.npz", allow_pickle=False) as ref,
        ):
            np.testing.assert_array_equal(f["ids"], ref["ids"])
            for key in ("v2b_fp32", "point_fp32", "v2b_amp", "point_amp"):
                m = f[key + "_ms"]
                cm = f[key + "_cm"]
                projection = f[key + "_projection"]
                archive.require(
                    m.shape == (5, 78)
                    and projection.shape == (78, 3)
                    and np.isfinite(projection).all(),
                    "Bench dimensions",
                )
                np.testing.assert_array_equal(cm.sum(1), ref["v2b"].sum(1))
                summary = bench["paths"][key]
                for k, x in bench62.latency(m).items():
                    same(x, summary[k], key)
                same(float(v.frame_miou(cm)), summary["F"])
                same(float(v.global_miou(cm.sum(0))[0]), summary["global_iou"])
                changed = int((cm != ref[key.split("_")[0]]).any(axis=(1, 2)).sum())
                mismatch = int(projection[:, 0].sum())
                same(changed, summary["changed_cm_frames"])
                same(mismatch, summary["projection_mismatch_pixels"])
                same(changed == mismatch == 0, summary["exact_cm_and_index"])
                same(summary["p95_ms"] <= 30, summary["timing_le_30ms"])
    return "PASS_FOLLOWUP_ARTIFACTS"


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Host CUDA required")
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    split = args.root / "02_processed/splits/dense_fog_split.json"
    archive.require(v.sha(split) == v.SPLIT, "Wrong split")
    train, val = [
        v.ShapeRangeViewDataset(args.root, "dense_fog", k, raw_root=args.raw_root)
        for k in ("train", "val")
    ]
    ids = np.asarray(val.ids)
    seq = np.array([x.rsplit("_", 1)[0] for x in ids])
    clean = ~np.isin(seq, [x.rsplit("_", 1)[0] for x in train.ids])
    archive.require(
        len(train) == 403
        and len(val) == 78
        and not set(ids) & set(train.ids)
        and len(set(seq)) == 21
        and clean.sum() == 11
        and len(set(seq[clean])) == 5,
        "Split changed",
    )
    files = {s: old.input_paths(args, s) for s in SEEDS}
    refs = {s: old.reference_by_id(files[s][1], s, ids) for s in SEEDS}
    out = args.out
    target = Path(str(out) + ".zip")
    if target.exists():
        raise FileExistsError(target)
    out.mkdir(exist_ok=True, parents=True)
    manifest = {
        "test_access": False,
        "variant": "v6.2-followup",
        "seeds": list(SEEDS),
        "arms": list(ctl.ARMS),
        "split_sha": v.SPLIT,
        "weights": {str(s): old.WEIGHTS[s] for s in SEEDS},
        "references": {str(s): v.sha(files[s][1]) for s in SEEDS},
        "original_sha256": v.sha(args.original),
        "code": {p.name: v.sha(p) for p in SOURCES},
        "python": sys.version,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "argv": sys.argv,
        "epochs": v.EPOCHS,
        "batch": v.BATCH,
        "lr": 0.002,
        "weight_decay": 0.0001,
    }
    mp = out / "manifest.json"
    if mp.exists():
        same(manifest, read(mp))
    elif any(out.iterdir()):
        raise ValueError("Use a new output directory")
    else:
        v.write(mp, manifest)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        raw = Path(temp)
        result = audit(args.original, raw, ids, seq, clean, refs)
        v.write(out / "audit.json", result)
        print("AUDIT_OK", flush=True)
        for s in SEEDS:
            dest = out / f"s{s}"
            if (dest / "complete.json").exists():
                same(hashes(dest, SEED_FILES), read(dest / "complete.json"))
                continue
            model = load_model(files[s][0], v.SalsaNextLite, "cuda")
            head = load_model(raw / f"s{s}/point.pth", Readout, "cuda")
            run_seed(
                s, model, head, raw / f"s{s}", train, val, seq, clean, dest, "cuda"
            )
            del model, head
        v.write(out / "comparisons.json", aggregate(out))
        print("BENCH_START", flush=True)
        torch.cuda.empty_cache()
        model = load_model(files[42][0], v.SalsaNextLite, "cuda")
        head = load_model(raw / "s42/point.pth", Readout, "cuda")
        with np.load(raw / "s42/frames.npz", allow_pickle=False) as ref:
            bench62.run(model, head, val, {k: ref[k] for k in ("point", "v2b")}, out)
    v.write(out / "sha256.json", hashes(out, FILES))
    package(out, target, FILES + ["sha256.json"], verify)
    print("PASS_FOLLOWUP_ARTIFACTS", target, v.sha(target))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("verify", "recover"):
        sub.add_parser(action).add_argument("path", type=Path)
    sub.choices["verify"].add_argument("--original", type=Path)
    p = sub.add_parser("run")
    for option in (
        "root",
        "original",
        "out",
        "weights-root",
        "raw-root",
        "reference-dir",
    ):
        p.add_argument(
            "--" + option,
            required=option not in ("raw-root", "reference-dir"),
            type=Path,
        )
    args = parser.parse_args()
    if args.action == "verify":
        print(verify(args.path, args.original), v.sha(args.path))
    elif args.action == "recover":
        recover(args.path)
    else:
        run(args)
