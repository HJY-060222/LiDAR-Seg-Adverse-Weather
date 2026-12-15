"""Four-weather train/val protocol. Launch from a checked out repository."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import association
import experiment as ex
import numpy as np
import relations as rel
import study
import torch

SEEDS = ex.old.SEEDS
BASE = [
    "manifest.json",
    "observations.npz",
    "tables.npz",
    "transitions.csv",
    "relations.json",
]
ALL = BASE + [f"s{s}.npz" for s in SEEDS] + ["segmentation.json", "equal_recall.json"]
check = ex.require
sha = ex.v.sha


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def load(file):
    with np.load(file, allow_pickle=False) as content:
        return dict(content)


def save(file, values):
    temp = file.with_suffix(".partial")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **values)
    os.replace(temp, file)


def same(left, right):
    if isinstance(left, dict):
        check(left.keys() == right.keys(), "Report keys differ")
        for k in left:
            same(left[k], right[k])
    elif isinstance(left, list):
        check(len(left) == len(right), "Report lengths differ")
        for a, b in zip(left, right):
            same(a, b)
    elif isinstance(left, float):
        check(np.isclose(left, right, atol=1e-9, rtol=1e-9), "Report values differ")
    else:
        check(left == right, "Report mismatch")


def validate_counts(d):
    check(
        len(set(d["ids"])) == len(d["ids"]) and d["train"].dtype == np.bool_,
        "Bad scan IDs",
    )
    np.testing.assert_array_equal(d["seq"], [s.rsplit("_", 1)[0] for s in d["ids"]])
    for w, name in enumerate(rel.WEATHER):
        subset = d["weather"] == w
        _, nt, nv = ex.SPLIT[name]
        check(
            (subset & d["train"]).sum() == nt and (subset & ~d["train"]).sum() == nv,
            "Weather counts differ",
        )
    for key in ("counts", "physical", "anchors", "signature"):
        check(np.isfinite(d[key]).all(), "Nonfinite " + key)
    c = d["counts"]
    check(
        c.shape == (len(d["ids"]), 3, 3, 19, 19) and (c >= 0).all(),
        "Bad conditional matrix",
    )
    check(
        (c.sum(-1) <= d["physical"] + 1e-6).all()
        and (d["physical"] <= d["anchors"][:, :, None, :]).all(),
        "Support bounds",
    )
    check((d["anchors"].sum((1, 2)) > 0).all(), "Empty ground truth")


def validate_run(d, r):
    val = ~d["train"]
    n = val.sum()
    y = r["truth"]
    check(
        r["margin"].shape == r["trunk"].shape == (len(y), len(rel.ARMS) - 1)
        and np.isfinite(r["margin"]).all()
        and ((y >= 1) & (y <= 19)).all(),
        "Invalid score matrix",
    )
    offset = r["offset"]
    check(
        offset.shape == (n + 1,)
        and offset[0] == 0
        and offset[-1] == len(y)
        and (np.diff(offset) >= 0).all(),
        "Bad offsets",
    )
    for k in rel.ARMS:
        x = r[k]
        check(
            x.shape == (n, 20, 20) and x.dtype.kind in "iu" and (x >= 0).all(),
            "Invalid confusion " + k,
        )
        np.testing.assert_array_equal(x.sum(1)[:, 1:], d["anchors"][val].sum(1))
        check(not x[:, :, 0].any(), "Invalid truth column")
        fixed = np.setdiff1d(np.arange(20), rel.TARGETS)
        np.testing.assert_array_equal(x[:, fixed], r["v2b"][:, fixed])
    for i in range(n):
        section = slice(offset[i], offset[i + 1])
        m = r["margin"][section]
        win = r["trunk"][section]
        check(((m == 0) | ((m > 0) == win)).all(), "Trunk margins disagree")
        rest = []
        for j, k in enumerate(rel.ARMS[1:]):
            editable = np.bincount(y[section][win[:, j]], minlength=20)
            rest.append(r[k][i, 16, :] - editable)
        check(
            (np.asarray(rest) >= 0).all() and (np.asarray(rest) == rest[0]).all(),
            "Immutable predictions changed",
        )


def summaries(data, rows):
    runs = {k: np.stack([r[k] for r in rows]) for k in rel.ARMS}
    metrics = study.segment_summary(data, runs)
    metrics.update(seeds=list(SEEDS), primary="blind_vs_point", test_access=False)
    curves = {
        str(s): study.equal_recall(r, data["weather"][~data["train"]])
        for s, r in zip(SEEDS, rows)
    }
    return metrics, curves


def relation_report(d, tab):
    return dict(
        primary="cross.marginal_minus_weather",
        test_access=False,
        **study.relation_summary(d, tab),
    )


def verify(path, original=None):
    with ZipFile(path) as z, tempfile.TemporaryDirectory() as td:
        temp = Path(td)
        full = "segmentation.json" in z.namelist()
        files = ALL if full else BASE
        check(
            sorted(z.namelist()) == sorted(files + ["sha256.json"])
            and z.testzip() is None,
            "ZIP members / CRC",
        )
        hashes = json.loads(z.read("sha256.json"))
        check(set(hashes) == set(files), "SHA list")
        for name in files:
            buf = z.read(name)
            check(hashlib.sha256(buf).hexdigest() == hashes[name], "Bad hash " + name)
            (temp / name).write_bytes(buf)
        info = read(temp / "manifest.json")
        check(
            info["test_access"] is False
            and info["split"] == json.loads(json.dumps(ex.SPLIT)),
            "Protocol",
        )
        d = load(temp / "observations.npz")
        validate_counts(d)
        tab = load(temp / "tables.npz")
        version = info["variant"]
        check(version in ("V7.0", "V7.1"), "Unknown estimator version")
        rebuilt = study.folds(d, association.fit if version == "V7.1" else rel.fit)
        check(rebuilt.keys() == tab.keys(), "Bad table keys")
        for k, x in rebuilt.items():
            if x.dtype.kind == "f":
                np.testing.assert_allclose(x, tab[k], rtol=1e-7, atol=1e-8, err_msg=k)
            else:
                np.testing.assert_array_equal(x, tab[k])
        study.transition_csv(temp / "rebuild.csv", d)
        check(
            sha(temp / "transitions.csv") == sha(temp / "rebuild.csv"),
            "Transition CSV differs",
        )
        same(relation_report(d, tab), read(temp / "relations.json"))
        if full:
            rows = []
            if original is not None:
                check(sha(original) == ex.SOURCE, "Wrong V6.2 archive")
            for seed in SEEDS:
                r = load(temp / f"s{seed}.npz")
                validate_run(d, r)
                if original is not None:
                    ex.replay(r, original, seed, d)
                rows.append(r)
            metrics, curves = summaries(d, rows)
            same(metrics, read(temp / "segmentation.json"))
            same(curves, read(temp / "equal_recall.json"))
    return "PASS_V7_FULL" if full else "PASS_V7_OBSERVE"


def package(out, full, original):
    files = ALL if full else BASE
    dest = Path(str(out) + ("_full.zip" if full else "_observe.zip"))
    check(not dest.exists(), "Return existing " + str(dest))
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        tmp = Path(td) / "package.zip"
        with ZipFile(tmp, "x", ZIP_DEFLATED) as z:
            for n in files:
                z.write(out / n, n)
            z.writestr(
                "sha256.json", json.dumps({n: sha(out / n) for n in files}, indent=2)
            )
        status = verify(tmp, original)
        tmp.rename(dest)
    print(status, dest, sha(dest), flush=True)


def manifest(args, items):
    scripts = [
        ex.HERE / n
        for n in (
            "association.py",
            "relations.py",
            "study.py",
            "experiment.py",
            "main.py",
            "run_v7.ps1",
        )
    ]
    scripts += [
        ex.ROOT / "salsa_v6" / n
        for n in ("pilot.py", "evidence.py", "confirm62.py", "point62.py")
    ]
    scripts += [
        ex.ROOT / "salsa_v2" / n
        for n in ("data.py", "metrics.py", "models/salsa_full.py")
    ]
    digest = hashlib.sha256()
    for w, tr, fid, ds, i in items:
        for path in (Path(ds.files[i]), Path(ds.raw_dir) / (fid + ".bin")):
            digest.update(bytes.fromhex(sha(path)))
    return {
        "variant": "V7.1",
        "joint_pseudocount": association.PSEUDO,
        "joint_tolerance": association.TOL,
        "test_access": False,
        "split": ex.SPLIT,
        "source_sha": ex.SOURCE,
        "data_sha": digest.hexdigest(),
        "code": {str(p.relative_to(ex.ROOT)): sha(p) for p in scripts},
        "root": str(args.root),
        "raw_root": str(args.raw_root),
        "python": sys.version,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "cuda": torch.version.cuda,
        "seeds": list(SEEDS),
        "expected_weights": ex.old.WEIGHTS,
        "arms": rel.ARMS,
        "cell": rel.CELL,
        "strength": rel.STRENGTH,
        "shrink": rel.SHRINK,
        "weather": rel.WEATHER,
        "relation": rel.REL,
        "ranges": rel.RANGES,
        "bootstrap": study.DRAWS,
        "bootstrap_seed": study.SEED,
    }


def run(args):
    full = args.action == "full"
    out = args.out
    dest = Path(str(out) + ("_full.zip" if full else "_observe.zip"))
    check(not dest.exists(), "Existing ZIP: " + str(dest))
    if full:
        check(torch.cuda.is_available(), "Full stage requires CUDA")
        check(
            args.original.is_file() and sha(args.original) == ex.SOURCE,
            "Restore exact original ZIP",
        )
        for s in SEEDS:
            check(
                sha(ex.weight_path(args.weights, s)) == ex.old.WEIGHTS[s],
                f"Wrong V2b seed {s}",
            )
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    items = ex.datasets(args.root, args.raw_root)
    print("Hashing selected train/val inputs", len(items), flush=True)
    info = json.loads(json.dumps(manifest(args, items)))
    out.mkdir(parents=True, exist_ok=True)
    mp = out / "manifest.json"
    state = out / "progress.json"
    if mp.exists():
        check(
            info == read(mp), "Source, environment or inputs changed. Use new output."
        )
        done = read(state) if state.exists() else {}
        for key, value in done.items():
            check(key in ALL and sha(out / key) == value, "Resume hash " + key)
    else:
        check(not any(out.iterdir()), "Nonempty untracked output")
        ex.v.write(mp, info)
        done = {}

    def finish(names):
        done.update({n: sha(out / n) for n in names})
        ex.v.write(state, done)

    if "observations.npz" not in done:
        d = ex.collect(items)
        validate_counts(d)
        save(out / "observations.npz", d)
        finish(["observations.npz"])
    else:
        d = load(out / "observations.npz")
    if "tables.npz" not in done:
        print("Sequence-excluded fits", flush=True)
        tab = study.folds(d, association.fit)
        save(out / "tables.npz", tab)
        study.transition_csv(out / "transitions.csv", d)
        ex.v.write(out / "relations.json", relation_report(d, tab))
        finish(["tables.npz", "transitions.csv", "relations.json"])
    else:
        tab = load(out / "tables.npz")
    print("CROSS", read(out / "relations.json")["cross"]["macro"], flush=True)
    if full:
        rows = []
        for seed in SEEDS:
            name = f"s{seed}.npz"
            if name not in done:
                print("SEED", seed, flush=True)
                model, head = ex.load_models(args.weights, args.original, seed, "cuda")
                r = ex.evaluate(items, tab, model, head, "cuda")
                validate_run(d, r)
                ex.replay(r, args.original, seed, d)
                save(out / name, r)
                finish([name])
                del model, head
            else:
                r = load(out / name)
            rows.append(r)
        metrics, curves = summaries(d, rows)
        ex.v.write(out / "segmentation.json", metrics)
        ex.v.write(out / "equal_recall.json", curves)
        print("BLIND_VS_POINT", metrics["macro"]["blind_vs_point"], flush=True)
    package(out, full, args.original if full else None)


def compare(archive, destination):
    """Re-estimate relation diagnostics only. Never re-label archived segmentation."""
    check(not destination.exists(), "Choose a new audit path")
    verification = verify(archive)
    with ZipFile(archive) as z:
        import io

        d = load(io.BytesIO(z.read("observations.npz")))
        source = json.loads(z.read("manifest.json"))
        current = json.loads(z.read("relations.json"))
    prior = source["variant"]
    other = "V7.0" if prior == "V7.1" else "V7.1"
    fitter = rel.fit if other == "V7.0" else association.fit
    recomputed = relation_report(d, study.folds(d, fitter))
    output = {
        "archive_sha256": sha(archive),
        "data_sha": source["data_sha"],
        "source_version": prior,
        "verified": verification,
        "test_access": False,
        "segmentation_recomputed": False,
        "synthetic_population": association.population_check(),
        "reports": {prior: current, other: recomputed},
    }
    destination.parent.mkdir(exist_ok=True, parents=True)
    with destination.open("x", encoding="utf-8") as f:
        json.dump(output, f, indent=2, allow_nan=False)
    print("PASS_V71_COMPARISON", destination, sha(destination))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    default = ex.ROOT / "backed_results" / "salsa_v62_20261214_211236.zip"
    for action in ("observe", "full"):
        p = sub.add_parser(action)
        p.add_argument("--root", type=Path, required=True)
        p.add_argument("--raw-root", type=Path)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--weights", type=Path, default=ex.old.DEFAULT_OUT)
        p.add_argument("--original", type=Path, default=default)
    p = sub.add_parser("verify")
    p.add_argument("archive", type=Path)
    p.add_argument("--original", type=Path)
    p = sub.add_parser("compare")
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "compare":
        compare(args.archive, args.output)
    elif args.action == "verify":
        print(verify(args.archive, args.original), sha(args.archive))
    else:
        run(args)
