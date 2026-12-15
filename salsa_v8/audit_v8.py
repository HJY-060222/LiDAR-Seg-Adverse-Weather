"""V8 diagnostics, frozen inference and offline return verification only."""

import argparse
import csv
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import probe as p
import statistics_v8 as stats
import study
import torch

ex = p.ex
sha = ex.v.sha
write = ex.v.write
check = ex.require
CORE = "d5a2258beb035eb8ce25c865fae18ecf3ee56369e3b7897ac2d5e77ab2f00c23"
HERE = Path(__file__).resolve().parent
FILES = [
    "manifest.json",
    "summary.json",
    *(f"s{s}/{n}" for s in p.SEEDS for n in ("frames.npz", "events.csv")),
]
FIELDS = [
    "frame",
    "panel",
    "pixel",
    "truth",
    "boundary",
    "distance",
    "confidence",
    "below",
    "above",
    "control",
    "pixel_difference",
    "center_donor_l1",
    "placebo_donor_l1",
    "side",
    "distance_difference",
    "confidence_difference",
    "small",
    "large",
    "compact_a",
    "compact_b",
    "spread_a",
    "spread_b",
    "random_a",
    "random_b",
] + [arm + "_" + suffix for arm in p.ARMS for suffix in ("pred", "margin")]


def references(original, core):
    check(sha(original) == ex.SOURCE, "Original V6.2 ZIP SHA mismatch")
    check(sha(core) == CORE, "Expected exact V7.1 five JSON ZIP")
    with ZipFile(core) as z:
        m = json.loads(z.read("manifest.json"))
        result = json.loads(z.read("segmentation.json"))
    check(
        m["seeds"] == list(p.SEEDS)
        and m["test_access"] is False
        and result["test_access"] is False,
        "Bad references",
    )
    return result["by_weather"]


def val_items(root, raw):
    items = []
    ids = set()
    training = set()
    for k, name in enumerate(p.WEATHERS):
        path = root / "02_processed" / "splits" / (name + "_split.json")
        digest, nt, nv = ex.SPLIT[name]
        check(sha(path) == digest, "Wrong split " + name)
        data = json.loads(path.read_text(encoding="utf8"))
        train = set(data["train"])
        val = set(data["val"])
        check(
            len(train) == nt
            and len(val) == nv
            and not train & val
            and not ids & (train | val),
            "Overlapping scans",
        )
        ids.update(train | val)
        training.update(f.rsplit("_", 1)[0] for f in train)
        ds = ex.v.ShapeRangeViewDataset(root, name, "val", raw_root=raw)
        check(ds.ids == sorted(val), "Validation IDs changed")
        for i, fid in enumerate(ds.ids):
            items.append((k, False, fid, ds, i))
    return items, training


def score_reference(x, ref, seed, metrics):
    for i, name in enumerate(p.WEATHERS):
        mask = x["weather"] == i
        for key in ("v2b", "point"):
            selected = x[key][mask]
            total = selected.sum(0)
            expected = ref[name]["metrics"][key][p.SEEDS.index(seed)]
            np.testing.assert_allclose(
                [study.miou(selected).mean(), study.miou(total)],
                [expected["F"], expected["global"]],
                atol=1e-10,
                rtol=0,
                err_msg=f"{name}/{seed}/{key}",
            )
            check(total[16, 15] == expected["vegetation_to_trunk"], "Class mismatch")
            for c in ex.ev.CLASSES:
                target = expected[str(c)]
                blank = selected[:, :, c].sum(1) == 0
                tp = total[c, c]
                np.testing.assert_array_equal(
                    [
                        tp,
                        total[c].sum() - tp,
                        total[:, c].sum() - tp,
                        blank.sum(),
                        selected[blank, c, :].sum(),
                    ],
                    [
                        target[t]
                        for t in ("tp", "fp", "fn", "absent_frames", "absent_fp_pixels")
                    ],
                )
            metrics.setdefault(name, {})[key] = float(study.miou(selected).mean())


def load_seed(folder, seed, original, ref):
    path = folder / f"s{seed}"
    with np.load(path / "frames.npz", allow_pickle=False) as raw:
        data = dict(raw)
    n = sum(ex.SPLIT[k][2] for k in p.WEATHERS)
    check(data["ids"].shape == (n,) and len(set(data["ids"])) == n, "Frame count")
    np.testing.assert_array_equal(
        data["seq"], [i.rsplit("_", 1)[0] for i in data["ids"]]
    )
    np.testing.assert_array_equal(
        data["weather"], np.repeat(np.arange(4), [ex.SPLIT[k][2] for k in p.WEATHERS])
    )
    for key in ("v2b", "point"):
        check(
            data[key].shape == (n, 20, 20)
            and data[key].dtype.kind in "iu"
            and (data[key] >= 0).all(),
            "Bad CM",
        )
    np.testing.assert_array_equal(data["v2b"].sum(1), data["point"].sum(1))
    ex.replay(
        data,
        original,
        seed,
        {"weather": data["weather"], "ids": data["ids"], "train": np.zeros(n, bool)},
    )
    metrics = {}
    score_reference(data, ref, seed, metrics)
    strata = data["strata"]
    check(
        strata.shape == (n, 54, 4)
        and np.isfinite(strata).all()
        and (strata >= 0).all()
        and (strata[:, :, [1, 3]] <= strata[:, :, [0, 2]] + 1e-8).all(),
        "E1 bounds",
    )
    coverage = data["coverage"]
    check(
        coverage.shape == (n, 6)
        and (coverage >= 0).all()
        and (np.diff(coverage.reshape(-1, 3), axis=1) <= 0).all(),
        "Bad coverage",
    )
    check(
        (coverage[:, 2] <= p.LIMIT).all() and (coverage[:, 5] <= p.PAIR_LIMIT).all(),
        "Sampling limit",
    )
    rows = []
    count = np.zeros((n, 2), int)
    unique = set()
    with (path / "events.csv").open(encoding="utf8", newline="") as stream:
        reader = csv.DictReader(stream)
        check(reader.fieldnames == FIELDS, "Wrong event schema")
        for record in reader:
            row = {k: float(v) for k, v in record.items() if v != ""}
            check(np.isfinite(list(row.values())).all(), "Nonfinite event")
            i = int(row["frame"])
            panel = row["panel"]
            uid = (i, panel, row["pixel"])
            check(
                0 <= i < n
                and i == row["frame"]
                and panel in (2, 3)
                and uid not in unique,
                "Invalid event",
            )
            unique.add(uid)
            check(
                row["truth"] in range(20)
                and row["boundary"] in (0, 1)
                and 0 <= row["confidence"] <= 1,
                "Label or confidence",
            )
            count[i, int(panel) - 2] += 1
            if panel == 2:
                check(
                    row["control"] != row["pixel"]
                    and row["pixel_difference"] <= 1.5
                    and row["point_pred"] == 16,
                    "Bad E2",
                )
                arms = ("point", "center", "placebo")
            else:
                check(
                    row["side"] in (0, 1)
                    and row["small"] <= 2**0.5
                    and row["large"] >= 3
                    and row["distance_difference"] <= 0.4
                    and row["confidence_difference"] <= 0.1,
                    "Bad pair",
                )
                for k in ("compact", "spread", "random"):
                    check(
                        len({row["pixel"], row[k + "_a"], row[k + "_b"]}) == 3,
                        "Duplicate pair",
                    )
                arms = ("point", "compact", "spread", "block", "random")
            for k in arms:
                margin = row[k + "_margin"]
                label = row[k + "_pred"]
                check(
                    label in ex.ev.CLASSES
                    and (margin == 0 or (label == 16) == (margin > 0)),
                    "Invalid decision",
                )
            rows.append(row)
    np.testing.assert_array_equal(count, coverage[:, [2, 5]])
    return data, rows, metrics


def report(folder, original, core):
    ref = references(original, core)
    terms = []
    diagnostic = {}
    metadata = None
    clean_deltas = []
    for seed in p.SEEDS:
        data, rows, metrics = load_seed(folder, seed, original, ref)
        if metadata is None:
            metadata = data
        else:
            for key in ("ids", "weather", "seq", "clean"):
                np.testing.assert_array_equal(metadata[key], data[key])
            np.testing.assert_array_equal(metadata["v2b"].sum(1), data["v2b"].sum(1))
        clean_deltas.append(study.miou(data["point"]) - study.miou(data["v2b"]))
        terms.append(stats.frame_terms(data, rows))
        diagnostic[str(seed)] = {
            "replay_F": metrics,
            "coverage_by_weather": {
                name: data["coverage"][data["weather"] == i].sum(0).tolist()
                for i, name in enumerate(p.WEATHERS)
            },
        }
    seq, weather = data["seq"], data["weather"]
    clean = data["clean"]
    check(clean.dtype == bool and clean.shape == seq.shape, "Bad clean mask")
    for i, we in enumerate(p.WEATHERS):
        if "deltas" in ref[we]:
            baseline = ref[we]["deltas"]["point_vs_v2b"]["clean_F"]
            take = (weather == i) & clean
            check(
                int(take.sum()) == baseline["frames"]
                and len(set(seq[take])) == baseline["sequences"],
                "Clean subset mismatch",
            )
            if take.any():
                np.testing.assert_allclose(
                    np.stack(clean_deltas)[:, take].mean(),
                    baseline["mean"],
                    rtol=0,
                    atol=1e-10,
                )
    return {
        "primary": stats.PRIMARY,
        "test_access": False,
        "seeds": list(p.SEEDS),
        "audit": diagnostic,
        "results": stats.aggregate(terms, weather, seq),
        "clean_results": stats.aggregate(
            [x[clean] for x in terms], weather[clean], seq[clean]
        ),
    }


def verify(archive, original, core):
    with ZipFile(archive) as z, tempfile.TemporaryDirectory() as temp:
        dest = Path(temp)
        check(
            sorted(z.namelist()) == sorted(FILES + ["sha256.json"])
            and z.testzip() is None,
            "Names or CRC",
        )
        hashes = json.loads(z.read("sha256.json"))
        check(set(hashes) == set(FILES), "Hash list")
        for f in FILES:
            path = dest / f
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(z.read(f))
            check(sha(path) == hashes[f], "Changed " + f)
        config = json.loads(z.read("manifest.json"))
        check(
            config["test_access"] is False
            and config["variant"] == "V8-probe"
            and config["core"] == CORE
            and config["original"] == ex.SOURCE
            and config["seeds"] == list(p.SEEDS)
            and config["splits"] == json.loads(json.dumps(ex.SPLIT)),
            "Bad manifest",
        )
        expected = report(dest, original, core)
        compare(expected, json.loads(z.read("summary.json")))
        return expected


def compare(a, b):
    if isinstance(a, dict):
        check(a.keys() == b.keys(), "Summary fields")
        for k in a:
            compare(a[k], b[k])
    elif isinstance(a, list):
        check(len(a) == len(b), "Summary length")
        for x, y in zip(a, b, strict=True):
            compare(x, y)
    elif isinstance(a, float):
        check(np.isclose(a, b, rtol=1e-8, atol=1e-10), "Summary mismatch")
    else:
        check(a == b, "Value mismatch")


def package(folder, original, core):
    path = Path(str(folder) + ".zip")
    check(not path.exists(), "Preserve completed ZIP")
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        archive = Path(tmp) / "audit.zip"
        with ZipFile(archive, "x", ZIP_DEFLATED) as z:
            for f in FILES:
                z.write(folder / f, f)
            z.writestr(
                "sha256.json", json.dumps({f: sha(folder / f) for f in FILES}, indent=2)
            )
        verify(archive, original, core)
        archive.rename(path)
    print("PASS_V8_AUDIT", path, sha(path))


def evaluate(items, train, model, head, device, folder):
    values = []
    with (folder / "events.csv").open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for i, item in enumerate(items):
            w, _, fid, _, _ = item
            if i % 10 == 0:
                print("Frame", i, p.WEATHERS[w], fid, flush=True)
            try:
                output, rows = p.scan(model, head, ex.inputs(item), fid, i, device)
            except Exception as exc:
                raise RuntimeError(f"Probe failed {p.WEATHERS[w]} {fid}") from exc
            writer.writerows(rows)
            sequence = fid.rsplit("_", 1)[0]
            values.append(
                dict(
                    ids=fid,
                    weather=w,
                    seq=sequence,
                    clean=sequence not in train,
                    **output,
                )
            )
    np.savez_compressed(
        folder / "frames.npz",
        **{k: np.stack([r[k] for r in values]) for k in values[0]},
    )


def run(args):
    check(torch.cuda.is_available(), "Full audit requires CUDA")
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ref = references(args.original, args.core)
    out = args.out
    check(not Path(str(out) + ".zip").exists(), "Verify existing ZIP instead")
    items, training = val_items(args.root, args.raw_root)
    digest = hashlib.sha256()
    for _, _, fid, ds, i in items:
        for name in (Path(ds.files[i]), Path(ds.raw_dir) / (fid + ".bin")):
            digest.update(bytes.fromhex(sha(name)))
    for s in p.SEEDS:
        check(
            sha(ex.weight_path(args.weights, s)) == ex.old.WEIGHTS[s],
            "Checkpoint mismatch",
        )
    sources = [
        HERE / x for x in ("probe.py", "statistics_v8.py", "audit_v8.py", "run_v8.ps1")
    ]
    sources += [
        p.ROOT / k
        for k in (
            "salsa_v7/experiment.py",
            "salsa_v7/study.py",
            "salsa_v7/relations.py",
            "salsa_v6/evidence.py",
            "salsa_v6/confirm62.py",
            "salsa_v6/point62.py",
            "salsa_v6/pilot.py",
            "salsa_v2/models/salsa_full.py",
            "salsa_v2/data.py",
            "salsa_v2/metrics.py",
        )
    ]
    meta = {
        "variant": "V8-probe",
        "test_access": False,
        "seeds": p.SEEDS,
        "splits": ex.SPLIT,
        "original": ex.SOURCE,
        "core": CORE,
        "val_sha": digest.hexdigest(),
        "weights": ex.old.WEIGHTS,
        "code": {x.name: sha(x) for x in sources},
        "argv": sys.argv,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "python": sys.version,
        "cell": ex.ev.CELL,
        "limits": [p.LIMIT, p.PAIR_LIMIT, p.SEARCH, p.N_DONORS],
        "bootstrap_draws": stats.DRAWS,
        "weather": p.WEATHERS,
    }
    out.mkdir(parents=True, exist_ok=True)
    mp = out / "manifest.json"
    if mp.exists():
        check(
            json.loads(mp.read_text(encoding="utf8")) == json.loads(json.dumps(meta)),
            "Environment or inputs changed",
        )
    else:
        check(not any(out.iterdir()), "Choose a new folder")
        write(mp, meta)
    for seed in p.SEEDS:
        folder = out / f"s{seed}"
        folder.mkdir(exist_ok=True)
        marker = folder / "complete.json"
        files = ("events.csv", "frames.npz")
        if marker.exists():
            check(
                json.loads(marker.read_text(encoding="utf8"))
                == {k: sha(folder / k) for k in files},
                "Changed seed",
            )
            continue
        print("Seed", seed, flush=True)
        model, head = ex.load_models(args.weights, args.original, seed, "cuda")
        evaluate(items, training, model, head, "cuda", folder)
        load_seed(out, seed, args.original, ref)
        write(marker, {k: sha(folder / k) for k in files})
        print("REPLAY_OK", seed, flush=True)
        del model, head
    result = report(out, args.original, args.core)
    write(out / "summary.json", result)
    print("E2", result["results"][stats.PRIMARY])
    package(out, args.original, args.core)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    for name in ("run", "verify"):
        parser = sub.add_parser(name)
        parser.add_argument(
            "--original",
            type=Path,
            default=p.ROOT / "backed_results/salsa_v62_20261214_211236.zip",
        )
        parser.add_argument(
            "--core",
            type=Path,
            default=p.ROOT / "backed_results/v7_20261215_124715_core5json.zip",
        )
        if name == "run":
            parser.add_argument("--weights", type=Path, default=ex.old.DEFAULT_OUT)
            parser.add_argument("--raw-root", type=Path)
            parser.add_argument("--root", required=True, type=Path)
            parser.add_argument("--out", required=True, type=Path)
        else:
            parser.add_argument("archive", type=Path)
    args = ap.parse_args()
    if args.action == "run":
        run(args)
    else:
        verify(args.archive, args.original, args.core)
        print("PASS_V8_AUDIT", sha(args.archive))
