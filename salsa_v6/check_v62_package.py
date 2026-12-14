"""Offline integrity check for a completed V6.2 return archive."""

import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

SEEDS = [42, 123, 2024]
ARMS = {"v2b", "point", "point_cap", "supported", "matched", "permuted"}
FILES = {"result.json", "comparison.csv", "frames.npz", "point.pth"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check(path):
    expected = {"manifest.json", "three_seed_val_v62.json"}
    expected.update(f"s{s}/{name}" for s in SEEDS for name in FILES | {"complete.json"})
    with ZipFile(path) as z:
        members = z.namelist()
        require(
            len(members) == 17 and set(members) == expected,
            f"Expected 17 files. Count={len(members)}, missing={expected - set(members)}, extra={set(members) - expected}",
        )
        require(z.testzip() is None, "Archive CRC failure")
        manifest = json.loads(z.read("manifest.json"))
        result = json.loads(z.read("three_seed_val_v62.json"))
        require(
            manifest["variant"] == "v6.2"
            and manifest["split"] == "dense_fog train/val",
            "Protocol mismatch",
        )
        require(
            manifest["test_access"] is False and result["test_access"] is False,
            "Unexpected test access",
        )
        require(
            result["primary"] == "point_vs_v2b"
            and result["seeds"] == SEEDS
            and result["new_seeds"] == SEEDS[1:],
            "Comparison or seeds mismatch",
        )
        reference = None
        for seed in SEEDS:
            folder = f"s{seed}/"
            hashes = json.loads(z.read(folder + "complete.json"))
            require(set(hashes) == FILES, folder + "complete.json keys")
            for name, digest in hashes.items():
                content = z.read(folder + name)
                require(
                    content and hashlib.sha256(content).hexdigest() == digest,
                    folder + name + " hash mismatch",
                )
            row = json.loads(z.read(folder + "result.json"))
            require(
                row["seed"] == seed
                and row["test_access"] is False
                and set(row["arms"]) == ARMS,
                folder + "metadata mismatch",
            )
            rows = list(
                csv.DictReader(
                    io.StringIO(z.read(folder + "comparison.csv").decode("utf-8-sig"))
                )
            )
            require(
                len(rows) == 24
                and {(r["model"], int(r["class_id"])) for r in rows}
                == {(arm, c) for arm in ARMS for c in (15, 16, 18, 19)},
                folder + "incomplete CSV",
            )
            with np.load(
                io.BytesIO(z.read(folder + "frames.npz")), allow_pickle=False
            ) as data:
                ids, seq, clean = data["ids"], data["seq"], data["clean"]
                require(
                    ids.shape == seq.shape == clean.shape == (78,)
                    and len(set(ids)) == 78
                    and len(set(seq)) == 21
                    and clean.sum() == 11,
                    folder + "unexpected frames",
                )
                gt = data["v2b"].sum(1)
                if reference is None:
                    reference = ids, seq, clean, gt
                for left, right in zip(reference, (ids, seq, clean, gt)):
                    np.testing.assert_array_equal(
                        left, right, err_msg=folder + "frame alignment"
                    )
                for arm in ARMS:
                    matrix = data[arm]
                    require(
                        matrix.shape == (78, 20, 20) and (matrix >= 0).all(),
                        folder + arm + " bad matrix",
                    )
                    np.testing.assert_array_equal(
                        matrix.sum(1), gt, err_msg=folder + arm + " changed truth"
                    )
                    if arm != "v2b":
                        changes = data["transitions_" + arm]
                        require(
                            changes.shape == (20, 20, 20) and (changes >= 0).all(),
                            folder + arm + " bad counts",
                        )
                        np.testing.assert_array_equal(
                            matrix.sum(0) - data["v2b"].sum(0),
                            changes.sum(0) - changes.sum(1),
                            err_msg=folder + arm + " transition mismatch",
                        )
        return result["comparisons"]["point_vs_v2b"]["evidence"]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python check_v62_package.py <return.zip>")
    print("PASS_ARTIFACTS", check(Path(sys.argv[1])))
