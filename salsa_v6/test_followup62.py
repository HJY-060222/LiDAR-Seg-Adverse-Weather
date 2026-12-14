"""Synthetic only. Never reads local training data or credentials."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bench62 as bench
import confirm62 as old
import controls62 as ctl
import evidence as ev
import followup62 as follow
import numpy as np
import pilot
import torch


class FollowupTests(unittest.TestCase):
    def test_bands_and_empty_side(self):
        xyz = torch.tensor(
            [
                [0.0, 0.0, 0.6],
                [0.0, 0.0, 0.1],
                [0.0, 0.0, 0.7],
                [0.0, 0.0, 1.2],
                [1.0, 1.0, 0.0],
            ]
        )
        p = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])[:, None].expand(-1, 4)
        result = ctl.semantic_controls(xyz, p)
        torch.testing.assert_close(
            result["inclusive"][0, :, 0], torch.tensor([2.0, 8 / 3])
        )
        torch.testing.assert_close(
            result["undirected"][0, :, 0], torch.tensor([3.0, 3.0])
        )
        torch.testing.assert_close(result["pillar"][1, :, 0], torch.tensor([0.0, 2.5]))
        for x in result.values():
            self.assertFalse(x[4].any())
        self.assertEqual(
            ctl.semantic_controls(xyz[:0], p[:0])["pillar"].shape, (0, 2, 4)
        )

    def test_project_and_point_only(self):
        raw = np.array(
            [
                [2, 0, 0, 20, 63],
                [1, 0, 0, 51, 63],
                [1, 0, 0, 62, 63],
                [1, 0, 0, 255, 64],
            ],
            np.float32,
        )
        x, mask, idx, _lin, ok, _ = bench.project(raw, "cpu")
        self.assertEqual(int(mask.sum()), 1)
        self.assertEqual(int(idx[1024]), 1)
        self.assertFalse(ok[-1])
        self.assertAlmostEqual(float(x[1, 0, 1024]), 0.2)
        z = torch.rand(20, 3, 4)
        z[15] = 1.5
        z[16, 0] = 1.6
        d = torch.rand(20, 3, 4)
        xyz = torch.zeros(3, 4, 3)
        xyz[:, :, 2] = torch.arange(3)[:, None]
        mask = torch.ones(3, 4, dtype=torch.bool)
        mask[0, 0] = False
        head = ev.Readout()
        with torch.no_grad():
            head.net[-1].bias[1] = 2
        fields = ev.scan_inputs(z, d, xyz, mask, with_control=True)
        expected = z.argmax(0)
        expected.flatten()[fields["index"]] = ev.winners(
            head(fields["local"], fields["point"], fields["base"]), fields["allowed"]
        )
        torch.testing.assert_close(bench.refine(z, d, xyz[mask], mask, head), expected)

    def test_archive_to_controls_and_back(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pilot, "EPOCHS", 1):
            root = Path(tmp)
            raw = root / "original"
            out = root / "out"
            raw.mkdir()
            out.mkdir()

            class Frozen:
                def forward_with_d1(self, x):
                    z = torch.zeros(1, 20, 3, 4)
                    z[:, 15] = 1
                    z[:, 16, 0] = 1.5
                    return z, z

            class Scans:
                def __init__(self, ids):
                    self.ids = ids

                def __getitem__(self, i):
                    xyz = torch.zeros(3, 4, 3)
                    xyz[:, :, 2] = torch.arange(3)[:, None] + 1
                    mask = torch.ones(3, 4, dtype=torch.bool)
                    target = torch.tensor([[15, 16, 18, 19]] * 3)
                    target[0, 0] = 0
                    return (
                        torch.stack((xyz.norm(dim=2), torch.ones(3, 4))),
                        target,
                        mask,
                        {"xyz": xyz.numpy(), "gather_ok": mask.numpy()},
                    )

            ids = np.asarray(
                [f"a{i % 16}_{i}" if i < 67 else f"b{i % 5}_{i}" for i in range(78)]
            )
            seq = np.asarray([x.split("_")[0] for x in ids])
            clean = np.arange(78) >= 67
            val, train = Scans(ids), Scans(["train"])
            model = Frozen()
            head = ev.Readout()
            rows = [
                pilot.extract(model, val[i], fid, "cpu", capacity=True)
                for i, fid in enumerate(ids)
            ]
            arrays, _ = old.evaluate(rows, head, "cpu")
            refs = {s: arrays["v2b"] for s in old.SEEDS}
            manifest = {
                "variant": "v6.2",
                "split": "dense_fog train/val",
                "test_access": False,
                "split_sha": pilot.SPLIT,
                "code": {
                    p.name: pilot.sha(p)
                    for p in follow.SOURCES
                    if p.name
                    in (
                        "pilot.py",
                        "evidence.py",
                        "confirm62.py",
                        "point62.py",
                        "data.py",
                        "salsa_full.py",
                        "metrics.py",
                    )
                },
                "weights": old.WEIGHTS,
                "references": {s: "mock" for s in old.SEEDS},
            }
            pilot.write(raw / "manifest.json", manifest)
            for s in old.SEEDS:
                d = raw / f"s{s}"
                d.mkdir()
                torch.save(head.state_dict(), d / "point.pth")
                np.savez_compressed(
                    d / "frames.npz", ids=ids, seq=seq, clean=clean, **arrays
                )
                r = {
                    "seed": s,
                    "test_access": False,
                    "weight_sha256": old.WEIGHTS[s],
                    "reference_sha256": "mock",
                    "arms": {
                        k: pilot.summarize(arrays[k], refs[s], seq, clean)
                        for k in follow.archive.ARMS
                    },
                }
                pilot.write(d / "result.json", r)
                pilot.write_comparison(d / "comparison.csv", r)
                pilot.write(d / "complete.json", follow.hashes(d, follow.archive.FILES))
            pilot.write(
                raw / "three_seed_val_v62.json", old.aggregate(raw, clean, seq, ids)
            )
            follow.recover(raw)
            audited = follow.audit(
                root / "original.zip", root / "copy", ids, seq, clean, refs
            )
            pilot.write(out / "audit.json", audited)
            pilot.write(
                out / "manifest.json",
                {"test_access": False, "original_sha256": audited["original_sha256"]},
            )
            for s in old.SEEDS:
                follow.run_seed(
                    s,
                    model,
                    head,
                    raw / f"s{s}",
                    train,
                    val,
                    seq,
                    clean,
                    out / f"s{s}",
                    "cpu",
                )
            pilot.write(out / "comparisons.json", follow.aggregate(out))
            timing = {"ids": ids}
            paths = {}
            for k in ("v2b_fp32", "point_fp32", "v2b_amp", "point_amp"):
                cm = refs[42]
                timing[k + "_cm"] = cm
                timing[k + "_ms"] = np.ones((5, 78))
                timing[k + "_projection"] = np.zeros((78, 3))
                paths[k] = dict(
                    bench.latency(timing[k + "_ms"]),
                    F=pilot.frame_miou(cm),
                    global_iou=pilot.global_miou(cm.sum(0))[0],
                    changed_cm_frames=0,
                    projection_mismatch_pixels=0,
                    exact_cm_and_index=True,
                    timing_le_30ms=True,
                )
            np.savez_compressed(out / "timing.npz", **timing)
            pilot.write(
                out / "bench.json",
                {
                    "test_access": False,
                    "seed": 42,
                    "warmup": 50,
                    "repeats": 5,
                    "paths": paths,
                },
            )
            pilot.write(out / "sha256.json", follow.hashes(out, follow.FILES))
            follow.package(
                out, root / "new.zip", follow.FILES + ["sha256.json"], follow.verify
            )
            self.assertEqual(len(follow.FILES) + 1, 21)
            follow.verify(root / "new.zip", root / "original.zip")
            (out / "s42/comparison.csv").write_text("broken")
            with self.assertRaises(ValueError):
                follow.package(
                    out, root / "bad.zip", follow.FILES + ["sha256.json"], follow.verify
                )
            self.assertFalse((root / "bad.zip").exists())
