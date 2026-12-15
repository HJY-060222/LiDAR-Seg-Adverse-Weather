"""CPU tests including path isolation, missing support, and an end-to-end return."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import audit_v8 as audit
import numpy as np
import probe as p
import statistics_v8 as stats
import study
import torch


class FakeBackbone:
    def __init__(self, linked=True):
        self.linked = linked

    def forward_with_d1(self, x):
        n, _, h, w = x.shape
        z = torch.zeros(n, 20, h, w)
        z[:, 15] = 1
        z[:, 16, :, 7] = 2
        if self.linked:
            z[:, 16, 1, :6] = x[:, 1, 0, 2, None] * 0.5
        return z, z


def sample():
    xyz = np.zeros((2, 8, 3), np.float32)
    xyz[:, :, 0] = 2.0
    xyz[0, :, 0] = 2.45
    xyz[0, 2, 0] = 2.0
    xyz[1, :, 2] = 0.7
    x = torch.ones(2, 2, 8)
    x[0] = torch.as_tensor(np.linalg.norm(xyz, axis=2))
    y = np.full(16, 15)
    y[3] = 0
    mask = torch.ones(2, 8, dtype=torch.bool)
    return x, y, mask, xyz


def head():
    model = p.ev.Readout()
    with torch.no_grad():
        for x in model.parameters():
            x.zero_()
        model.net[2].bias[1] = 2.0
        model.net[0].weight[0, 20 + 9] = 1.0
        model.net[2].weight[1, 0] = 2.0
    return model.eval()


class Mechanism(unittest.TestCase):
    def test_e1_uses_other_layers_and_truth(self):
        xyz = np.array(
            [[1, 0, 0], [1, 0, 0.1], [1, 0, 0.8], [1, 0, 1.4], [1, 0, 2]], np.float32
        )
        out = p.dependence(
            xyz,
            np.array([15, 15, 15, 0, 16]),
            np.array([15, 16, 16, 16, 16]),
            np.ones(5),
            np.zeros(5, bool),
        )
        np.testing.assert_allclose(out.sum(0), [1, 1, 2, 1.5])

    def test_e2_only_context_and_no_truth_in_plan(self):
        args = sample()
        rows = []
        for linked in [False, True]:
            _values, events = p.scan(
                FakeBackbone(linked), head(), args, "toy", 0, "cpu"
            )
            event = next(e for e in events if e["panel"] == 2 and e["pixel"] == 2)
            self.assertNotEqual(event["control"], 2)
            self.assertAlmostEqual(event["placebo_donor_l1"], 0.0)
            if linked:
                self.assertGreater(event["center_donor_l1"], 0)
                self.assertLess(event["center_margin"], event["placebo_margin"])
            else:
                self.assertAlmostEqual(event["center_margin"], event["placebo_margin"])
            rows.append(events)
        x, y, mask, xyz = args
        _, flip = p.scan(
            FakeBackbone(), head(), (x, np.full_like(y, 16), mask, xyz), "toy", 0, "cpu"
        )
        for a, b in zip(rows[1], flip, strict=True):
            self.assertEqual(
                {k: v for k, v in a.items() if k not in ("truth", "boundary")},
                {k: v for k, v in b.items() if k not in ("truth", "boundary")},
            )
        np.testing.assert_array_equal(x[1], np.ones((2, 8)))

    def test_equal_budget_and_geometry(self):
        _x, _y, _mask, _xyz = sample()
        _, rows = p.scan(FakeBackbone(), head(), sample(), "toy", 0, "cpu")
        row = next(e for e in rows if e["panel"] == 3)
        self.assertLessEqual(row["small"], np.sqrt(2))
        self.assertGreaterEqual(row["large"], 3)
        self.assertTrue(
            {row["compact_a"], row["compact_b"]}.issubset(set(range(8, 16)))
        )
        ctx = np.arange(16, dtype=float)
        out = p.replace_votes(
            ctx, [np.array([0]), np.array([1, 2, 3, 4])], np.eye(5, 4), removed=[1, 2]
        )
        np.testing.assert_array_equal(out[4:8], ctx[4:8])
        np.testing.assert_array_equal(out[12:], ctx[12:])
        np.testing.assert_allclose(out[8:12], [0, 0, 0, 0.5])

    def test_estimates_have_expected_sign_and_missingness(self):
        seq = np.array([f"group{i}" for i in range(8)])
        weather = np.repeat(np.arange(4), 2)
        values = {"ids": seq, "seq": seq, "strata": np.zeros((8, 54, 4))}
        rows = [
            {
                "frame": i,
                "panel": 2,
                "truth": t,
                "distance": 5,
                "confidence": 0.8,
                "below": 2,
                "above": 1,
                "boundary": 0,
                "point_margin": 2,
                "center_margin": 0 if t == 15 else 1.5,
                "placebo_margin": 1.9,
                "center_pred": 16,
                "placebo_pred": 16,
                "center_donor_l1": 0.05,
                "placebo_donor_l1": 0.02,
            }
            for i in range(8)
            for t in (15, 16)
        ]
        terms = stats.frame_terms(values, rows)
        result = stats.aggregate([terms] * 3, weather, seq)
        self.assertAlmostEqual(result[stats.PRIMARY]["macro"], 1.5)
        np.testing.assert_allclose(result[stats.PRIMARY]["macro_ci95"], [1.5, 1.5])
        self.assertAlmostEqual(result["E2_stratified"]["macro"], 1.5)
        self.assertIsNone(result["E3_spread_accuracy_gain"]["macro"])
        terms[:2] = 0
        missing = stats.aggregate([terms] * 3, weather, seq)[stats.PRIMARY]
        self.assertIsNone(missing["macro"])
        self.assertIsNone(missing["macro_ci95"])

    def test_unavailable_control(self):
        xy = np.array([[0, 0], [0, 1]])
        self.assertIsNone(
            p.match_placebo(
                0,
                np.array([1]),
                xy,
                np.array([[0, 1]]),
                np.ones(2),
                np.full(2, 15),
                np.zeros(2),
            )
        )
        self.assertIsNone(p.choose_pairs(0, np.arange(3), xy, None, None, None))


class Package(unittest.TestCase):
    def test_2576751_pixel_fixture_if_bundled(self):
        root = p.ROOT / "backed_results"
        old = root / "salsa_v62_20261214_211236.zip"
        core = root / "v7_20261215_124715_core5json.zip"
        if not old.exists() or not core.exists():
            self.skipTest("Reference ZIPs in external directory")
        ref = audit.references(old, core)
        with ZipFile(old) as z:
            for j, s in enumerate(p.SEEDS):
                with np.load(
                    io.BytesIO(z.read(f"s{s}/frames.npz")), allow_pickle=False
                ) as data:
                    for key in ("v2b", "point"):
                        self.assertEqual(int(data[key].sum()), 2576751)
                        self.assertAlmostEqual(
                            float(study.miou(data[key]).mean()),
                            ref["dense_fog"]["metrics"][key][j]["F"],
                        )

    def test_roundtrip_and_reject_corruption(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "probe"
            out.mkdir()
            old, core = root / "original.zip", root / "core.zip"
            items = [
                (w, False, f"seq{w}{j}_000", None, j)
                for w in range(4)
                for j in range(2)
            ]
            with patch.object(p.ex, "inputs", lambda item: sample()):
                for seed in p.SEEDS:
                    d = out / f"s{seed}"
                    d.mkdir()
                    audit.evaluate(items, set(), FakeBackbone(), head(), "cpu", d)
            with np.load(out / "s42/frames.npz") as data:
                with ZipFile(old, "w") as z:
                    for seed in p.SEEDS:
                        buf = io.BytesIO()
                        np.savez_compressed(
                            buf,
                            ids=data["ids"][:2],
                            v2b=data["v2b"][:2],
                            point=data["point"][:2],
                        )
                        z.writestr(f"s{seed}/frames.npz", buf.getvalue())
                runs = {k: np.stack([data[k]] * 3) for k in ("v2b", "point")}
                # Synthetic reference scores follow the exact archived metric contract.
                for k in p.rel.ARMS:
                    runs.setdefault(k, runs["point"])
                scores = study.segment_summary(
                    {
                        "train": np.zeros(8, bool),
                        "seq": data["seq"],
                        "weather": data["weather"],
                    },
                    runs,
                )
            with ZipFile(core, "w") as z:
                z.writestr(
                    "manifest.json",
                    json.dumps({"seeds": p.SEEDS, "test_access": False}),
                )
                z.writestr(
                    "segmentation.json", json.dumps(dict(**scores, test_access=False))
                )
            with (
                patch.object(audit, "CORE", audit.sha(core)),
                patch.object(p.ex, "SOURCE", audit.sha(old)),
                patch.object(p.ex, "SPLIT", {k: ("fake", 0, 2) for k in p.WEATHERS}),
            ):
                audit.write(
                    out / "manifest.json",
                    {
                        "variant": "V8-probe",
                        "test_access": False,
                        "core": audit.CORE,
                        "original": p.ex.SOURCE,
                        "seeds": p.SEEDS,
                        "splits": p.ex.SPLIT,
                    },
                )
                audit.write(out / "summary.json", audit.report(out, old, core))
                audit.package(out, old, core)
                package = out.with_suffix(".zip")
                with ZipFile(package, "a") as z:
                    z.writestr("extra.file", "bad")
                with self.assertRaisesRegex(ValueError, "Names"):
                    audit.verify(package, old, core)
