"""Deterministic synthetic contracts. No host data or CUDA needed."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import experiment as ex
import main
import numpy as np
import relations as rel
import study
import torch


class RelationTests(unittest.TestCase):
    def test_brute_force_and_void(self):
        rng = np.random.default_rng(17)
        x = rng.uniform(-1, 1, (200, 3)).astype(np.float32)
        x[:3] = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.8]]
        values = rng.normal(size=(200, 5)) ** 2
        cells = np.floor(x / np.asarray(rel.CELL, np.float32))
        truth = []
        for i, row in enumerate(cells):
            same = (cells[:, :2] == row[:2]).all(1)
            same[i] = False
            truth.append(
                [
                    values[same & condition].sum(0)
                    for condition in (
                        cells[:, 2] == row[2],
                        cells[:, 2] < row[2],
                        cells[:, 2] > row[2],
                    )
                ]
            )
        np.testing.assert_allclose(rel.neighbors(x, values), truth, atol=1e-10)
        c, p, a = rel.observe(x[:3], np.array([16, 20, 15]))
        self.assertEqual(p[0, 0, 15], 1)
        self.assertEqual(c[0, 0, 15].sum(), 0)
        self.assertEqual(c[0, 2, 15, 14], 1)
        self.assertEqual(c[0, 1, 14, 15], 1)
        self.assertEqual(a.sum(), 2)

    def test_null_keeps_margins(self):
        c = np.random.default_rng(3).random((4, 3, 3, 19, 19))
        null = rel.null_counts(c)
        for axis in (-1, -2):
            np.testing.assert_allclose(c.sum(axis), null.sum(axis))
        np.testing.assert_allclose(rel.null_counts(null), null)

    def test_interaction_invariance(self):
        rng = np.random.default_rng(5)
        ref = rel.normalize(rng.random((3, 3, 19)))
        additive = rng.normal(size=(4, 3, 3, 4, 1)) + rng.normal(size=(4, 3, 3, 1, 19))
        np.testing.assert_allclose(rel.interaction(additive, ref), 0, atol=1e-12)
        signal = rng.normal(size=additive.shape)
        out = rel.interaction(signal, ref)
        np.testing.assert_allclose(
            out, rel.interaction(signal + additive, ref), atol=1e-12
        )
        np.testing.assert_allclose((out * ref[..., None, :]).sum(-1), 0, atol=1e-12)
        self.assertGreater(np.max(abs(out)), 1)

    def test_strong_diagonal_and_interaction(self):
        c = np.zeros((4, 3, 3, 19, 19))
        c[..., 0, 0] = 1e6
        c[..., 1, 1] = 1e6
        c[0, ..., 0, 1] = 50
        shared, marginal, conditional = rel.fit(c)
        for a in (shared, marginal, conditional):
            np.testing.assert_allclose(a.sum(-1), 1)
        regular = c + 8 * shared
        np.testing.assert_allclose(
            (marginal * regular.sum(-1, keepdims=True)).sum(-2),
            regular.sum(-2),
            atol=0.003,
        )
        x = np.zeros_like(c)
        for w in range(4):
            for a in (0, 1):
                x[w, ..., a, (a + w) % 2] = 10000
        loss = rel.losses(rel.fit(x), 0, x[0]).sum((0, 1, 2))
        self.assertGreater((loss[2] - loss[3]) / loss[0], 0.5)
        null = rel.null_counts(x)
        neg = rel.losses(rel.fit(null), 0, null[0]).sum((0, 1, 2))
        self.assertLess(abs((neg[2] - neg[3]) / neg[0]), 0.01)

    def test_popularity_shift_vs_actual_pair_shift(self):
        # The center class populations differ in the positive case, but each
        # estimate is scored on conditional distributions, not joint counts.
        for altered in (False, True):
            counts = np.zeros((4, 3, 3, 19, 19))
            for w in range(4):
                for center in np.asarray(rel.TARGETS) - 1:
                    row = np.ones(19)
                    row[14], row[15] = (10, 80) if w % 2 else (80, 10)
                    if altered:
                        row[14 if (center + w) % 2 == 0 else 15] *= 5
                    counts[w, :, :, center] = row * 100
            tables = rel.fit(counts)
            for w in range(4):
                score = rel.losses(tables, w, counts[w]).sum((0, 1, 2))
                delta = (score[2] - score[3]) / score[0]
                matrix = rel.evidence(tables, np.ones((4, 3, 19)), w, np.eye(4)[w])[
                    "blind"
                ]
                if altered:
                    self.assertGreater(delta, 0.09)
                    self.assertGreater(np.max(abs(matrix)), 0.8)
                else:
                    self.assertLess(abs(delta), 1e-5)
                    np.testing.assert_allclose(matrix, 0, atol=1e-12)

    def test_no_weather_label_for_blind(self):
        rng = np.random.default_rng(982)
        x = np.array([[1.0, 1.0, i] for i in range(5)])
        t = rel.fit(rng.uniform(0, 1000, (4, 3, 3, 19, 19)))
        args = (
            rng.random((5, 4)),
            x,
            rel.normalize(rng.random((5, 19))),
            np.arange(5),
            t,
            np.ones((4, 3, 19)),
        )
        a, b = [rel.correct(*args, w, np.array([0.7, 0.1, 0.1, 0.1])) for w in (0, 2)]
        for k in (
            "blind",
            "uniform",
            "cross_only",
            "same_only",
            "blind_prior",
            "blind_marginal",
            "blind_raw",
        ):
            np.testing.assert_array_equal(a[k], b[k])
        np.testing.assert_allclose(
            a["blind"] - a["point"],
            a["cross_only"] + a["same_only"] - 2 * a["point"],
            atol=1e-12,
        )
        self.assertFalse(np.allclose(a["weather"], b["weather"]))

    def test_matched_cell_requires_four_weather_support(self):
        weather = np.arange(4)
        obs = np.zeros((4, 3, 3, 19, 5))
        obs[:, 0, 1, 15, :] = [35, 40, 35, 28, 30]
        obs[:3, 0, 1, 14, :] = [500, 40, 90, 0, 30]
        result = study.common_strata({"observed": obs, "shuffled": obs}, weather)
        self.assertEqual(result["eligible_strata"], 1)
        self.assertAlmostEqual(result["macro"]["marginal_minus_weather"], 0.2)
        self.assertEqual(result["macro"]["excess_over_null"], 0.0)

    def test_matched_trunk_ties_and_immutable(self):
        n = len(rel.ARMS) - 1
        row = {
            "margin": np.zeros((4, n)),
            "offset": np.array([0, 4]),
            "truth": np.array([15, 15, 16, 16]),
            "trunk": np.tile(np.array([False, False, True, False])[:, None], (1, n)),
        }
        m = np.zeros((1, 20, 20), int)
        m[0, 16, 16] = 2
        m[0, 16, 15] = 3
        row.update({k: m for k in rel.ARMS})
        report = study.equal_recall(row, np.array([0]))["dense_fog"]["arms"]["blind"]
        self.assertEqual(report["TP_bounds"], [1, 3])
        self.assertEqual(report["expected_vegetation_FP"], 4)

    def test_sequence_purge_and_val_isolation(self):
        rng = np.random.default_rng(4)
        d = {
            "train": np.array([True] * 8 + [False] * 4),
            "weather": np.tile(np.arange(4), 3),
            "seq": np.array(["same"] * 4 + ["other"] * 4 + ["same"] * 4),
            "counts": rng.random((12, 3, 3, 19, 19)),
            "anchors": rng.random((12, 3, 19)),
            "signature": rng.random((12, 8)),
        }
        a = study.folds(d)
        d["counts"][d["seq"] == "same"] *= 1234
        d["anchors"][~d["train"]] *= 1234
        b = study.folds(d)
        for key in ("shared", "marginal", "conditional", "sensor_weights", "anchors"):
            np.testing.assert_array_equal(a[key], b[key])
        self.assertFalse(np.array_equal(a["observed"], b["observed"]))
        self.assertEqual(a["train_n"].tolist(), [[1, 1, 1, 1]])


class ToyModel:
    def forward_with_d1(self, x):
        out = torch.zeros((1, 20, 64, 2048))
        for i, c in enumerate(rel.TARGETS):
            out[0, c, :, i] = 2
        return out, out


class Integration(unittest.TestCase):
    def test_full_files_and_corruption(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "result"
            splits = root / "02_processed/splits"
            splits.mkdir(parents=True)
            protocol = {}
            for w, name in enumerate(rel.WEATHER):
                rv = root / "02_processed/rangeview" / name
                raw = root / "01_data/SemanticSTF" / name / "velodyne"
                rv.mkdir(parents=True)
                raw.mkdir(parents=True)
                names = [f"toy{w}{i}_000" for i in range(4)]
                p = splits / (name + "_split.json")
                p.write_text(
                    json.dumps(
                        {
                            "train": names[:2],
                            "val": names[2:],
                            "test": ["MUST_NOT_OPEN"],
                        }
                    )
                )
                protocol[name] = (main.sha(p), 2, 2)
                for i, fid in enumerate(names):
                    points = np.array(
                        [[1.0, 1.0, j, 10.0, 63.0] for j in range(4)], np.float32
                    )
                    points.tofile(raw / (fid + ".bin"))
                    idx = np.full((64, 2048), -1, np.int32)
                    idx[0, :4] = np.arange(4)
                    y = np.zeros_like(idx)
                    y[0, :4] = np.roll(rel.TARGETS, i)
                    x = np.zeros_like(idx, dtype=np.float32)
                    x[0, :4] = np.linalg.norm(points[:, :3], axis=1)
                    np.savez_compressed(
                        rv / (fid + ".npz"),
                        range=x,
                        intensity=x * 0,
                        label=y,
                        mask=idx >= 0,
                        point_idx=idx,
                    )
            args = SimpleNamespace(
                out=out,
                root=root,
                raw_root=root / "01_data/SemanticSTF",
                action="observe",
                original=None,
            )
            with patch.object(ex, "SPLIT", protocol):
                main.run(args)
                self.assertEqual(
                    main.verify(root / "result_observe.zip"), "PASS_V7_OBSERVE"
                )
                self.assertEqual(
                    len(
                        (out / "transitions.csv")
                        .read_text(encoding="utf-8")
                        .splitlines()
                    ),
                    5473,
                )
                compared = main.compare(
                    root / "result_observe.zip", root / "joint.json"
                )
                self.assertEqual(compared["source_version"], "V7.1")
                data = main.load(out / "observations.npz")
                legacy = root / "legacy"
                legacy.mkdir()
                info = main.read(out / "manifest.json")
                info["variant"] = "V7.0"
                oldtab = study.folds(data, rel.fit)
                ex.v.write(legacy / "manifest.json", info)
                main.save(legacy / "observations.npz", data)
                main.save(legacy / "tables.npz", oldtab)
                study.transition_csv(legacy / "transitions.csv", data)
                ex.v.write(
                    legacy / "relations.json", main.relation_report(data, oldtab)
                )
                main.package(legacy, False, None)
                back = main.compare(
                    root / "legacy_observe.zip", root / "old-vs-joint.json"
                )
                main.same(compared["reports"], back["reports"])
                self.assertFalse(back["segmentation_recomputed"])
                with self.assertRaises(ValueError):
                    main.compare(root / "legacy_observe.zip", root / "joint.json")
                tab = main.load(out / "tables.npz")
                row = ex.evaluate(
                    ex.datasets(root, args.raw_root),
                    tab,
                    ToyModel(),
                    ex.ev.Readout().eval(),
                    "cpu",
                )
                main.validate_run(data, row)
                old = root / "source.zip"
                with ZipFile(old, "w") as z:
                    for seed in main.SEEDS:
                        buf = io.BytesIO()
                        np.savez(
                            buf,
                            ids=data["ids"][~data["train"]][:2],
                            v2b=row["v2b"][:2],
                            point=row["point"][:2],
                        )
                        z.writestr(f"s{seed}/frames.npz", buf.getvalue())
                        main.save(out / f"s{seed}.npz", row)
                metrics, curves = main.summaries(data, [row] * 3)
                ex.v.write(out / "segmentation.json", metrics)
                ex.v.write(out / "equal_recall.json", curves)
                with patch.object(ex, "SOURCE", main.sha(old)):
                    main.package(out, True, old)
                archive = root / "result_full.zip"
                with ZipFile(archive, "a") as z:
                    z.writestr("rogue", "invalid")
                with self.assertRaisesRegex(ValueError, "ZIP members"):
                    main.verify(archive)
                row["point"][0, 1, 1] += 1
                with self.assertRaises(AssertionError):
                    main.validate_run(data, row)
                (splits / "rain_split.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "Wrong split"):
                    ex.datasets(root, args.raw_root)
