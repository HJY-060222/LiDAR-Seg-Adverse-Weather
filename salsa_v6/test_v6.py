"""Contract tests using synthetic inputs, including the real V2 on-disk reader."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from evidence import Readout, column_votes, donors, predict, winners
from pilot import (
    SalsaNextLite,
    ShapeRangeViewDataset,
    delta,
    evaluate,
    extract,
    fit,
    frame_loss,
    oracle,
    summarize,
    verdict,
)


class EvidenceTests(unittest.TestCase):
    def test_equal_band_vote_excludes_whole_center(self):
        xyz = torch.tensor(
            [
                [0.1, 0.1, 0.1],
                [0.1, 0.1, 0.2],
                [0.1, 0.1, 0.5],
                [0.1, 0.1, 0.6],
                [0.1, 0.1, 0.9],
                [0.1, 0.1, -0.1],
                [0.5, 0.1, 0.5],
            ]
        )
        probs = torch.eye(4)[[0, 0, 1, 1, 2, 3, 0]]
        v = column_votes(xyz, probs)
        torch.testing.assert_close(v[0, :4], torch.tensor([0.0, 0.0, 0.0, 1.0]))
        torch.testing.assert_close(v[0, 8:12], torch.tensor([0.0, 0.5, 0.5, 0.0]))
        point = column_votes(xyz, probs, point_weighted=True)
        torch.testing.assert_close(
            point[0, 8:12], torch.tensor([0.0, 2 / 3, 1 / 3, 0.0])
        )
        torch.testing.assert_close(v[:, 12:], point[:, 12:])
        probs[:2] = torch.tensor([0.0, 0.0, 1.0, 0.0])
        torch.testing.assert_close(v[:2], column_votes(xyz, probs)[:2])
        self.assertEqual(v[-1].count_nonzero(), 0)

    def test_random_cloud_reference_and_order(self):
        g = torch.Generator().manual_seed(0)
        xyz = torch.rand(160, 3, generator=g) * 2 - 1
        probs = torch.rand(160, 4, generator=g)
        bands = (xyz / torch.tensor([0.35, 0.35, 0.4])).floor()
        out = column_votes(xyz, probs)
        for i, b in enumerate(bands):
            same = (bands[:, :2] == b[:2]).all(1)
            for sign, offset in ((-1, 0), (1, 8)):
                selected = same & ((bands[:, 2] - b[2]) * sign > 0)
                levels = bands[selected, 2].unique()
                votes = [
                    probs[same & (bands[:, 2] == level)].mean(0) for level in levels
                ]
                expected = torch.stack(votes).mean(0) if votes else torch.zeros(4)
                torch.testing.assert_close(out[i, offset : offset + 4], expected)
        order = torch.randperm(len(xyz), generator=g)
        torch.testing.assert_close(column_votes(xyz[order], probs[order]), out[order])

    def test_guard_and_zero_start(self):
        z = torch.randn(10, 4)
        h = Readout()
        self.assertEqual(sum(p.numel() for p in h.parameters()), 1972)
        torch.testing.assert_close(h(torch.rand(10, 20), torch.rand(10, 16), z), z)
        allowed = torch.tensor([True, False, True, False])
        z[:, 1] = 1000
        self.assertFalse((winners(z, allowed) == 16).any())

    def test_no_context_and_empty_scan(self):
        model = SalsaNextLite().eval()
        head = Readout()
        x = torch.randn(2, 8, 16)
        for flag in (True, False):
            pred = predict(
                model,
                head,
                x,
                np.zeros((8, 16, 3), np.float32),
                torch.full((8, 16), flag),
            )
            self.assertTrue(torch.equal(pred, model(x[None])[0][0].argmax(0)))

    def test_donors(self):
        v = np.zeros((6, 16))
        v[:, 0] = np.arange(6)
        d = np.array([2, 3, 16, 21, 45, 2])
        order = donors(v, d, "seq_1")
        np.testing.assert_array_equal(
            order, [5, 0, 3, 2, 4, 1] if order[0] == 5 else [1, 5, 3, 2, 4, 0]
        )
        np.testing.assert_array_equal(order, donors(v, d, "seq_1"))

    def test_loss_with_outside_negative(self):
        z = torch.zeros(3, 4, requires_grad=True)
        loss = frame_loss(z, torch.tensor([15, 16, 9]), torch.zeros(20, 20))
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertLess(z.grad[0, 0], 0)
        self.assertLess(z.grad[1, 1], 0)

    def test_real_data_interface_and_parity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rv = root / "02_processed" / "rangeview" / "dense_fog"
            raw = root / "01_data" / "SemanticSTF" / "dense_fog" / "velodyne"
            splits = root / "02_processed" / "splits"
            for path in (rv, raw, splits):
                path.mkdir(parents=True)
            (splits / "dense_fog_split.json").write_text(
                json.dumps({"val": ["mock_1"]})
            )
            mask = np.zeros((64, 2048), bool)
            mask[:8, :16] = True
            y = np.where(mask, 15, 0)
            y[:4, :16] = 16
            y[0, 0] = 20
            points = np.zeros((128, 5), np.float32)
            points[:, 0] = np.arange(128) % 16 + 1
            points[:, 2] = np.arange(128) // 16
            points.tofile(raw / "mock_1.bin")
            ix = np.full(mask.shape, -1)
            ix[mask] = np.arange(128)
            r = np.zeros_like(mask, dtype=np.float32)
            r[mask] = np.linalg.norm(points[:, :3], axis=1)
            np.savez(
                rv / "mock_1.npz",
                range=r,
                intensity=mask.astype(np.float32),
                mask=mask,
                label=y,
                point_idx=ix,
            )
            ds = ShapeRangeViewDataset(root, "dense_fog", "val")
            with self.assertRaises(ValueError):
                ShapeRangeViewDataset(root, "dense_fog", "test")
            sample = ds[0]
            self.assertIsInstance(sample[3]["xyz"], np.ndarray)
            model = SalsaNextLite().eval()
            with torch.no_grad():
                model.head.weight.zero_()
                model.head.bias.zero_()
                model.head.bias[15] = 1
            row = extract(model, sample, "mock_1", "cpu")
            self.assertEqual(row["baseline"].sum(), 127)
            self.assertEqual(oracle(row)[15, 16], 63)
            # Add a second predicted group class for the readout experiment.
            row["allowed"][1] = True
            for arm in ("height", "mismatch", "point", "local"):
                head, losses = fit([row], arm, "cpu")
                self.assertTrue(np.isfinite(losses).all())
                cm, changes = evaluate([row], head, arm, "cpu")
                np.testing.assert_array_equal(
                    cm[0] - row["baseline"], changes.sum(0) - changes.sum(1)
                )
            row["allowed"][1] = False
            cm, _ = evaluate([row], head, "height", "cpu")
            p = predict(model, head, sample[0], sample[3]["xyz"], sample[2])
            self.assertTrue((p == 15).all())
            np.testing.assert_array_equal(cm[0], row["baseline"])
            with self.assertRaisesRegex(ValueError, "xyz"):
                sample[3]["xyz"][0, 0, 0] += 3
                extract(model, sample, "mock_1", "cpu")

    def test_paired_metrics_and_gate(self):
        c = np.zeros((2, 20, 20), int)
        c[0, 15, 16] = 10
        c[1, 15, 15] = 10
        seq = np.array(["a", "b"])
        base = summarize(c, c, seq, np.array([True, False]))
        self.assertEqual(base["delta_F"], 0)
        self.assertEqual(base["blank"][16]["frames"], 1)
        self.assertEqual(delta(c, c, seq)["sequence_F_CI95"], [0.0, 0.0])
        ref = dict(delta_F=0.01, sequence_F_CI95=[0.001, 0.02])
        height = dict(
            base, delta_F=0.01, delta_global=0.01, sequence_F_CI95=[0.002, 0.03]
        )
        report = dict(
            different_contexts=30,
            arms=dict(v2b=base, height=height),
            height_minus=dict(local=ref, mismatch=ref, point=ref),
        )
        self.assertEqual(verdict(report), "ELIGIBLE_FOR_REPLICATION")
        height["delta_F"] = 0.004999
        self.assertEqual(verdict(report), "STOP_ACCURACY")


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
