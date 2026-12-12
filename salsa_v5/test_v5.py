"""Regression tests, including synthetic scans through the actual SalsaNextLite."""

import unittest
import numpy as np
import torch

from height import (
    VEG,
    TRUNK,
    ResidualHead,
    adjust_pair,
    height_evidence,
    mismatch,
    apply_readout,
)
from pilot import (
    SalsaNextLite,
    extract_one,
    evaluate,
    at_cost,
    train_head,
    paired_delta,
)


class HeightTests(unittest.TestCase):
    def test_excludes_entire_height_layer_and_neighbors_in_other_columns(self):
        xyz = np.array(
            [[1.1, 0, 0], [1.15, 0, 0.2], [1.1, 0, 0.45], [1.12, 0, -0.5], [2, 0, 1.0]]
        )
        m = np.array([50, 40, 3, -2, 90], dtype=float)
        f, ok = height_evidence(xyz, m)
        np.testing.assert_array_equal(ok, [True, True, True, True, False])
        self.assertEqual(f[0, 2], -2)
        self.assertEqual(f[0, 8], 3)
        m[[0, 1, 4]] = -200.0
        new, _ = height_evidence(xyz, m)
        np.testing.assert_allclose(new[:2], f[:2])
        self.assertFalse(f[4].any())

    def test_exact_reference_by_brute_force(self):
        rng = np.random.default_rng(10)
        xyz = rng.uniform(-1, 1, (400, 3))
        margin = rng.normal(size=400)
        f, _ = height_evidence(xyz, margin)
        buckets = np.floor(xyz / [0.35, 0.35, 0.4])
        for i, b in enumerate(buckets):
            same = np.all(buckets[:, :2] == b[:2], axis=1)
            for offset, direction in ((0, -1), (6, 1)):
                other = same & ((buckets[:, 2] - b[2]) * direction > 0)
                if other.any():
                    self.assertAlmostEqual(
                        f[i, offset + 2], margin[other].mean(), places=5
                    )
                    self.assertAlmostEqual(
                        f[i, offset + 3], margin[other].std(), places=5
                    )
                else:
                    self.assertFalse(f[i, offset : offset + 6].any())

    def test_geometry_control(self):
        f = np.zeros((8, 12), dtype=np.float32)
        f[:, 0] = 1
        f[:, 2] = np.arange(8)
        distance = np.array([1, 2, 3, 19, 20, 21, 40, 41])
        mixed, changed = mismatch(f, distance, "scan")
        self.assertTrue(changed.all())
        for i, j in enumerate(mixed[:, 2].astype(int)):
            self.assertNotEqual(i, j)
            self.assertEqual(
                np.digitize(distance[i], [15, 35]), np.digitize(distance[j], [15, 35])
            )

    def test_mass_and_gradients(self):
        z = torch.randn(50, 20)
        d = torch.linspace(-50, 50, 50, requires_grad=True)
        adjusted = adjust_pair(z, d)
        before, after = z.softmax(1), adjusted.softmax(1)
        torch.testing.assert_close(
            before[:, VEG : TRUNK + 1].sum(1), after[:, VEG : TRUNK + 1].sum(1)
        )
        outside = [k for k in range(20) if k not in (VEG, TRUNK)]
        torch.testing.assert_close(z[:, outside], adjusted[:, outside])
        torch.testing.assert_close(adjust_pair(z, torch.zeros(50)), z)
        adjusted[:, TRUNK].sum().backward()
        self.assertTrue(torch.isfinite(d.grad).all())

    def test_unsupported_pixels_exact_fallback(self):
        logits = torch.zeros(20, 2, 3)
        logits[VEG] = 1
        d1 = torch.zeros_like(logits)
        head = ResidualHead()
        with torch.no_grad():
            head.net[-1].bias.fill_(3)
        for has_echo in (True, False):
            mask = torch.full((2, 3), has_echo)
            result = apply_readout(logits, d1, torch.zeros(2, 3, 3), mask, head)
            self.assertTrue(torch.equal(result, logits))

    def test_curve_preserves_ties(self):
        s = np.array([0.8, 0.7, 0.7, 0.5])
        y = np.array([TRUNK, VEG, TRUNK, VEG])
        self.assertEqual(at_cost(s, y, 0)["recovered"], 1)
        self.assertEqual(at_cost(s, y, 1), dict(recovered=2, false_vegetation=1))

    def test_online_and_cached_match(self):
        model = SalsaNextLite().eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 475060)
        with torch.no_grad():
            model.head.weight.zero_()
            model.head.bias.zero_()
            model.head.bias[VEG] = 1.0
        # Columns share x/y, rows occupy distinct height buckets.
        mask = torch.ones(8, 32, dtype=torch.bool)
        xyz = torch.zeros(8, 32, 3)
        xyz[:, :, 0] = torch.arange(32) + 1
        xyz[:, :, 2] = torch.arange(8)[:, None]
        x = torch.stack([xyz.norm(dim=2), torch.zeros_like(mask, dtype=torch.float32)])
        y = torch.full_like(mask, VEG, dtype=torch.long)
        y[2:, :] = TRUNK
        y[0, 0] = 0
        sample = x, y, mask, dict(xyz=xyz, gather_ok=mask)
        row = extract_one(model, sample, "abc", "cpu")
        for arm in ("height", "mismatch", "d1"):
            head, losses = train_head([row], arm, "cpu")
            self.assertEqual(len(losses), 12)
            self.assertTrue(np.isfinite(losses).all())
        with torch.no_grad():
            head.net[-1].bias.fill_(3.0)
        result = extract_one(model, sample, "abc", "cpu", head)
        cms, _, _, changes = evaluate([result], "height", head, "cpu")
        np.testing.assert_array_equal(cms[0], result["direct"])
        self.assertEqual(cms.sum(), 255)
        self.assertGreater(changes[VEG, TRUNK, TRUNK], 0)
        delta = paired_delta(cms, np.stack([row["base"]]), ["seq"])
        self.assertGreater(delta["delta_F"], 0)


if __name__ == "__main__":
    unittest.main()
