"""V7.1 numerical and null-hypothesis regression tests."""

import unittest

import association as joint
import numpy as np
import relations as rel


class AssociationTests(unittest.TestCase):
    def test_three_margins_and_shared_log_odds(self):
        rng = np.random.default_rng(272)
        y = rng.exponential(100, (4, 19, 19)) + 0.125
        fitted = joint.joint_mean(y)
        for axis in range(3):
            np.testing.assert_allclose(fitted.sum(axis), y.sum(axis), rtol=3e-9)
        odds = np.log(fitted / fitted[:1])
        mixed = odds - odds[:, :, :1] - odds[:, :1, :] + odds[:, :1, :1]
        np.testing.assert_allclose(mixed, 0, atol=1e-12)
        # Independent iterative proportional fit on a well-conditioned table.
        reference = np.ones_like(y)
        for _ in range(200):
            for axis in range(3):
                reference *= y.sum(axis, keepdims=True) / reference.sum(
                    axis, keepdims=True
                )
        np.testing.assert_allclose(fitted, reference, rtol=1e-8)

    def test_population_counterexample(self):
        table = joint.synthetic(False)[:, 0, 0]
        np.testing.assert_allclose(joint.joint_mean(table), table, rtol=1e-8)
        result = joint.population_check()
        self.assertGreater(result["fixed_odds"]["V7.0"]["excess_nat"], 0.01)
        self.assertLess(abs(result["fixed_odds"]["V7.1"]["excess_nat"]), 1e-6)
        self.assertGreater(result["changed_odds"]["V7.1"]["excess_nat"], 0.001)

    def test_sparse_imbalance_and_reordering(self):
        counts = np.zeros((4, 3, 3, 19, 19))
        counts[..., 0, 0] = 1e6
        counts[0, 1, 1, 1, 0] = 500
        counts[1, 1, 1, 0, 1] = 10000
        counts[2, 2, 1] = 0
        perm = [2, 0, 3, 1]
        reference = joint.fit(counts)
        reordered = joint.fit(counts[perm])
        for a, b in zip(reference, reordered):
            self.assertGreater(a.min(), 0)
            np.testing.assert_allclose(a.sum(-1), 1)
            np.testing.assert_allclose(a[perm], b, rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(reference[1][2, 2, 1], reference[2][2, 2, 1])
        with self.assertRaises(ValueError):
            joint.fit(-counts)

    def test_crossfit_guard_on_new_estimator(self):
        import study

        rng = np.random.default_rng(897)
        d = {
            "train": np.array([True] * 8 + [False] * 4),
            "weather": np.tile(np.arange(4), 3),
            "seq": np.array(["same"] * 4 + ["other"] * 4 + ["same"] * 4),
            "counts": rng.random((12, 3, 3, 19, 19)),
            "anchors": rng.random((12, 3, 19)),
            "signature": rng.random((12, 8)),
        }
        a = study.folds(d, joint.fit)
        d["counts"][d["seq"] == "same"] *= 1234
        b = study.folds(d, joint.fit)
        for k in ("marginal", "conditional", "shared", "sensor_weights"):
            np.testing.assert_array_equal(a[k], b[k])
        self.assertFalse(np.array_equal(a["observed"], b["observed"]))
        self.assertEqual(
            set(rel.ARMS),
            {
                "point",
                "v2b",
                "marginal",
                "weather",
                "blind",
                "wrong",
                "prior",
                "blind_raw",
                "blind_prior",
                "blind_marginal",
                "same_only",
                "cross_only",
                "uniform",
            },
        )
