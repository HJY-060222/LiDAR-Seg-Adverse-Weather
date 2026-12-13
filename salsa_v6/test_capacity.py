"""Deployment, negative controls and loss contracts for V6.1."""

import unittest

import torch

from evidence import CLASSES, bounded_winners
from pilot import allocation_loss, capacity_verdict


class AllocationTests(unittest.TestCase):
    def test_budget_and_order(self):
        base = torch.eye(4)[[0, 1, 2, 0, 0]]
        # One trunk slot. The lowest absolute trunk score has the largest
        # advantage over vegetation. An absent sign is never introduced.
        scores = torch.tensor(
            [[9, 10, 0, 0], [5, 7, 0, 0], [0, 0, 8, 0], [0, 4, 0, 0], [0, 0, 0, 100]],
            dtype=torch.float32,
        )
        out = bounded_winners(scores, base, base.bool().any(0))
        self.assertEqual(out.tolist(), [15, 15, 18, 16, 15])

    def test_guard_even_with_no_vegetation_or_no_points(self):
        for labels in ([], [2, 2, 1, 3], [0, 0, 0], [0, 0, 1, 3, 2]):
            base = torch.eye(4)[labels]
            allowed = base.bool().any(0)
            pred = bounded_winners(torch.flip(base, [1]), base, allowed)
            if not allowed[0]:
                self.assertEqual(pred.tolist(), [CLASSES[i] for i in labels])
            for c in range(1, 4):
                self.assertLessEqual(int((pred == CLASSES[c]).sum()), labels.count(c))

    def test_rank_gradient_and_no_budget(self):
        z = torch.tensor(
            [[0.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0]], requires_grad=True
        )
        truth = torch.tensor([16, 15])
        loss = allocation_loss(z, truth, z.detach())
        self.assertAlmostEqual(loss.item(), 3.5)
        loss.backward()
        self.assertLess(z.grad[0, 1], 0)
        self.assertGreater(z.grad[1, 1], 0)
        self.assertEqual(allocation_loss(z, truth, torch.zeros_like(z)).item(), 0)

    def test_no_leakage_from_void_labels(self):
        # A target with no annotation may still consume a slot. The allocation
        # must be identical before applying either scoring mask.
        base = torch.eye(4)[[0, 1, 0]]
        scores = base.clone()
        scores[0, 1] = 4
        out = bounded_winners(scores, base, base.bool().any(0))
        self.assertEqual(out.tolist(), [16, 15, 15])
        self.assertEqual(out[torch.tensor([False, True, True])].tolist(), [15, 15])

    def test_fixed_decision(self):
        ref = dict(delta_F=0.002, sequence_F_CI95=[0.0001, 0.0039])
        blank = {c: dict(fp_pixels=8) for c in (16, 19)}
        cand = dict(
            delta_F=0.006,
            delta_global=0.001,
            sequence_F_CI95=[0.001, 0.011],
            blank={k: v.copy() for k, v in blank.items()},
        )
        report = dict(
            arms=dict(rank_cap=cand, v2b=dict(blank=blank)),
            different_contexts=100,
            rank_cap_minus={
                k: ref.copy()
                for k in ("local_cap", "shuffled_cap", "point_cap", "point")
            },
        )
        self.assertEqual(capacity_verdict(report), "ELIGIBLE_FOR_REPLICATION")
        cand["blank"][19]["fp_pixels"] += 1
        self.assertEqual(capacity_verdict(report), "HOLD_BLANK_FP")
        cand["blank"][19]["fp_pixels"] -= 1
        report["rank_cap_minus"]["point_cap"]["delta_F"] = 0
        self.assertEqual(capacity_verdict(report), "STOP_NO_INCREMENT")
