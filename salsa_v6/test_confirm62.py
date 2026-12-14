"""Small deterministic V6.2 contract tests, plus a synthetic 3-seed end-to-end replay."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np
import torch
import confirm62 as run62
from point62 import decisions
from pilot import confusion, frame_miou, global_miou


class ConfirmationTests(unittest.TestCase):
    def test_only_confirmed_excess_released(self):
        base = torch.eye(4)[[0, 0, 1, 0, 0]]
        scores = torch.tensor(
            [
                [0.0, 5.0, 0.0, 0.0],
                [0.0, 3.0, 0.0, 0.0],
                [0.0, 2.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [5.0, 0.0, 0.0, 0.0],
            ]
        )
        context = torch.zeros(5, 16)
        context[3, 9] = 0.8
        context[3, 12] = 1
        context[2, 0:2] = 0.5
        context[2, 4] = 1
        out = decisions(scores, base, base.bool().any(0), context)
        self.assertEqual(out["point_cap"].tolist(), [16, 15, 15, 15, 15])
        self.assertEqual(out["supported"].tolist(), [16, 15, 15, 16, 15])
        self.assertEqual(out["matched"].tolist(), [16, 16, 15, 15, 15])
        self.assertEqual(out["point"].tolist(), [16, 16, 16, 16, 15])

    def test_counts_match_and_empty_fallback(self):
        gen = torch.Generator().manual_seed(1)
        for n in (0, 3, 135):
            scores = torch.randn(n, 4, generator=gen)
            base = torch.randn(n, 4, generator=gen)
            votes = torch.rand(n, 16, generator=gen)
            allowed = (base.argmax(1)[:, None] == torch.arange(4)).any(0)
            output = decisions(scores, base, allowed, votes)
            self.assertTrue(
                torch.equal(
                    output["matched"].sort().values, output["supported"].sort().values
                )
            )
            for c in (16, 18, 19):
                self.assertLessEqual(
                    int((output["point_cap"] == c).sum()),
                    int((output["supported"] == c).sum()),
                )
        no_veg = torch.eye(4)[[1, 2, 3]]
        outputs = decisions(
            torch.flip(no_veg, [1]), no_veg, no_veg.bool().any(0), torch.ones(3, 16)
        )
        self.assertEqual(outputs["supported"].tolist(), [16, 18, 19])

    def test_paired_bootstrap_matches_direct_and_no_seed42_free_pass(self):
        rng = np.random.default_rng(4)
        a = np.zeros((3, 6, 20, 20), int)
        b = np.zeros_like(a)
        for seed in range(3):
            for frame in range(6):
                y = rng.integers(1, 20, size=5 + frame * 10)
                a[seed, frame] = confusion(rng.integers(0, 20, len(y)), y)
                b[seed, frame] = confusion(rng.integers(0, 20, len(y)), y)
        r = run62.paired(
            a, b, np.array([0, 0, 1, 1, 1, 2]), np.array([True] * 6), repeats=100
        )
        expected = [
            global_miou(x.sum(0))[0] - global_miou(y.sum(0))[0] for x, y in zip(a, b)
        ]
        np.testing.assert_allclose(r["by_seed_global"], expected)
        self.assertAlmostEqual(
            r["delta_F"], np.mean([frame_miou(x) - frame_miou(y) for x, y in zip(a, b)])
        )
        np.testing.assert_array_equal(
            run62.paired(a, a, np.arange(6), np.ones(6, bool), repeats=100)[
                "frame_F_CI95"
            ],
            [0, 0],
        )
        with self.assertRaisesRegex(ValueError, "Truth changed"):
            run62.paired(a, b + 1, np.arange(6), np.ones(6, bool))
        self.assertEqual(
            run62.conclusion(
                dict(delta_F=0.01, delta_global=0.02),
                dict(delta_F=-0.001, delta_global=0.02),
            ),
            "NOT_REPLICATED_ON_NEW_SEEDS",
        )

    def test_archive_and_resume(self):
        # The on-disk 403/78 frame loader and base head are tested in test_pipeline.
        # Exercise the production checkpoint, comparison, and summary paths here.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ids = sorted(
                [
                    f"s{i % 16}_{i:03d}" if i < 67 else f"c{i % 5}_{i:03d}"
                    for i in range(78)
                ]
            )
            train_ids = [f"s{i % 16}_train{i}" for i in range(403)]
            split = root / "02_processed/splits/dense_fog_split.json"
            split.parent.mkdir(parents=True)
            split.write_text(json.dumps(dict(train=train_ids, val=ids)))
            args = SimpleNamespace(
                root=root,
                out=root / "results",
                weights_root=root,
                reference_dir=root,
                device="cpu",
                raw_root=None,
                point42=root / "point.pth",
            )
            torch.save(run62.Readout().state_dict(), args.point42)
            torch.manual_seed(42)
            model = run62.v6.SalsaNextLite().eval()
            with torch.no_grad():
                model.head.weight.zero_()
                model.head.bias.zero_()
                model.head.bias[15] = 1
            weights = {}
            data = torch.zeros(2, 8, 16)
            xyz = torch.zeros(8, 16, 3)
            xyz[:, :, 0] = torch.arange(16) + 1
            xyz[:, :, 2] = torch.arange(8)[:, None]
            data[0] = xyz.norm(dim=2)
            target = torch.tensor([15, 16, 18, 19] * 32).view(8, 16)
            mask = torch.ones_like(target, dtype=torch.bool)

            class Dataset:
                def __init__(self, root, weather, split, raw_root):
                    self.ids = {"train": train_ids, "val": ids}[split]

                def __len__(self):
                    return len(self.ids)

                def __getitem__(self, i):
                    return (
                        data,
                        target,
                        mask,
                        dict(xyz=xyz.numpy(), gather_ok=mask.numpy()),
                    )

            cm = confusion(np.full(128, 15), target.flatten().numpy())
            for s in run62.SEEDS:
                folder = root / f"v2b_seed{s}"
                folder.mkdir()
                f = folder / f"best_full_lovasz_v2b_s{s}.pth"
                torch.save(model.state_dict(), f)
                weights[s] = run62.v6.sha(f)
                np.savez(
                    root / f"val_cm_full_lovasz_v2b_s{s}.npz",
                    ids=ids[::-1],
                    cm=np.stack([cm] * 78),
                    weight_sha256=weights[s],
                )
            baseline = global_miou(cm)[0]
            # Patch only synthetic input fingerprints, scale and old 42 replay targets.
            with (
                patch.multiple(
                    run62,
                    WEIGHTS=weights,
                    REFERENCE_F={s: baseline for s in weights},
                    REPLAY_42={"point": baseline, "point_cap": baseline},
                ),
                patch.multiple(
                    run62.v6,
                    SPLIT=run62.v6.sha(split),
                    ShapeRangeViewDataset=Dataset,
                    EPOCHS=1,
                ),
            ):
                run62.run(args)
                report = json.loads((args.out / "three_seed_val_v62.json").read_text())
                self.assertEqual(
                    report["comparisons"]["point_vs_v2b"]["evidence"], "NO_JOINT_GAIN"
                )
                with patch.object(
                    run62, "one_seed", side_effect=AssertionError("duplicate run")
                ):
                    run62.run(args)
                (args.out / "s123" / "comparison.csv").write_text("changed")
                with self.assertRaisesRegex(ValueError, "Changed seed"):
                    run62.run(args)
