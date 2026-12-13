"""Exercise the complete pilot with generated scans and fixture-only fingerprints."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import pilot
import data


class PipelineTest(unittest.TestCase):
    def test_synthetic_run_and_transfer_accounting(self):
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "01_data/SemanticSTF/dense_fog/velodyne"
            rv = root / "02_processed/rangeview/dense_fog"
            split = root / "02_processed/splits/dense_fog_split.json"
            for folder in (rv, raw, split.parent):
                folder.mkdir(parents=True)
            val = sorted(
                [
                    f"v{i % 16}_{i:03}" if i < 67 else f"c{i % 5}_{i:03}"
                    for i in range(78)
                ]
            )
            train = [f"v{i % 16}_tr{i:03}" for i in range(403)]
            split.write_text(json.dumps(dict(train=train, val=val)))
            model = pilot.SalsaNextLite().eval()
            x = torch.rand(1, 2, 8, 32)
            pts = np.zeros((256, 5), np.float32)
            pts[:, 0] = np.arange(256) % 32 + 1
            pts[:, 1] = 0.02
            pts[:, 2] = np.arange(256) // 32
            x[0, 0] = torch.from_numpy(
                np.linalg.norm(pts[:, :3], axis=1).reshape(8, 32)
            )
            with torch.no_grad():
                _, feat = model.forward_with_d1(x)
                ch = feat[0].flatten(1).std(1).argmax()
                model.head.weight.zero_()
                model.head.bias.fill_(-10)
                model.head.bias[15] = 0
                model.head.bias[16] = -feat[0, ch].mean()
                model.head.weight[16, ch] = 1
                pred = model(x)[0].argmax(1)[0].numpy()
            self.assertEqual(len(np.unique(pred)), 2)
            torch.save(model.state_dict(), root / "m.pth")
            y = np.where(np.indices((8, 32))[1] % 3 == 0, 15, 16)
            for fid in val + train:
                np.savez(
                    rv / (fid + ".npz"),
                    range=x[0, 0].numpy(),
                    intensity=x[0, 1].numpy(),
                    label=y,
                    point_idx=np.arange(256).reshape(8, 32),
                    mask=np.ones((8, 32), bool),
                )
                pts.tofile(raw / (fid + ".bin"))
            cms = np.stack([pilot.confusion(pred.ravel(), y.ravel())] * 78)
            np.savez(root / "ref.npz", ids=np.array(val), v2b=cms)
            args = SimpleNamespace(
                root=root,
                raw_root=None,
                device="cpu",
                out=root / "out",
                weights=root / "m.pth",
                reference=root / "ref.npz",
            )
            with patch.multiple(
                pilot,
                WEIGHTS=pilot.sha(args.weights),
                SPLIT=pilot.sha(split),
                REFERENCE_F=pilot.frame_miou(cms),
                REFERENCE_BLANK_FP=0,
            ):
                with patch.multiple(data, H=8, W=32):
                    result = pilot.run(args)
                    args.capacity = True
                    args.out = root / "capacity"
                    trial = pilot.run(args)
                    self.assertEqual(trial["variant"], "v6.1_capacity")
                    self.assertEqual(
                        trial["arms"]["point"]["F"], result["arms"]["point"]["F"]
                    )
                    with np.load(args.out / "frames.npz") as new:
                        for name in (
                            "rank_cap",
                            "point_cap",
                            "local_cap",
                            "shuffled_cap",
                            "rank",
                            "point",
                        ):
                            np.testing.assert_array_equal(
                                new[name].sum(1), new["v2b"].sum(1)
                            )
                            t = new["transitions_" + name]
                            np.testing.assert_array_equal(
                                new[name].sum(0) - new["v2b"].sum(0),
                                t.sum(0) - t.sum(1),
                            )
                    args.out = root / "out"
            self.assertEqual(len(result["arms"]), 6)
            with np.load(args.out / "frames.npz") as saved:
                for name in ("local", "mismatch", "point", "height", "unguarded"):
                    changes = saved["transitions_" + name]
                    np.testing.assert_array_equal(
                        saved[name].sum(0) - saved["v2b"].sum(0),
                        changes.sum(0) - changes.sum(1),
                    )
            self.assertEqual(
                json.loads((args.out / "result.json").read_text())["decision"],
                result["decision"],
            )
            self.assertTrue((args.out / "comparison.csv").is_file())
