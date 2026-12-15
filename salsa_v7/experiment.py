"""V7 on the original four SemanticSTF train/val splits. No test iterator."""

import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import relations as rel
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "salsa_v6"))
import confirm62 as old
import evidence as ev
import pilot as v

SPLIT = {
    "dense_fog": (v.SPLIT, 403, 78),
    "light_fog": (
        "e2714739956cde3c1d7df68ed64a2c62d568c3a7ad655289aa5b18350c53d4fb",
        397,
        78,
    ),
    "rain": (
        "e2879690ee2b9c6901b020c424d65c75f8d23363c524cd585cec6268486b4104",
        66,
        16,
    ),
    "snow": (
        "5d329ccaf6e04be350d6f50a643c631c75add8fbdcce1e80215ed995db5b057f",
        460,
        78,
    ),
}
SOURCE = "9f149ba58418167bcf418628c01be8c0b9dea2b63a6ea0205c98cc189bf2e0ae"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def datasets(root, raw):
    seen = set()
    output = []
    for w, name in enumerate(rel.WEATHER):
        p = root / "02_processed" / "splits" / (name + "_split.json")
        expected, ntrain, nval = SPLIT[name]
        require(v.sha(p) == expected, f"Wrong split {p}")
        split = json.loads(p.read_text(encoding="utf-8"))
        for section, n in (("train", ntrain), ("val", nval)):
            ds = v.ShapeRangeViewDataset(root, name, section, raw_root=raw)
            require(len(ds) == len(split[section]) == n, f"{name}/{section} count")
            require(
                not seen.intersection(ds.ids), "Duplicate physical scan in train/val"
            )
            seen.update(ds.ids)
            for i, fid in enumerate(ds.ids):
                require(Path(fid).name == fid and "_" in fid, "Invalid frame id")
                for path in [Path(ds.files[i]), Path(ds.raw_dir) / (fid + ".bin")]:
                    if not path.is_file():
                        raise FileNotFoundError(path)
                output.append((w, section == "train", fid, ds, i))
    return output


def inputs(item):
    w, _tr, fid, ds, i = item
    try:
        x, y, mask, meta = ds[i]
    except Exception as exc:
        raise ValueError(
            f"{rel.WEATHER[w]} {fid} requires RV with point_idx and raw Nx5"
        ) from exc
    keep = mask.numpy()
    xyz = meta["xyz"][keep]
    require(
        len(xyz)
        and np.array_equal(keep, meta["gather_ok"])
        and np.isfinite(x.numpy()).all(),
        fid + " invalid inputs",
    )
    require(
        np.allclose(
            np.linalg.norm(xyz, axis=1), x[0].numpy()[keep], atol=1e-4, rtol=1e-5
        ),
        fid + " range/xyz disagreement",
    )
    return x, y.numpy()[keep], mask, meta["xyz"]


def collect(items):
    rows = []
    for i, item in enumerate(items):
        w, tr, fid, _ds, _k = item
        if i % 50 == 0:
            print("Observe", i, "/", len(items), rel.WEATHER[w], fid, flush=True)
        x, truth, mask, dense = inputs(item)
        xyz = dense[mask.numpy()]
        signature = rel.signature(xyz, x[1].numpy()[mask.numpy()], mask.numel())
        counts, physical, anchors = rel.observe(xyz, truth)
        require(anchors.sum() > 0, "No valid labels " + fid)
        rows.append(
            (fid, fid.rsplit("_", 1)[0], w, tr, signature, counts, physical, anchors)
        )
    return {
        k: np.asarray(row)
        for k, row in zip(
            (
                "ids",
                "seq",
                "weather",
                "train",
                "signature",
                "counts",
                "physical",
                "anchors",
            ),
            zip(*rows),
        )
    }


def weight_path(folder, s):
    return folder / f"v2b_seed{s}" / f"best_full_lovasz_v2b_s{s}.pth"


def load_models(weights, original, s, device):
    checkpoint = weight_path(weights, s)
    require(v.sha(checkpoint) == old.WEIGHTS[s], "Wrong V2b checkpoint")
    require(v.sha(original) == SOURCE, "Wrong archived V6.2 ZIP")
    with ZipFile(original) as z:
        state = io.BytesIO(z.read(f"s{s}/point.pth"))
    model = v.SalsaNextLite()
    head = ev.Readout()
    for obj, path in ((model, checkpoint), (head, state)):
        obj.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True), strict=True
        )
        obj.to(device).eval().requires_grad_(False)
        require(
            all(torch.isfinite(p).all() for p in obj.parameters()), "Invalid weights"
        )
    return model, head


@torch.inference_mode()
def predict(model, head, x, mask, dense, weather, models, j, device):
    """Only model predictions, XYZ and training-derived tables enter the readout."""
    logits, d1 = model.forward_with_d1(x[None].to(device))
    z = logits[0]
    require(torch.isfinite(z).all(), "Nonfinite logits")
    fields = ev.scan_inputs(z, d1[0], dense, mask, with_control=True)
    score = head(fields["local"], fields["point"], fields["base"]).cpu().numpy()
    valid_ids = np.flatnonzero(mask.numpy().reshape(-1))
    index = fields["index"].cpu().numpy()
    active = np.searchsorted(valid_ids, index)
    np.testing.assert_array_equal(valid_ids[active], index)
    selected = z.flatten(1).T[torch.as_tensor(valid_ids, device=device)]
    base = selected.argmax(1).cpu().numpy()
    probs = selected.float().softmax(1)[:, 1:].cpu().numpy()
    fold = models["fold"][j]
    tables = tuple(models[k][fold] for k in ("shared", "marginal", "conditional"))
    scores = rel.correct(
        score,
        dense[mask.numpy()],
        probs,
        active,
        tables,
        models["anchors"][fold],
        weather,
        models["sensor_weights"][j],
    )
    allowed = fields["allowed"].cpu().numpy()
    predictions = {"v2b": base}
    margins = {}
    for name, value in scores.items():
        require(np.isfinite(value).all(), "Invalid correction")
        permitted = np.where(allowed, value, -np.inf)
        result = base.copy()
        result[active] = np.asarray(rel.TARGETS)[permitted.argmax(1)]
        predictions[name] = result
        # Only points with a finite alternative permit a trunk-bias sweep.
        if allowed[1] and allowed.sum() >= 2:
            margins[name] = permitted[:, 1] - permitted[:, [0, 2, 3]].max(1)
    ids = active if margins else active[:0]
    margin = (
        np.stack([margins[k] for k in rel.ARMS[1:]], axis=1)
        if margins
        else np.empty((0, len(rel.ARMS) - 1))
    )
    return predictions, ids, margin


def evaluate(items, models, model, head, device):
    matrices = {k: [] for k in rel.ARMS}
    margins = []
    labels = []
    trunk = []
    offsets = [0]
    for j, item in enumerate(item for item in items if not item[1]):
        w, _, fid, _ds, _i = item
        if j % 25 == 0:
            print("Validate", j, rel.WEATHER[w], fid, flush=True)
        x, truth, mask, dense = inputs(item)
        out, ids, margin = predict(model, head, x, mask, dense, w, models, j, device)
        valid = (truth > 0) & (truth < 20)
        for k, pred in out.items():
            matrices[k].append(v.confusion(pred[valid], truth[valid]))
        use = valid[ids]
        margins.append(margin[use])
        labels.append(truth[ids][use])
        trunk.append(np.stack([out[k][ids][use] == 16 for k in rel.ARMS[1:]], axis=1))
        offsets.append(offsets[-1] + int(use.sum()))
    return {
        **{k: np.stack(ls) for k, ls in matrices.items()},
        "margin": np.concatenate(margins),
        "truth": np.concatenate(labels),
        "trunk": np.concatenate(trunk),
        "offset": np.asarray(offsets),
    }


def replay(result, original, s, data):
    dense = (data["weather"] == 0) & ~data["train"]
    ids = data["ids"][dense]
    with (
        ZipFile(original) as z,
        np.load(io.BytesIO(z.read(f"s{s}/frames.npz")), allow_pickle=False) as ref,
    ):
        np.testing.assert_array_equal(ids, ref["ids"])
        for k in ("v2b", "point"):
            np.testing.assert_array_equal(
                result[k][data["weather"][~data["train"]] == 0],
                ref[k],
                err_msg=f"{s} {k} archived replay",
            )
