# -*- coding: utf-8 -*-
"""V3-B1 新增臂 val 推理与逐帧 CM 落盘（FP32/batch1/AMP off/TF32 off，绝不碰 test）。

输出 outputs/v3_b1_s42/val_cm_<arm>_s42.npz。已有文件直接拒绝覆盖。
"""
import os
import sys
import json
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
RAW = os.environ.get("STF_RAW_ROOT", os.path.join(ROOT, "01_data", "SemanticSTF"))
B1ROOT = os.path.join(OUT, "v3_b1_s42")
NC = 20

from models.salsa_full import SalsaNextLite
from data import ShapeRangeViewDataset, collate_shape
from final_test_v2b import rig_precision, sha256, WEIGHTS
from v3_b1_loss import jdump

ARMS = ("undiluted_maxp", "denom_only", "volume_only", "B1_full")


def arm_paths(arm, seed=42):
    d = os.path.join(B1ROOT, f"{arm}_s{seed}")
    tag = os.path.basename(d)
    w = os.path.join(d, f"best_{tag}_s{seed}.npz")
    f = os.path.join(d, f"fit_{tag}_s{seed}.json")
    n = os.path.join(B1ROOT, f"val_cm_{arm}_s{seed}.npz")
    return d, w, f, n


def load_state_npz(path):
    """新臂权重 npz → state_dict；不依赖 torch.load 的 ASCII 路径限制。"""
    with np.load(path, allow_pickle=False) as z:
        return {k: torch.from_numpy(z[k].copy()) for k in z.files}


def load_best(arm, seed, dev):
    d, w, f, n = arm_paths(arm, seed)
    if not os.path.isfile(w) or not os.path.isfile(f):
        raise FileNotFoundError(f"missing training outputs for {arm}: {w} / {f}")
    with open(f, encoding="utf-8") as fh:
        meta = json.load(fh)
    got = sha256(w)
    if got != meta["weight_sha256"]:
        raise RuntimeError(f"[ABORT] weight sha mismatch for {arm}: {got} != {meta['weight_sha256']}")
    sd = load_state_npz(w)
    if any(k.startswith("shape_head") for k in sd):
        raise RuntimeError(f"[ABORT] unexpected shape_head in {arm}")
    if len(sd) != 140:
        raise RuntimeError(f"[ABORT] unexpected state_dict size {len(sd)} in {arm}")
    m = SalsaNextLite()
    m.load_state_dict(sd, strict=True)
    return m.eval().to(dev), got


def infer_arm(arm, seed, dev, weather="dense_fog"):
    d, w, f, npz_path = arm_paths(arm, seed)
    if os.path.isfile(npz_path):
        raise FileExistsError(f"[ABORT] refuse overwrite CM: {npz_path}")
    model, wsha = load_best(arm, seed, dev)
    rig_precision()
    ds = ShapeRangeViewDataset(ROOT, weather, "val", raw_root=RAW, need_xyz=False)
    if len(ds.ids) != 78:
        raise RuntimeError(f"[ABORT] val frame count {len(ds.ids)} != 78")
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_shape)
    cms, ids, pred0_valid, valid_total, tie_pixels = [], [], 0, 0, 0
    with torch.no_grad():
        for x, y, mk, _ in dl:
            x = x.to(dev).float(); y = y.to(dev); mk = mk.to(dev)
            with torch.autocast(device_type="cuda", enabled=False):
                lg, _ = model(x)
            lgf = lg.float()
            pr = lgf.argmax(1).cpu().numpy()
            yt = y.cpu().numpy(); mv0 = mk.cpu().numpy()
            pv = pr.reshape(-1); tv = yt.reshape(-1); mv = mv0.reshape(-1) & (tv > 0) & (tv < NC)
            cms.append(np.bincount(pv[mv] * NC + tv[mv], minlength=NC * NC)
                       .reshape(NC, NC).astype(np.int64))
            pred0_valid += int((pv[mv] == 0).sum())
            valid_total += int(mv.sum())
            z_valid = lgf.reshape(NC, -1)[:, mv0.reshape(-1)]
            top2 = torch.topk(z_valid, 2, dim=0)
            tie_pixels += int((top2[0][0] == top2[0][1]).sum().item())
            ids.append(ds.ids[len(ids)])
    np.savez_compressed(
        npz_path, ids=np.asarray(ids), seq=np.asarray([x.rsplit("_", 1)[0] for x in ids]),
        cm=np.stack(cms), weight_sha256=np.array(wsha), variant=np.array(arm),
        pred0_valid=np.array(pred0_valid), valid_total=np.array(valid_total),
        tie_pixels=np.array(tie_pixels))
    rec = dict(arm=arm, seed=seed, n_frames=len(ids), weight_sha256=wsha,
               npz=os.path.relpath(npz_path, HERE), pred0_valid=pred0_valid,
               valid_total=valid_total, pred0_frac=(pred0_valid / valid_total if valid_total else None),
               tie_pixels=tie_pixels, tie_rate=(tie_pixels / valid_total if valid_total else None))
    jp = os.path.join(B1ROOT, f"eval_{arm}_s{seed}.json")
    if os.path.isfile(jp):
        raise FileExistsError(f"[ABORT] refuse overwrite eval json: {jp}")
    jdump(jp, rec)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="undiluted_maxp,B1_full")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    bad = [x for x in arms if x not in ARMS]
    if bad:
        raise SystemExit(f"[ABORT] unknown arms: {bad}")
    dev = a.device if torch.cuda.is_available() else "cpu"
    out = []
    for arm in arms:
        out.append(infer_arm(arm, a.seed, dev))
        print(json.dumps(out[-1], ensure_ascii=False), flush=True)
    print(json.dumps(dict(n=len(out), arms=arms), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
