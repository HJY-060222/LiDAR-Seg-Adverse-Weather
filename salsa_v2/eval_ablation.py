# -*- coding: utf-8 -*-
"""消融权重 val 评估：对 ablation_v2b 训练出的权重跑 dense_fog val（78 帧）。

口径与 eval_v2b.infer_lovasz 完全一致：FP32 / TF32 off / batch=1 / eval / no_grad，
用 ShapeRangeViewDataset(dense_fog, val, need_xyz=False) 固定顺序，逐帧 raw_cm[pred,true]，
有效评分清零第 0 列（mask & y>0 & y<20）。只写消融输出目录，绝不碰 test。

用法：
  python eval_ablation.py --scope present --lam 0.25 --seed 42
"""
import os
import sys
import json
import hashlib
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
NC = 20

from models.salsa_full import SalsaNextLite
from data import ShapeRangeViewDataset, collate_shape
from ablation_v2b import ABL_ROOT, safe_out_dir, variant_name, FROZEN_DIR_TOKENS


def infer_ablation(weight_path, dev):
    """与 eval_v2b.infer_lovasz 逐字一致的评估前向（仅权重路径不同）。"""
    if not os.path.isfile(weight_path):
        raise FileNotFoundError(weight_path)
    with open(weight_path, "rb") as _f:
        w_sha = hashlib.sha256(_f.read()).hexdigest()
    sd = torch.load(weight_path, map_location="cpu", weights_only=True)
    m = SalsaNextLite(); m.load_state_dict(sd, strict=True)
    m = m.eval().to(dev)
    ds = ShapeRangeViewDataset(ROOT, "dense_fog", "val", raw_root=RAW, need_xyz=False)
    assert len(ds.ids) == 78, f"expected 78 val frames, got {len(ds.ids)}"
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_shape)
    torch.backends.cudnn.benchmark = False
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    except Exception:
        pass
    cms, ids = [], []
    with torch.no_grad():
        for x, y, mk, _ in dl:
            x = x.to(dev).float(); y = y.to(dev); mk = mk.to(dev)
            lg, _ = m(x)
            pr = lg.argmax(1).cpu().numpy(); yt = y.cpu().numpy(); mv = mk.cpu().numpy()
            pv = pr.reshape(-1); tv = yt.reshape(-1); v = mv.reshape(-1) & (tv > 0) & (tv < NC)
            cms.append(np.bincount(pv[v] * NC + tv[v], minlength=NC * NC).reshape(NC, NC).astype(np.int64))
            ids.append(ds.ids[len(ids)])
    return np.stack(cms), np.asarray(ids), np.asarray([x.rsplit("_", 1)[0] for x in ids]), w_sha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scope", choices=("present", "all"), default="present")
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    variant = variant_name(a.scope, a.lam)
    out_dir = safe_out_dir(variant, a.seed)
    weight = os.path.join(out_dir, f"best_{variant}_s{a.seed}.pth")
    if not os.path.isfile(weight):
        raise FileNotFoundError(f"ablation weight missing: {weight}")
    dev = a.device if torch.cuda.is_available() else "cpu"
    cm, ids, seq, wsha = infer_ablation(weight, dev)
    outp = os.path.join(out_dir, f"val_cm_{variant}_s{a.seed}.npz")
    if os.path.isfile(outp):
        raise FileExistsError(f"[ABORT] refuse to overwrite: {outp}")
    np.savez_compressed(outp, ids=ids, seq=seq, cm=cm, weight_sha256=np.array(wsha),
                        variant=np.array(variant), seed=np.array(a.seed))
    print(json.dumps(dict(variant=variant, seed=a.seed, npz=outp, n_frames=len(ids),
                          weight_sha256=wsha), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
