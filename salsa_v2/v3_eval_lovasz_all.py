# -*- coding: utf-8 -*-
"""V3 任务3：Lovász-all s42 权重 val 评估（FP32/batch1，与 eval_v2b 同口径）。

输出 v3_pilot_s42/val_cm_full_lovasz_all_s42.npz（ids/seq/cm/weight_sha256）。只读 val。
"""
import os
import sys
import json
import hashlib

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
RAW = os.environ.get("STF_RAW_ROOT", os.path.join(ROOT, "01_data", "SemanticSTF"))
V3 = os.path.join(OUT, "v3_pilot_s42")
NC = 20
from models.salsa_full import SalsaNextLite
from data import ShapeRangeViewDataset, collate_shape


def main():
    weight = os.path.join(V3, "lovasz_all", "best_full_lovasz_all_s42.pth")
    if not os.path.isfile(weight):
        raise FileNotFoundError(weight)
    with open(weight, "rb") as _f:
        wsha = hashlib.sha256(_f.read()).hexdigest()
    sd = torch.load(weight, map_location="cpu", weights_only=True)
    m = SalsaNextLite(); m.load_state_dict(sd, strict=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = m.eval().to(dev)
    ds = ShapeRangeViewDataset(ROOT, "dense_fog", "val", raw_root=RAW, need_xyz=False)
    assert len(ds.ids) == 78
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_shape)
    torch.backends.cudnn.benchmark = False
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    except Exception:
        pass
    cms, ids = [], []
    pred0_valid = 0     # 有效监督点中被预测为类0 的像素数
    valid_total = 0
    with torch.no_grad():
        for x, y, mk, _ in dl:
            x = x.to(dev).float(); y = y.to(dev); mk = mk.to(dev)
            lg, _ = m(x)
            pr = lg.argmax(1).cpu().numpy(); yt = y.cpu().numpy(); mv = mk.cpu().numpy()
            pv = pr.reshape(-1); tv = yt.reshape(-1); v = mv.reshape(-1) & (tv > 0) & (tv < NC)
            cms.append(np.bincount(pv[v] * NC + tv[v], minlength=NC * NC).reshape(NC, NC).astype(np.int64))
            pred0_valid += int((pv[v] == 0).sum())
            valid_total += int(v.sum())
            ids.append(ds.ids[len(ids)])
    outp = os.path.join(V3, "val_cm_full_lovasz_all_s42.npz")
    if os.path.isfile(outp):
        raise FileExistsError(f"[ABORT] refuse overwrite: {outp}")
    np.savez_compressed(outp, ids=np.asarray(ids), seq=np.asarray([x.rsplit("_", 1)[0] for x in ids]),
                        cm=np.stack(cms), weight_sha256=np.array(wsha), variant=np.array("full_lovasz_all_s42"),
                        pred0_valid=np.array(pred0_valid), valid_total=np.array(valid_total))
    print(json.dumps(dict(npz=outp, n_frames=len(ids), weight_sha256=wsha), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
