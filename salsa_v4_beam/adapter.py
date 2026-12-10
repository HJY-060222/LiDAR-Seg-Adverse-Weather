# -*- coding: utf-8 -*-
"""V4 薄适配层：冻结 split + 真实 frame_id 对齐 range/intensity/mask/y/ring。

复用已验证 V2b 的双线性 SalsaNextLite 与两通道读取；绝不读取 test。
ring = H-1-row 的前提由原始 npz 的投影元数据/原始帧核对（见 check_ring_contract）。
"""
import os
import sys
import json
import hashlib

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
H, W, NC = 64, 2048, 20

_SALSA2 = os.path.abspath(os.path.join(HERE, os.pardir, "salsa_v2"))
# 不在模块级污染 sys.path：salsa_v2 也有 metrics.py，会抢占本工程裸名导入。
# 只在真正需要模型类时临时加入（见 load_model）。


def exp_root(explicit=None):
    if explicit:
        return os.path.abspath(explicit)
    env = os.environ.get("EXP_ROOT")
    if env:
        return os.path.abspath(env)
    return os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_config(path=None):
    with open(path or os.path.join(HERE, "config.json"), encoding="utf-8") as f:
        return json.load(f)


def split_path(root, weather):
    return os.path.join(root, "02_processed", "splits", f"{weather}_split.json")


def frame_ids(root, weather, split, expect_sha=None):
    if split not in ("train", "val"):
        raise ValueError(f"test access forbidden; split={split!r}")
    p = split_path(root, weather)
    if expect_sha is not None:
        got = sha256(p)
        if got != expect_sha:
            raise ValueError(f"split sha mismatch: {got} != {expect_sha}")
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    return sorted(set(d[split]))


def seq_of(frame_id):
    return str(frame_id).rsplit("_", 1)[0]


def read_frame(root, weather, frame_id):
    """返回 (x[2,64,2048] float32, y[64,2048] int64, mask[64,2048] bool, ring[64,2048] int64)。

    y: label==20 -> 0(ignore); ring = H-1-row（待 check_ring_contract 核对）。
    """
    p = os.path.join(root, "02_processed", "rangeview", weather, frame_id + ".npz")
    with np.load(p) as z:
        r = np.asarray(z["range"], dtype=np.float32)
        it = np.asarray(z["intensity"], dtype=np.float32)
        y = np.asarray(z["label"], dtype=np.int64).copy()
        m = np.asarray(z["mask"], dtype=bool)
        has_ring = "ring" in z.files
        ring_stored = np.asarray(z["ring"], dtype=np.int64).copy() if has_ring else None
    if r.shape != (H, W) or it.shape != (H, W):
        raise ValueError(f"bad frame shape {frame_id}: {r.shape}")
    y[y == 20] = 0
    y = np.clip(y, 0, NC - 1)
    x = np.stack([r, it]).astype(np.float32)
    rows = np.arange(H, dtype=np.int64)[:, None]
    ring = H - 1 - rows
    ring = np.broadcast_to(ring, (H, W)).copy()
    if has_ring:
        ok = (ring_stored >= 0) & (ring_stored < H)
        if ok.any() and not np.array_equal(ring[ok], ring_stored[ok]):
            raise ValueError(f"ring contract violated in {frame_id}")
    return x, y, m, ring


def check_ring_contract(root, weather, frame_id):
    """Verify the winner-point indices against the original sensor ring values."""
    cache = os.path.join(root,"02_processed","rangeview",weather,frame_id+".npz")
    raw_root = os.environ.get("STF_RAW_ROOT", os.path.join(root,"01_data","SemanticSTF"))
    raw = os.path.join(raw_root,weather,"velodyne",frame_id+".bin")
    with np.load(cache,allow_pickle=False) as z:
        mask=np.asarray(z["mask"],dtype=bool)
        ix=np.asarray(z["point_idx"],dtype=np.int64)[mask]
    points=np.fromfile(raw,dtype=np.float32).reshape(-1,5)
    if np.any(ix<0) or np.any(ix>=len(points)):
        raise ValueError("Winner index outside raw frame")
    rr=np.nonzero(mask)[0]
    if not np.array_equal(points[ix,4],H-1-rr):
        raise ValueError(f"Raw ring disagrees with projected row: {frame_id}")
    return dict(frame_id=frame_id,checked_points=len(ix),passed=True)


def load_model(root, cfg, device):
    """严格加载冻结 V2b seed42 权重；返回 eval 模型与实测 SHA。"""
    added = _SALSA2 not in sys.path
    if added:
        sys.path.insert(0, _SALSA2)
    try:
        from models.salsa_full import SalsaNextLite
    finally:
        if added:
            try:
                sys.path.remove(_SALSA2)
            except ValueError:
                pass
    mc = cfg["model"]
    p = os.path.join(_SALSA2, mc["relative_path"])
    got = sha256(p)
    if got != mc["sha256"]:
        raise ValueError(f"weight sha mismatch: {got} != {mc['sha256']}")
    sd = torch.load(p, map_location="cpu", weights_only=True)
    if isinstance(sd, dict):
        for k in ("model", "state_dict", "model_state_dict"):
            if k in sd and isinstance(sd[k], dict):
                sd = sd[k]
                break
    if any(k.startswith("shape_head") for k in sd):
        raise ValueError("unexpected shape_head in frozen weight")
    if len(sd) != int(mc["state_dict_keys"]):
        raise ValueError(f"unexpected key count {len(sd)}")
    model = SalsaNextLite()
    model.load_state_dict(sd, strict=True)
    n = sum(int(x.numel()) for x in model.parameters())
    if n != int(mc["param_count"]):
        raise ValueError(f"unexpected params {n}")
    torch.backends.cudnn.benchmark = False
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    except Exception:
        pass
    return model.eval().to(device), got


def forward_logits(model, x, device):
    """FP32 / batch1 / no-grad 前向；返回 (20,H,W) logits。"""
    t = torch.as_tensor(x, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        logits, _ = model(t)
    return logits.detach().float().cpu().numpy()[0]


def raw_cm(pred, y, mask):
    """raw_cm[pred,true] 在 raw_mask 上（y==0 保留第0列）。"""
    p = np.asarray(pred).reshape(-1).astype(np.int64)
    t = np.asarray(y).reshape(-1).astype(np.int64)
    m = np.asarray(mask).reshape(-1).astype(bool)
    return np.bincount(p[m] * NC + t[m], minlength=NC * NC).reshape(NC, NC).astype(np.int64)


def valid_cm(raw):
    v = np.asarray(raw, dtype=np.float64).copy()
    v[..., 0] = 0.0
    return v
