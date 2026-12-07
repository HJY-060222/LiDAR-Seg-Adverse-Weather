# -*- coding: utf-8 -*-
"""数据契约：按冻结 split JSON 读取 dense_fog train/val。

- full 臂只读 npz 的 range/intensity 两通道。
- shape 臂另按 point_idx 从原始 .bin gather xyz；投影规则锁定 s02_project_lidar.py：
  row = H-1-ring, yaw = -atan2(y,x), px = floor((yaw+pi)/(2pi)*W) % W。
- label==20(invalid) 重映射为 0(ignore)；有效监督 valid = raw_mask & (y>0) & (y<20)。
- 绝不读取 test：本模块只允许 split in {"train","val"}，否则抛错。
"""
import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset

H, W = 64, 2048
NUM_CLASSES = 20
# 类别 ID 硬锁定（禁止使用历史 perclass_summary.csv 的错位映射）
CLASS_NAMES = {15: "vegetation", 16: "trunk", 18: "pole", 19: "traffic-sign"}
TARGET_IDS = tuple(sorted(CLASS_NAMES))  # (15,16,18,19)


def project_stf_points(xyz, ring):
    """按 s02_project_lidar.py 规则把原始点投影到 (row, col)；返回 (row, col, keep)。

    xyz: (N,3) 米；ring: (N,) int；采用水平环绕、行越界剔除。
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    ring = np.asarray(ring, dtype=np.int64)
    row = H - 1 - ring
    keep = (row >= 0) & (row < H)
    col = np.zeros(len(row), dtype=np.int64)
    yaw = -np.arctan2(xyz[:, 1], xyz[:, 0])
    col[keep] = np.floor((yaw[keep] + np.pi) / (2.0 * np.pi) * W).astype(np.int64) % W
    return row, col, keep


class ShapeRangeViewDataset(Dataset):
    """返回 (x, y, meta)；shape 分支所需 xyz 通过 point_idx 预 gathered 到稠密张量。"""

    def __init__(self, exp_root, weather, split, raw_root=None, need_xyz=True):
        if split not in ("train", "val"):
            raise ValueError(f"test access is forbidden; got split={split!r}")
        self.exp_root = exp_root
        self.weather = weather
        self.split = split
        self.need_xyz = need_xyz
        self.raw_root = raw_root
        rv = os.path.join(exp_root, "02_processed", "rangeview", weather)
        with open(os.path.join(exp_root, "02_processed", "splits", f"{weather}_split.json"),
                  encoding="utf-8") as f:
            names = sorted(set(json.load(f)[split]))
        self.files = [os.path.join(rv, n + ".npz") for n in names]
        self.ids = names
        if need_xyz:
            stf = os.path.join(exp_root, "01_data", "SemanticSTF", weather, "velodyne") \
                if raw_root is None else os.path.join(raw_root, weather, "velodyne")
            self.raw_dir = stf
        else:
            self.raw_dir = None

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        z = np.load(self.files[i])
        r = np.asarray(z["range"], dtype=np.float32)
        it = np.asarray(z["intensity"], dtype=np.float32)
        x = np.stack([r, it]).astype(np.float32)
        y = np.asarray(z["label"], dtype=np.int64).copy()
        y[y == 20] = 0
        y = np.clip(y, 0, NUM_CLASSES - 1)
        mask = np.asarray(z["mask"], dtype=bool)
        out_meta = {}

        if self.need_xyz:
            pid = os.path.join(self.raw_dir, self.ids[i] + ".bin")
            if not os.path.isfile(pid):
                raise FileNotFoundError(f"missing raw bin: {pid}")
            pts = np.fromfile(pid, dtype=np.float32).reshape(-1, 5)
            idx = np.asarray(z["point_idx"], dtype=np.int64)
            # 防负索引读到末尾：mask & idx>=0 才 gather
            gather_ok = mask & (idx >= 0) & (idx < len(pts))
            xyz_dense = np.zeros((H, W, 3), dtype=np.float32)
            valid_lin = np.flatnonzero(gather_ok.ravel())
            sel = idx.ravel()[valid_lin]
            xyz_dense.reshape(-1, 3)[valid_lin] = pts[sel, :3]
            # 原始 intensity 与 range 仅在审计时对比，不作为输入通道
            out_meta["xyz"] = xyz_dense
            out_meta["point_idx"] = idx
            out_meta["gather_ok"] = gather_ok
        return (torch.from_numpy(x), torch.from_numpy(y),
                torch.from_numpy(mask), out_meta)


def collate_shape(batch):
    """把 dict meta 聚合成 batch tensor；xyz: (B,H,W,3)。"""
    xs, ys, ms = zip(*[(b[0], b[1], b[2]) for b in batch])
    has_xyz = "xyz" in batch[0][3]
    meta = {}
    if has_xyz:
        meta["xyz"] = torch.stack([torch.from_numpy(b[3]["xyz"]) for b in batch])
    return torch.stack(xs), torch.stack(ys), torch.stack(ms), meta
