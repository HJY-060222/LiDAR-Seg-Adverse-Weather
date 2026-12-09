# -*- coding: utf-8 -*-
"""候选区域：原始 argmax=19 且有回波的像素，8 邻域连通（列环绕、行不环绕）。

连通域称为"候选区域"，不直接认作物理实例。标签相关成员纯度在评分层算。
"""
import numpy as np

H, W, NC = 64, 2048, 19


def label_regions(seed_mask):
    """8 邻域连通域标记；列环绕，行不环绕。返回 (labels, n) 或 (None,0)。"""
    m = np.asarray(seed_mask, dtype=bool)
    if m.shape != (H, W):
        raise ValueError(f"bad mask shape {m.shape}")
    lab = np.zeros((H, W), dtype=np.int32)
    if not m.any():
        return lab, 0
    cols = np.roll(np.arange(W), -1)  # 列环绕邻居
    n = 0
    ys, xs = np.nonzero(m)
    for y, x in zip(ys.tolist(), xs.tolist()):
        if lab[y, x] != 0:
            continue
        n += 1
        lab[y, x] = n
        stack = [(y, x)]
        while stack:
            cy, cx = stack.pop()
            for dy in (-1, 0, 1):
                ny = cy + dy
                if ny < 0 or ny >= H:      # 行不环绕
                    continue
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    nx = int(cols[cx]) if dx == 1 else (int((cx - 1) % W) if dx == -1 else cx)
                    if m[ny, nx] and lab[ny, nx] == 0:
                        lab[ny, nx] = n
                        stack.append((ny, nx))
    return lab, n


def expand_window(mask_region, expand_rows, expand_cols):
    """矩形膨胀：行裁剪上下边界，列方位循环。"""
    r = np.asarray(mask_region, dtype=bool)
    out = r.copy()
    ys, xs = np.nonzero(r)
    for y in ys.tolist():
        for x in xs.tolist():
            for dy in range(-expand_rows, expand_rows + 1):
                ny = y + dy
                if ny < 0 or ny >= H:
                    continue
                for dx in range(-expand_cols, expand_cols + 1):
                    out[ny, (x + dx) % W] = True
    return out


def region_record(frame_id, lab, rid, pred, y, raw_mask, ring):
    """单候选记录：像素、TP/FP（仅汇总用）、占用 ring 数、双侧支持、最小线性索引。"""
    sel = lab == rid
    lin = np.flatnonzero(sel.ravel())
    min_lin = int(lin.min()) if len(lin) else -1
    valid_sup = sel & raw_mask & (y >= 1) & (y <= 19)
    sign_gt = sel & raw_mask & (y == 19)
    non_sign = sel & raw_mask & (y >= 1) & (y <= 18)
    rings = np.unique(ring[sel & raw_mask])
    return {
        "frame_id": frame_id,
        "region_id": f"{frame_id}#{rid:05d}",
        "min_lin": min_lin,
        "region_lin": lin.tolist(),
        "n_pixels": int(sel.sum()),
        "n_echo": int((sel & raw_mask).sum()),
        "n_valid_sup": int(valid_sup.sum()),
        "tp_sign": int(sign_gt.sum()),        # 有 sign 真值的点（预测=19 故为 TP）
        "fp_sign": int((sel & raw_mask & (y >= 1) & (y <= 18)).sum()),
        "n_rings": int(len(rings)),
        "both_sides_supported": bool(np.any(rings % 2 == 0) and np.any(rings % 2 == 1)),
    }


def extract_candidates(frame_id, pred, y, raw_mask, ring, cfg):
    """返回候选记录列表；只用 argmax=19 & raw_mask 的点做连通。"""
    seed = (np.asarray(pred) == 19) & np.asarray(raw_mask)
    lab, n = label_regions(seed)
    out = []
    for rid in range(1, n + 1):
        rec = region_record(frame_id, lab, rid, pred, y, raw_mask, ring)
        if rec["n_pixels"] < int(cfg["regions"]["min_pixels"]):
            continue
        win = expand_window(lab == rid,
                            int(cfg["regions"]["window_expand_rows"]),
                            int(cfg["regions"]["window_expand_cols"]))
        rec["window"] = win
        out.append(rec)
    return out
