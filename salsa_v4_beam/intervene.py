# -*- coding: utf-8 -*-
"""冻结权重干预：按真实 ring 奇偶删束 + 匹配随机删点对照。

- 两视图：删所有 odd / 删所有 even（在窗口 W 内）；W 外不变。
- 读出锚点 Q = R 中该方向保留的全部点；真实与随机都不删 Q。
- 随机对照按距离桶在 W 内非锚点原始有效回波中等量无放回删除。
"""
import hashlib

import numpy as np

H, W = 64, 2048


def stable_seed(frame_id, region_id, direction, repeat, salt):
    key = f"{salt}|{frame_id}|{region_id}|{direction}|{repeat}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def make_views(x, raw_mask, ring, window, region_mask):
    """一次产生对称两视图：view_a=删 odd 束（保留 even），Q_a=R∩even；
    view_b=删 even 束（保留 odd），Q_b=R∩odd。返回 dict 或 None(unsupported)。
    """
    in_w = np.asarray(window, dtype=bool)
    in_r = np.asarray(region_mask, dtype=bool)
    echo = np.asarray(raw_mask, dtype=bool)
    ring = np.asarray(ring, dtype=np.int64)
    odd = (ring % 2) == 1

    # 方向 A：保留 even（删 odd）；方向 B：保留 odd（删 even）
    keep_a = ~odd
    keep_b = odd
    Q_a = in_r & echo & keep_a
    Q_b = in_r & echo & keep_b
    del_a = in_w & echo & odd          # 删除集合（在 W 内）
    del_b = in_w & echo & (~odd)
    if not Q_a.any() or not Q_b.any():
        return None  # unsupported

    va = np.asarray(x, dtype=np.float32).copy()
    vb = np.asarray(x, dtype=np.float32).copy()
    ma = echo.copy()
    mb = echo.copy()
    va[:, del_a] = 0.0
    vb[:, del_b] = 0.0
    ma[del_a] = False
    mb[del_b] = False
    return dict(view_a=(va, ma), view_b=(vb, mb),
                Q_a=Q_a, Q_b=Q_b, del_a=del_a, del_b=del_b)


def distance_buckets(rv_range, bins):
    b = np.digitize(np.asarray(rv_range).ravel(), bins)
    return b.reshape(rv_range.shape)


def matched_random_delete(rv_range, echo, anchors, del_true, buckets, seed, allow_mask=None, *, region_mask=None):
    """真实删点按距离桶等量随机删（不删 anchor）；返回 (mask, overlap, degenerate)。

    allow_mask 限定候选池（通常为 W）；region_mask 使距离桶进一步区分候选内外。
    """
    rng = np.random.default_rng(int(seed))
    pool = echo & (~anchors)
    if allow_mask is not None:
        pool = pool & np.asarray(allow_mask, dtype=bool)
    out = np.zeros_like(echo)
    overlap = 0
    degenerate = False
    if np.any(del_true & ~pool):
        raise ValueError("True deletion must be inside the allowed non-anchor echo pool")
    region = np.zeros_like(echo) if region_mask is None else np.asarray(region_mask, dtype=bool)
    # Joint strata: candidate interior and exterior, then distance.
    strata = 2 * buckets + region.astype(np.int64)
    for b in np.unique(strata[del_true]):
        need = int((del_true & (strata == b)).sum())
        cand = np.flatnonzero(pool & (strata == b))
        if need <= 0:
            continue
        if len(cand) < need:
            raise ValueError("Matched random control has insufficient candidates")
        if need == 0:
            continue
        pick = rng.choice(cand, size=need, replace=False)
        out.ravel()[pick] = True
    # 重合率：随机删除集合与真实删除集合逐点相同的比例。
    # 任务单要求：手工构造"随机只能得到原遮挡"的样例必须标退化。
    overlap = int((out & del_true).sum())
    n_del = int(del_true.sum())
    if n_del > 0 and overlap == n_del:
        degenerate = True
    return out, overlap, degenerate


def margin_stats(logits, anchor_mask, cls=19):
    """Q 内 margin = logit[19]-max(other)；返回均值/胜出比例。"""
    m = np.asarray(anchor_mask, dtype=bool)
    if not m.any():
        return None
    z = np.asarray(logits, dtype=np.float64)
    l19 = z[cls, m]
    others = np.delete(z, cls, axis=0)[:, m].max(axis=0)
    margin = l19 - others
    return {"mean": float(margin.mean()), "win_frac": float((margin > 0).mean()), "n": int(m.sum())}
