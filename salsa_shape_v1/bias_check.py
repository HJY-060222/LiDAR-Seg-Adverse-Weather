# -*- coding: utf-8 -*-
"""零训练 logit 偏置检验（玻尔第一步）：验证简单类别校准是否已足够。

防泄漏设计（任务书/玻尔硬要求）：
- 用 SALSA-full 在 val 上的 logits（best_full 权重，零训练）；
- 按采集序列把 val 78 帧分成"校准帧"与"评价帧"，两组帧**互斥**；
- 只在校准帧拟合 b_c；只在评价帧报告 mIoU；绝不同一批帧既拟合又报告；
- 由于 shape 的 0.314454 是全 val 口径，main.cmd_bias_check 在同一批评价帧上
  **自洽重算** shape（best_shape 逐帧前向）与 full（导出 logits，bias=0）的
  global mIoU，保证公平比较；不读取旧逐帧 CM 文件（其 frame_id 与内容错配）。

拟合目标：坐标上升最大化校准帧 global mIoU（4 个目标类偏置，或仅 traffic-sign）。
"""
import os
import json
import numpy as np
import torch

NUM_CLASSES = 20
TARGET_IDS = (15, 16, 18, 19)  # vegetation, trunk, pole, traffic-sign


def global_miou_from_cm(cm):
    inter = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - inter
    ok = union > 0
    ok[0] = False
    return float(np.mean(inter[ok] / union[ok])) if ok.any() else float("nan")


def per_class_from_cm(cm):
    inter = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - inter
    return {int(c): (float(inter[c] / union[c]) if union[c] > 0 else None)
            for c in range(1, NUM_CLASSES)}


def cm_from_logits_y(logits, y, mask):
    """logits (N,20), y (N,), mask (N,) bool → 20x20 混淆矩阵。"""
    pred = np.asarray(logits).argmax(1).astype(np.int64)
    yt = np.asarray(y).astype(np.int64)
    mk = np.asarray(mask).astype(bool) & (yt > 0) & (yt < NUM_CLASSES)
    idx = pred[mk] * NUM_CLASSES + yt[mk]
    return np.bincount(idx, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES).astype(np.float64)


_OTHER_CLS = np.array([c for c in range(NUM_CLASSES) if c not in TARGET_IDS], dtype=np.int64)


def compress_logits(logits):
    """偏置只加在 4 个目标类上，故 argmax 只需比较：4 个目标 logit 与 16 个非目标的最大值。
    数学等价于对完整 20 维加偏置后 argmax，但避免每步复制 (N,20) 大数组。"""
    z = np.asarray(logits, dtype=np.float64)
    tgt = z[:, list(TARGET_IDS)].copy()                       # (N,4)
    other = z[:, _OTHER_CLS]
    other_max = other.max(1)                                   # (N,)
    other_cls = _OTHER_CLS[other.argmax(1)]                    # (N,)
    return tgt, other_max, other_cls


def cm_from_compressed(comp, bias_vec, y, mask):
    tgt, other_max, other_cls = comp
    cand = np.concatenate([tgt + bias_vec[None, :], other_max[:, None]], axis=1)  # (N,5)
    win = cand.argmax(1)                                       # 0..3=target,4=other
    # np.where 会先求值两个分支，win=4 会越界索引 TARGET_IDS，故先 clip
    tgt_arr = np.asarray(TARGET_IDS)
    pred = np.where(win < 4, tgt_arr[np.clip(win, 0, 3)], other_cls)
    yt = np.asarray(y).astype(np.int64)
    mk = np.asarray(mask).astype(bool) & (yt > 0) & (yt < NUM_CLASSES)
    idx = pred[mk] * NUM_CLASSES + yt[mk]
    return np.bincount(idx, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES).astype(np.float64)


def apply_bias_and_cm(logits, bias, y, mask):
    """保留原接口（供单测/外部调用）：内部走紧凑表示。"""
    comp = compress_logits(logits)
    bvec = np.array([float(bias.get(int(c), 0.0)) for c in TARGET_IDS], dtype=np.float64)
    return cm_from_compressed(comp, bvec, y, mask)


def split_frames_by_sequence(frame_ids, seed=42, calib_frac=0.5):
    """按采集序列（去掉末尾帧号）划分校准/评价帧，保证同一序列的帧不跨组。
    用固定 seed 打乱序列后按累计帧数贪心分配，尽量接近 calib_frac 且避免泄漏。
    返回 (calib_idx, eval_idx, seq_info)。"""
    seqs = {}
    for i, fid in enumerate(frame_ids):
        key = fid.rsplit("_", 1)[0]
        seqs.setdefault(key, []).append(i)
    keys = sorted(seqs)
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(keys))
    target = calib_frac * len(frame_ids)
    calib_idx, eval_idx = [], []
    acc = 0
    detail = []
    for j in order:
        k = keys[j]
        idxs = seqs[k]
        # 贪心：若加入该序列后离 target 更近，则归校准，否则归评价
        if acc < target:
            calib_idx.extend(idxs)
            acc += len(idxs)
            detail.append((k, len(idxs), "calib"))
        else:
            eval_idx.extend(idxs)
            detail.append((k, len(idxs), "eval"))
    calib_idx = sorted(calib_idx)
    eval_idx = sorted(eval_idx)
    assert set(calib_idx).isdisjoint(eval_idx), "calib/eval must be disjoint"
    assert len(calib_idx) + len(eval_idx) == len(frame_ids)
    # 边界防护：两组都必须非空，否则拟合/评价会静默产出 nan
    if len(calib_idx) == 0 or len(eval_idx) == 0:
        raise ValueError(f"calib/eval 划分退化：calib={len(calib_idx)}, eval={len(eval_idx)}; "
                         f"共 {len(keys)} 个序列、{len(frame_ids)} 帧，无法按序列分组。")
    return calib_idx, eval_idx, {"n_sequences": len(keys), "split_detail": detail}


def fit_bias_calibration(frames, calib_idx, target_ids=TARGET_IDS,
                         grid=np.arange(-4.0, 4.01, 0.1), rounds=3):
    """只在校准帧上坐标上升拟合目标类偏置，最大化校准帧 global mIoU。
    frames[i] 需含 'comp'=compress_logits(logits)；y/mask。绝不触碰 eval_idx。"""
    bias = {int(c): 0.0 for c in target_ids}

    def bvec(b):
        return np.array([float(b.get(int(c), 0.0)) for c in TARGET_IDS], dtype=np.float64)

    def calib_miou(b):
        v = bvec(b)
        cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.float64)
        for i in calib_idx:
            f = frames[i]
            cm += cm_from_compressed(f["comp"], v, f["y"], f["mask"])
        return global_miou_from_cm(cm)

    best_val = calib_miou(bias)
    for _ in range(rounds):
        for c in target_ids:
            c = int(c)
            cur_best, cur_v = bias[c], best_val
            for g in grid:
                trial = dict(bias)
                trial[c] = float(g)
                v = calib_miou(trial)
                if v > cur_v + 1e-9:
                    cur_v, cur_best = v, float(g)
            bias[c] = cur_best
            best_val = cur_v
    return bias, best_val


def evaluate_bias(frames, eval_idx, bias):
    b = np.array([float(bias.get(int(c), 0.0)) for c in TARGET_IDS], dtype=np.float64)
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.float64)
    for i in eval_idx:
        f = frames[i]
        cm += cm_from_compressed(f["comp"], b, f["y"], f["mask"])
    return {"global_miou": global_miou_from_cm(cm), "per_class_iou": per_class_from_cm(cm)}
