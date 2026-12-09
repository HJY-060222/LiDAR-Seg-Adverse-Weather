# -*- coding: utf-8 -*-
"""V4 指标：逐帧 F2、global mIoU、空白帧 FP 三单位、序列块 bootstrap、配对检验。"""
import numpy as np

NC = 20


def f2_frame(cm):
    """cm 可为 (N,20,20) 或 (20,20)；逐帧 union-present mIoU。cm 须为 valid 口径。"""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    union = cm.sum(-1) + cm.sum(-2) - tp
    hit, denom = tp[..., 1:], union[..., 1:]
    present = denom > 0
    if np.any(present.sum(-1) == 0):
        raise ValueError("frame without eligible classes")
    out = np.divide(hit, denom, out=np.zeros_like(hit), where=present)
    return out.sum(-1) / np.maximum(present.sum(-1), 1)


def global_miou(cm_sum):
    cm = np.asarray(cm_sum, dtype=np.float64)
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    ok = union > 0
    ok[0] = False
    return float(np.mean(tp[ok] / union[ok])) if ok.any() else float("nan")


def per_class_iou(cm_sum):
    cm = np.asarray(cm_sum, dtype=np.float64)
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    out = {}
    for c in range(1, NC):
        out[c] = float(tp[c] / union[c]) if union[c] > 0 else None
    return out


def _valid_stack(cm_stack):
    """强制 valid 口径：cm[pred,true] 且 true=0(ignore) 列清零。"""
    cms = np.asarray(cm_stack, dtype=np.float64).copy()
    if cms.shape[-2:] != (NC, NC):
        raise ValueError(f"bad cm shape {cms.shape}")
    # 只清 true=0 列（ignore 不参与监督）；pred=0 行必须保留，
    # 它对真值类 c 是漏报，计入 union[c]（"预测为 0 仍计错"）。
    cms[..., 0] = 0.0
    return cms


def blank_fp_from_cm_stack(cm_stack, cls):
    """空白帧（该帧有效监督内 GT 中 cls 支持=0）的 FP 三单位。cm_stack: (N,20,20)。

    FP = pred=cls 且 true∈[1,19] 且 true!=cls；true=0 不计。
    """
    cms = _valid_stack(cm_stack)
    if cms.ndim == 2:
        cms = cms[None, ...]
    gt = cms.sum(1)                       # (N,20) 对 pred 维求和 -> 真值列
    absent = gt[:, cls] == 0
    fp = cms[absent, cls, :].sum(1) - cms[absent, cls, cls]
    n = int(absent.sum())
    return {
        "class": int(cls),
        "n_absent_frames": n,
        "fp_pixels": int(fp.sum()),
        "fp_per_absent_frame": float(fp.sum() / n) if n else None,
        "frames_with_fp": int((fp > 0).sum()),
    }


def sign_recall_from_cm_stack(cm_stack, cls=19):
    cms = _valid_stack(cm_stack)
    if cms.ndim == 2:
        cms = cms[None, ...]
    gt = cms[:, :, cls].sum()
    tp = cms[:, cls, cls].sum()
    return {"gt": int(gt), "tp": int(tp), "recall": float(tp / gt) if gt > 0 else None}


def block_bootstrap_ci(delta, groups, n_boot=10000, seed=20261209):
    """序列块 bootstrap：先按块聚合，再重采样块。delta/groups 等长。"""
    delta = np.asarray(delta, dtype=np.float64)
    groups = np.asarray(groups)
    if len(delta) != len(groups):
        raise ValueError("length mismatch")
    _, inv = np.unique(groups, return_inverse=True)
    sizes = np.bincount(inv)
    totals = np.bincount(inv, weights=delta)
    rng = np.random.default_rng(int(seed))
    draws = rng.integers(len(sizes), size=(int(n_boot), len(sizes)))
    vals = totals[draws].sum(1) / np.maximum(sizes[draws].sum(1), 1)
    return {
        "point": float(delta.mean()),
        "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
        "n_blocks": int(len(sizes)),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def loso(delta, groups):
    """leave-one-sequence-out：逐段剔除后的均值。"""
    delta = np.asarray(delta, dtype=np.float64)
    groups = np.asarray(groups)
    out = []
    for g in np.unique(groups):
        keep = groups != g
        out.append({"left_out": str(g), "mean": float(delta[keep].mean()) if keep.any() else None})
    return out
