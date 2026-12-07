# -*- coding: utf-8 -*-
"""双口径 mIoU 与逐类混淆；类别 ID 硬锁定 15/16/18/19。

- global_miou：累计整划分 20x20 混淆矩阵，按 union>0 的类宏平均（复现历史 0.299159）。
  注意任务书 8.1.4 写的是 gt 存在类(cm.sum(axis=1)>0)，那会得 0.391 与历史不符；
  历史 s07::global_miou 用 union>0，本实现以其为准并在报告注明该口径差异。
- frame_miou：逐帧各自存在类 mIoU 再对帧平均（对应历史 test 0.21087）。
"""
import numpy as np
import torch

NUM_CLASSES = 20
TARGET_NAMES = {15: "vegetation", 16: "trunk", 18: "pole", 19: "traffic-sign"}


def confusion_from_logits(logits, y, mask):
    """返回 20x20 numpy 混淆矩阵 cm[pred, truth]：行=预测，列=真值。

    label20 已在外层映射为 0；pred=0 计入有效像素行并惩罚 union。
    统一口径（V2 修复2）：列和 cm[:,c].sum()=GT support；行和 cm[c,:].sum()=pred_count。
    """
    pred = logits.argmax(1).detach().cpu().numpy().astype(np.int64)
    yt = y.detach().cpu().numpy().astype(np.int64)
    mk = mask.detach().cpu().numpy().astype(bool) & (yt > 0) & (yt < NUM_CLASSES)
    if pred.ndim == 3:  # (B,H,W)
        idx = (pred[mk] * NUM_CLASSES + yt[mk])
    else:  # (H,W)
        idx = (pred[mk] * NUM_CLASSES + yt[mk])
    return np.bincount(idx, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES).astype(np.float64)


def global_miou(cm):
    inter = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - inter
    ok = (union > 0)
    ok[0] = False
    return float(np.mean((inter[ok] / union[ok]))) if ok.any() else float("nan"), inter, union


def frame_miou(cm_list):
    vals = []
    for cm in cm_list:
        v, _, _ = global_miou(cm)
        if v == v:
            vals.append(v)
    return float(np.mean(vals)) if vals else float("nan")


def per_class_iou(cm):
    inter = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - inter
    return {i: float(inter[i] / union[i]) if union[i] > 0 else None
            for i in range(1, NUM_CLASSES)}


def tp_fp_fn_from_cm(cm):
    """每类 TP/FP/FN；cm[pred, truth]：列和=support(GT)，行和=pred_count。"""
    out = {}
    for c in range(1, NUM_CLASSES):
        tp = float(cm[c, c])
        support = float(cm[:, c].sum())   # GT 真值为 c
        pred_cnt = float(cm[c, :].sum())  # 预测为 c
        fp = pred_cnt - tp
        fn = support - tp
        out[c] = {"tp": int(tp), "fp": int(fp), "fn": int(fn),
                  "support": int(support), "pred_count": int(pred_cnt)}
    return out


def misclassified_examples(logits, y, mask, frame_id, classes=(15, 16, 18, 19), max_n=50):
    """失败样例：目标类被判错或错判成目标类的像素 ID（行列、真值、预测）。"""
    pred = logits.argmax(1).detach().cpu().numpy().astype(np.int64)
    yt = y.detach().cpu().numpy().astype(np.int64)
    mk = mask.detach().cpu().numpy().astype(bool) & (yt > 0) & (yt < 20)
    involved = np.isin(yt, classes) | np.isin(pred, classes)
    bad = mk & involved & (pred != yt)
    # bad 形状为 (1,H,W)（调用处按单帧切片传入），np.nonzero 返回 3 个轴，
    # 只解包 2 个会抛 ValueError。 squeeze 掉 batch 维后按 (H,W) 取行列。
    if bad.ndim == 3:
        bad = bad[0]
        pred = pred[0]
        yt = yt[0]
    rows, cols = np.nonzero(bad)
    if len(rows) > max_n:
        sel = np.linspace(0, len(rows) - 1, max_n).astype(int)
        rows, cols = rows[sel], cols[sel]
    return [dict(frame_id=frame_id, row=int(r), col=int(c),
                 gt=int(yt[r, c]), pred=int(pred[r, c])) for r, c in zip(rows, cols)]


def pair_confusions(cm):
    """三对双向混淆，cm[pred, truth]。返回 {(a,b): ...}。

    V2 修复2：a_as_b = GT=a 被错判成 b = cm[pred=b, truth=a] = cm[b, a]；
              b_as_a = GT=b 被错判成 a = cm[a, b]。
    """
    pairs = [(16, 15), (19, 15), (19, 18)]
    out = {}
    for a, b in pairs:
        # JSON 不支持 tuple 作为 key，用字符串键 "a-b"，否则 val-report 写盘时抛 TypeError。
        out[f"{a}-{b}"] = {"a_as_a": float(cm[a, a]), "a_as_b": float(cm[b, a]),
                          "b_as_a": float(cm[a, b]), "b_as_b": float(cm[b, b])}
    return out
