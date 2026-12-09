# -*- coding: utf-8 -*-
"""轻量诊断器：Base / Random / Beam 三种同容量 L2 逻辑回归。

只用 train 拟合；按序列分组交叉拟合得折外 train 预测；固定标准化（train 均值/标准差）、C=1。
val 只产生报告。候选拆两条记录（tag=1 sign 点数, tag=0 有效非 sign 点数）不复制逐像素大表。
"""
import numpy as np

FEATURES = {
    "Base": ["margin_mean", "margin_max", "log_area", "dist_median", "n_rings", "row_span", "col_span"],
    "Random": ["margin_mean", "margin_max", "log_area", "dist_median", "n_rings", "row_span", "col_span",
               "rnd_delta_mean", "rnd_delta_min", "rnd_absdiff"],
    "Beam": ["margin_mean", "margin_max", "log_area", "dist_median", "n_rings", "row_span", "col_span",
             "beam_delta_mean", "beam_delta_min", "beam_absdiff"],
}


def _lr_fit_predict(Xtr, ytr, wtr, Xte, C=1.0):
    from sklearn.linear_model import LogisticRegression
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd[sd < 1e-12] = 1.0
    a = (Xtr - mu) / sd
    b = (Xte - mu) / sd
    clf = LogisticRegression(C=float(C), solver="liblinear", max_iter=1000)
    clf.fit(a, ytr, sample_weight=wtr)
    return clf.predict_proba(b)[:, 1]


def group_oof(rows, name, n_splits=4, seed=20261209):
    """序列分组折外预测；rows: list[dict]（已含特征与标签权重）。"""
    from sklearn.model_selection import GroupKFold
    feats = FEATURES[name]
    X = np.asarray([[float(r.get(f, 0.0)) for f in feats] for r in rows], dtype=np.float64)
    y = np.asarray([int(r.get("tp_sign", 0) > 0) for r in rows], dtype=np.int64)
    w = np.asarray([float(r["weight"]) for r in rows], dtype=np.float64)
    groups = np.asarray([r["seq"] for r in rows])
    out = np.full(len(rows), np.nan, dtype=np.float64)
    gkf = GroupKFold(n_splits=min(n_splits, len(set(groups))))
    for tr, te in gkf.split(X, y, groups):
        if len(set(y[tr])) < 2:
            continue
        out[te] = _lr_fit_predict(X[tr], y[tr], w[tr], X[te])
    return out


def fit_full_predict(rows, name, X_eval_rows):
    feats = FEATURES[name]
    X = np.asarray([[float(r.get(f, 0.0)) for f in feats] for r in rows], dtype=np.float64)
    y = np.asarray([int(r.get("tp_sign", 0) > 0) for r in rows], dtype=np.int64)
    w = np.asarray([float(r["weight"]) for r in rows], dtype=np.float64)
    Xe = np.asarray([[float(r.get(f, 0.0)) for f in feats] for r in X_eval_rows], dtype=np.float64)
    return _lr_fit_predict(X, y, w, Xe)


def threshold_for_recall(scores, sign_pixels, floor_ratio):
    """在 train 折外选满足 '保留 sign 像素 >= floor_ratio × 全部 sign 像素' 的最严格阈值。

    sign_pixels: 每个候选的原模型 sign TP 像素数（像素级召回权重，非候选等权）。
    """
    s = np.asarray(scores, dtype=np.float64)
    px = np.asarray(sign_pixels, dtype=np.float64)
    ok = np.isfinite(s) & (px > 0)
    s, px = s[ok], px[ok]
    if len(s) == 0 or px.sum() <= 0:
        return None
    target = float(floor_ratio)
    total = px.sum()
    # 任务单要求“满足召回门槛的最严格阈值”：从高到低扫描，返回仍能
    # 保住 floor_ratio 像素召回的最高阈值。低到高会返回最宽松阈值，属错误。
    cand = sorted(set(s.tolist()), reverse=True)
    for t in cand:
        if px[s >= t].sum() / total >= target:
            return float(t)
    return float(s.min())
