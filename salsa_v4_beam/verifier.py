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


def _arrays(rows, name):
    X = np.asarray([[float(r[f]) for f in FEATURES[name]] for r in rows], dtype=np.float64)
    pos = np.asarray([r["tp_sign"] for r in rows], dtype=np.float64)
    neg = np.asarray([r["n_valid_sup"] - r["tp_sign"] for r in rows], dtype=np.float64)
    if not len(X) or not np.isfinite(X).all() or np.any(pos < 0) or np.any(neg < 0):
        raise ValueError("Invalid or missing verifier features/labels")
    return X, pos, neg


def fit(rows, name):
    from sklearn.linear_model import LogisticRegression
    X, pos, neg = _arrays(rows, name)
    if pos.sum() <= 0 or neg.sum() <= 0:
        raise ValueError("Both weighted supervision classes are required")
    mu = X.mean(0)
    sd = X.std(0)
    sd[sd < 1e-12] = 1.0
    Z = (X - mu) / sd
    # Split each mixed region into two identical feature vectors with point-count weights.
    clf = LogisticRegression(C=1.0, solver="liblinear", max_iter=1000)
    clf.fit(np.concatenate([Z[pos > 0], Z[neg > 0]]),
            np.concatenate([np.ones((pos > 0).sum()), np.zeros((neg > 0).sum())]),
            sample_weight=np.concatenate([pos[pos > 0], neg[neg > 0]]))
    return dict(features=FEATURES[name], mean=mu.tolist(), scale=sd.tolist(),
                coef=clf.coef_[0].tolist(), intercept=float(clf.intercept_[0]))


def predict(state, rows):
    X = np.asarray([[float(r[f]) for f in state["features"]] for r in rows], dtype=np.float64)
    if not len(X):
        return np.empty(0)
    if not np.isfinite(X).all():
        raise ValueError("Non-finite verifier features")
    z = ((X - state["mean"]) / state["scale"]) @ state["coef"] + state["intercept"]
    return 1.0 / (1.0 + np.exp(-np.clip(z, -700, 700)))


def choose_folds(rows):
    from sklearn.model_selection import GroupKFold
    groups = np.asarray([r["seq"] for r in rows])
    pos = np.asarray([r["tp_sign"] for r in rows])
    neg = np.asarray([r["n_valid_sup"] - r["tp_sign"] for r in rows])
    for k in range(min(5, len(set(groups))), 1, -1):
        folds = list(GroupKFold(n_splits=k).split(pos, groups=groups))
        if all(pos[tr].sum() > 0 and neg[tr].sum() > 0 for tr, _ in folds):
            return folds
    raise ValueError("CALIBRATION_UNSUPPORTED: no sequence folds with both training classes")


def group_oof(rows, name, folds=None):
    folds = choose_folds(rows) if folds is None else folds
    out = np.full(len(rows), np.nan, dtype=np.float64)
    for tr, te in folds:
        model = fit([rows[i] for i in tr], name)
        out[te] = predict(model, [rows[i] for i in te])
    if not np.isfinite(out).all():
        raise ValueError("Incomplete OOF coverage")
    return out


def fit_full_predict(rows, name, X_eval_rows):
    return predict(fit(rows, name), X_eval_rows)


def threshold_for_recall(scores, sign_pixels, floor_ratio, fallback_tp=0):
    """All scored candidates plus guaranteed unchanged fallback candidates form the denominator."""
    s = np.asarray(scores, dtype=np.float64)
    px = np.asarray(sign_pixels, dtype=np.float64)
    if s.shape != px.shape or not np.isfinite(s).all() or np.any(px < 0) or fallback_tp < 0:
        raise ValueError("Incomplete scores or invalid TP counts")
    total = float(px.sum() + fallback_tp)
    if total <= 0:
        raise ValueError("No original sign TP")
    # Scores are probabilities: threshold 2 rejects every scored candidate.
    if fallback_tp / total >= floor_ratio:
        return 2.0
    for t in sorted(set(s.tolist()), reverse=True):
        if (fallback_tp + px[s >= t].sum()) / total >= floor_ratio:
            return float(t)
    raise ValueError("No feasible threshold")
