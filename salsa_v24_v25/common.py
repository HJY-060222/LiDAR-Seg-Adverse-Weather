# -*- coding: utf-8 -*-
"""方向二十四/二十五共享底座：只读冻结 V2b、复用 V4 产物与指标口径。

红线：只 dense_fog train/val；任何 test 入口在读取帧前拒绝；零骨干训练。
"""
import os
import sys
import csv
import json
import hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, os.pardir))
V4 = os.path.join(ROOT, "salsa_v4_beam")
if V4 not in sys.path:
    sys.path.insert(0, V4)

import adapter as A          # V4 薄适配层
import metrics as M          # V4 指标口径
import verifier as V         # V4 验证器（Base 特征/阈值）
import regions as R          # V4 连通域

CFG = json.load(open(os.path.join(HERE, "config.json"), encoding="utf-8"))
V4_CFG = A.load_config(os.path.join(V4, "config.json"))
V4_MANIFEST = json.load(open(os.path.join(V4, "outputs", "v4_beam", "86973b3233fb", "s42", "manifest.json"), encoding="utf-8"))
V4_OUT = os.path.join(V4, "outputs", "v4_beam", V4_MANIFEST["config_hash"], "s42")
B1_OUT = os.path.join(ROOT, "salsa_v2", "outputs", "v3_b1_s42")
OUT = os.path.join(HERE, "outputs")


def jload(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def jdump(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if os.path.exists(path):
        os.remove(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def savez_replace(path, **arrays):
    """Windows 下 npz 可能被索引器占用；写临时文件后原子替换。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = os.path.join(os.path.dirname(os.path.abspath(path)),
                       os.path.basename(path).replace(".npz", "") + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def check_split(split):
    if split not in CFG["allowed_splits"]:
        raise ValueError(f"test access forbidden; split={split!r}")


def frame_ids(split):
    check_split(split)
    return A.frame_ids(A.exp_root(), "dense_fog", split, V4_CFG["split"]["sha256"])


def load_model(device):
    return A.load_model(A.exp_root(), V4_CFG, device)


def forward_frame(model, fid, device, split):
    check_split(split)  # test 在读取任何帧前被拒
    x, y, mask, ring = A.read_frame(A.exp_root(), "dense_fog", fid)
    lg = A.forward_logits(model, x, device)
    pred = lg.argmax(0).astype(np.int64)
    other = np.delete(lg, V4_CFG["sign_class"], axis=0)
    fallback = other.argmax(0).astype(np.int64)  # 索引 0..18 对应原类别 0..18
    return {"x": x, "y": y, "mask": mask, "ring": ring,
            "logits": lg, "pred": pred, "fallback": fallback,
            "other": other, "seq": A.seq_of(fid)}


def valid_cm(pred, y, mask):
    return A.valid_cm(A.raw_cm(pred, y, mask))


def metrics_from_cms(cms):
    cms = np.asarray(cms, dtype=np.float64)
    pc = M.per_class_iou(cms.sum(0))
    return {
        "F2": float(M.f2_frame(cms).mean()),
        "global": float(M.global_miou(cms.sum(0))),
        "blank_sign_fp": M.blank_fp_from_cm_stack(cms, V4_CFG["sign_class"]),
        "sign_recall": M.sign_recall_from_cm_stack(cms, V4_CFG["sign_class"]),
        "truck_iou": pc[16],
        "per_class_iou": {str(k): v for k, v in pc.items()},
    }


def write_operating_points(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fields = ["arm", "point", "threshold", "val_recall", "blank_fp_total",
              "blank_fp_mean", "frames_with_fp", "F2", "global", "truck_iou",
              "test_access"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def frontier_totals():
    """方向二十二封存前沿：78 帧均值折算为 32 无牌帧整数总像素。"""
    d = jload(os.path.join(B1_OUT, "equal_recall_val.json"))
    wp = d["workpoints"][CFG["frontier"]["arm"]]
    out = {}
    for band in ("0.95x_v2b_recall", "1.00x_v2b_recall"):
        bands = {}
        for ctrl in ("bias", "gate", "minpix"):
            b = wp[band]["bands"][ctrl]
            bands[ctrl] = float(b["val"]["sign_fp_px"]) * 78.0 if b.get("status") == "ok" else None
        out[band] = {"target_val_recall": float(wp[band]["target_val_recall"]),
                     "frontier_fp_total": bands}
    out["source_sha256"] = sha256(os.path.join(B1_OUT, "equal_recall_val.json"))
    out["unit"] = CFG["frontier"]["unit"]
    return out


def global_bias_fallback():
    """方向22封存的 0.95x recall 全局 bias 参数（非 gateable 类退回该偏置）。"""
    d = jload(os.path.join(B1_OUT, "equal_recall_val.json"))
    wp = d["workpoints"][CFG["frontier"]["arm"]]["0.95x_v2b_recall"]["bands"]["bias"]
    if wp.get("status") != "ok":
        raise RuntimeError("frozen global bias fallback unavailable")
    return float(wp["param"])


def recall_band(recall, base_recall):
    tol = 1e-9
    if recall >= base_recall - tol:
        return "1.00x_v2b_recall"
    if recall >= CFG["gates"]["recall_floor_ratio"] * base_recall - tol:
        return "0.95x_v2b_recall"
    return None


def paired_stats(cand_cms, base_cms, seqs, n_boot=None, seed=None):
    """空白帧 FP 差 + sign 召回差；按序列块 bootstrap 与 LOSO。"""
    n_boot = int(n_boot or CFG["gates"]["bootstrap_n"])
    seed = int(seed or CFG["gates"]["bootstrap_seed"])
    c = np.asarray(cand_cms, dtype=np.float64)
    b = np.asarray(base_cms, dtype=np.float64)
    seqs = np.asarray(seqs)
    bt = V4_CFG["sign_class"]

    def fp(cm):
        return cm[:, bt, :].sum(1) - cm[:, bt, bt]

    def gt(cm):
        return cm[:, :, bt].sum(1)

    def tp(cm):
        return cm[:, bt, bt]

    absent = gt(b) == 0
    d_fp = (fp(c) - fp(b))[absent]
    g_fp = seqs[absent]
    has_gt = gt(b) > 0
    d_rec = (tp(c) / np.maximum(gt(c), 1) - tp(b) / np.maximum(gt(b), 1))[has_gt]
    g_rec = seqs[has_gt]
    out = {"blank_frame_denominator": int(absent.sum()),
           "delta_blank_fp_point": float(d_fp.mean()) if len(d_fp) else None,
           "delta_recall_point": float(d_rec.mean()) if len(d_rec) else None}
    if len(d_fp) and len(set(g_fp.tolist())) >= 2:
        out["delta_blank_fp_bootstrap"] = M.block_bootstrap_ci(d_fp, g_fp, n_boot=n_boot, seed=seed)
        out["delta_blank_fp_loso"] = M.loso(d_fp, g_fp)
    else:
        out["delta_blank_fp_bootstrap"] = None
    if len(d_rec) and len(set(g_rec.tolist())) >= 2:
        out["delta_recall_bootstrap"] = M.block_bootstrap_ci(d_rec, g_rec, n_boot=n_boot, seed=seed)
        out["delta_recall_loso"] = M.loso(d_rec, g_rec)
    else:
        out["delta_recall_bootstrap"] = None
    return out


def _standardize_fit(Xtr, Xte):
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd[sd < 1e-12] = 1.0
    return (Xtr - mu) / sd, (Xte - mu) / sd


def group_oof_lr(rows, feature_keys, label_key, n_splits=None, C=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    n_splits = int(n_splits or CFG["d25"]["oof_splits"])
    C = float(C if C is not None else CFG["d25"]["C"])
    X = np.asarray([[float(r.get(k, 0.0)) for k in feature_keys] for r in rows], dtype=np.float64)
    y = np.asarray([int(r[label_key]) for r in rows], dtype=np.int64)
    g = np.asarray([str(r["seq"]) for r in rows])
    out = np.full(len(rows), np.nan, dtype=np.float64)
    if len(set(y.tolist())) < 2:
        return out
    gkf = GroupKFold(n_splits=min(n_splits, len(set(g.tolist()))))
    for tr, te in gkf.split(X, y, g):
        if len(set(y[tr].tolist())) < 2:
            continue
        a, b = _standardize_fit(X[tr], X[te])
        clf = LogisticRegression(C=C, solver="liblinear", max_iter=1000)
        clf.fit(a, y[tr])
        out[te] = clf.predict_proba(b)[:, 1]
    return out


def fit_predict_lr(train_rows, eval_rows, feature_keys, label_key, C=None):
    from sklearn.linear_model import LogisticRegression
    C = float(C if C is not None else CFG["d25"]["C"])
    Xtr = np.asarray([[float(r.get(k, 0.0)) for k in feature_keys] for r in train_rows], dtype=np.float64)
    ytr = np.asarray([int(r[label_key]) for r in train_rows], dtype=np.int64)
    Xe = np.asarray([[float(r.get(k, 0.0)) for k in feature_keys] for r in eval_rows], dtype=np.float64)
    if len(set(ytr.tolist())) < 2:
        return np.full(len(eval_rows), np.nan, dtype=np.float64)
    a, b = _standardize_fit(Xtr, Xe)
    clf = LogisticRegression(C=C, solver="liblinear", max_iter=1000)
    clf.fit(a, ytr)
    return clf.predict_proba(b)[:, 1]


def auprc(y, scores):
    from sklearn.metrics import average_precision_score
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    ok = np.isfinite(s)
    if ok.sum() == 0 or len(set(y[ok].tolist())) < 2:
        return None
    return float(average_precision_score(y[ok], s[ok]))
