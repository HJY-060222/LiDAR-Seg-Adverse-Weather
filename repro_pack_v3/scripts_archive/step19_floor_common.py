# -*- coding: utf-8 -*-
"""P2-floor 抬高下限实验公共底座（E1 随机/零训练门控对照、E2 集成分数、E3 协议排名分析、E4 逐类分解与部署开销）。

设计纪律（与 p1_common / p1_11 完全一致）：
  - 全部实验零重训，只读 p1_01 导出的 CE 逐点缓存（ce_points_val/test.npz）；
    learned 分数 = q=softmax(dec)[1]，零训练基线 = 同模型 seg logits 派生的 msp/entropy/maxlogit/energy。
  - 主口径：三 seed 平均分 + seed-42 base（pred_s42），与 p1_11 矩阵 A 逐项一致；
    单模型口径用 seed-42 分数，与论文 4.2 一致。
  - 阈值只在 validation 冻结（S.freeze_tau：pooled mIoU_OF 最大、并列取大 τ），test 每配置只评一次。
  - 闭环预测与混淆矩阵一律复用 S.C.closedloop_pred / miou_of_cm / miou_of_from_cm，不另造指标。
  - 序列配对差：74 序列中仅含 invalid 点的 69 序列可评，成块 bootstrap 复用 S.seq_boot_paired(seed=20261215)。
  - 锚定断言：learned 主口径 mIoU_OF 与 pooled AUPRC 必须精确复现 p1_11_cross_weather.json 矩阵 A，
    否则非零退出，任何下游结论不得生成。
本模块只提供工具与路径，不执行任何脚本主体。
"""
import os, sys, json, hashlib, datetime
import numpy as np
from sklearn.metrics import average_precision_score

# p1_common 位于 step12_p1；本目录脚本须先注入该路径（p1_common 自身会再注入其依赖路径）
_HERE = os.path.dirname(os.path.abspath(__file__))
# EXP_ROOT 必须在导入 p1_common/seqmap_fix 之前就位（其模块级代码立即读取 snow_split.json）
os.environ.setdefault("EXP_ROOT", os.path.dirname(os.path.dirname(_HERE)))
_STEP12 = os.path.join(os.path.dirname(_HERE), "step12_p1")
for _p in (_STEP12, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import p1_common as S  # noqa: E402

OUT = os.path.join(S.D3E, "step19_floor_raising")
TAU_FROZEN_SRC = os.path.join(S.D3E, "step11_p0_repair", "p0_recomputed_tables.json")
ANCHOR_SRC = os.path.join(S.D3E, "step12_p1", "p1_11_cross_weather.json")

SEEDS = S.SEEDS
# SemanticKITTI/SemanticSTF 19 有效类（label 1..19），用于 E4 逐类分解的可读输出
CLASS_NAMES = ["car", "bicycle", "motorcycle", "truck", "other-vehicle", "person",
               "bicyclist", "motorcyclist", "road", "parking", "sidewalk", "other-ground",
               "building", "fence", "vegetation", "trunk", "terrain", "pole", "traffic-sign"]

_CACHE = {}


def freeze(name, rules):
    """预注册冻结记录（写入本实验目录，与 S.freeze 同构）。"""
    os.makedirs(OUT, exist_ok=True)
    o = dict(task=name, rules=list(rules),
             created=datetime.datetime.now().isoformat(timespec="seconds"))
    raw = json.dumps(o, ensure_ascii=False, sort_keys=True).encode("utf-8")
    o["sha256"] = hashlib.sha256(raw).hexdigest()
    with open(os.path.join(OUT, "prereg_%s.json" % name), "w", encoding="utf-8") as f:
        json.dump(o, f, ensure_ascii=False, indent=2)
    return o["sha256"]


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def jdump(name, obj):
    os.makedirs(OUT, exist_ok=True)
    obj = _clean(dict(obj))
    obj.setdefault("generated", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    p = os.path.join(OUT, name)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
    print("  写出 %s" % p, flush=True)
    return p


def cache(split):
    """读 CE 缓存为 dict（只读一次，进程内复用）。"""
    if split not in _CACHE:
        z = S.load_cache(split)
        _CACHE[split] = {k: z[k] for k in z.files}
    return _CACHE[split]


def qmean(d, prefix, seeds=SEEDS):
    """三 seed 按点平均分（与 p1_11 qmean 同实现）。"""
    return S.q3(np.stack([d["%s_s%d" % (prefix, s)].astype(float) for s in seeds]))


def tau_frozen_main():
    with open(TAU_FROZEN_SRC, encoding="utf-8") as f:
        return float(json.load(f)["tau_frozen"])


def anchor_matrix_a():
    with open(ANCHOR_SRC, encoding="utf-8") as f:
        return json.load(f)["matrices"]["A_snow_to_snow"]


def auprc(y, s):
    return float(average_precision_score((y == 20).astype(np.int64), np.asarray(s, float)))


def closedloop(base, score, tau):
    return S.C.closedloop_pred(np.asarray(score, float), np.asarray(base, np.int64), tau).astype(np.int64)


def full_metrics(y, yhat):
    """由闭环预测算全套 Table 口径指标（与 p1_11 gate_metrics 的派生列一致）。"""
    y = y.astype(np.int64)
    r = S.C.miou_of_from_cm(S.C.miou_of_cm(y, yhat))
    n_invalid = int((y == 20).sum())
    n_valid = int((y != 20).sum())
    fpv = int(r["n_fp_invalid"])
    fi = int(r["n_fi"])
    return dict(miou_of=float(r["miou_of"]),
                fi_rate=fi / max(n_valid, 1),
                valid_coverage=(n_valid - fi) / max(n_valid, 1),
                invalid_suppression=1.0 - fpv / max(n_invalid, 1),
                rejected=int((yhat == 20).sum()),
                n_points=int(len(y)), n_invalid=n_invalid, n_valid=n_valid,
                fp_invalid=fpv, fi=fi)


def masked_miou(y, pred):
    """masked 19 类协议（offline oracle mask）：仅 valid 点、闭集预测 1..19，
    逐类 IoU（并集为 0 的类跳过）后取宏均值。与部署无关，仅用于 E3 对照。"""
    y = y.astype(np.int64)
    pred = pred.astype(np.int64)
    m = (y >= 1) & (y <= 19)
    yy, pp = y[m], pred[m]
    ious = []
    for c in range(1, 20):
        a, b = (yy == c), (pp == c)
        u = int((a | b).sum())
        if u:
            ious.append(float((a & b).sum()) / u)
    return float(np.mean(ious))


def per_seq_miou(y, yhat, sid, seq_index):
    """逐序列 mIoU_OF；seq_index = {seq_id: 点下标数组}（预计算，避免重复布尔扫描）。
    仅含 invalid 点的序列可评（与 p0_four_systems.paired_ci 同口径，69 序列）。"""
    y = y.astype(np.int64)
    out = {}
    for g, idx in seq_index.items():
        if (y[idx] == 20).sum() == 0:
            continue
        out[g] = float(S.C.miou_of_from_cm(S.C.miou_of_cm(y[idx], yhat[idx]))["miou_of"])
    return out


def paired_ci(miou_a, miou_b):
    """两个系统的逐序列 mIoU_OF 配对差（a-b，正值=a 更好）+ 成块 bootstrap CI。
    输入为 per_seq_miou 的字典，取共有可评序列。"""
    common = sorted(set(miou_a) & set(miou_b))
    diffs = [miou_a[g] - miou_b[g] for g in common]
    return dict(mean=float(np.mean(diffs)), ci95=S.seq_boot_paired(diffs), n=len(diffs))


def seq_index_test(sid):
    """{seq_id: 点下标} 预计算。"""
    return {int(g): np.where(sid == g)[0] for g in np.unique(sid)}


def minmax_by_val(s_val, s_test):
    """零训练分数按 validation 分数范围 min-max 归一化到 [0,1]（与论文 3.4 节
    DSOR/邻域计数基线的阈值前归一化协议一致）。maxlogit/energy 为负值域，
    不归一化直接套 TAU_GRID 会导致永不拒绝。AUPRC 不受影响（单调变换），
    仍在原始分数上计算。返回 (norm_val, norm_test, 记录)。"""
    lo = float(np.min(s_val))
    hi = float(np.max(s_val))
    assert hi > lo, "validation 分数退化为常数，无法归一化"
    norm = lambda s: np.clip((np.asarray(s, dtype=float) - lo) / (hi - lo), 0.0, 1.0)
    return norm(s_val), norm(s_test), dict(val_min=lo, val_max=hi, clip="[0,1]")


def learned_reference():
    """主口径 learned 参照：三 seed 平均 q + seed-42 base + 主协议冻结 τ。
    返回 (test/val 各字段)，并对矩阵 A 做硬锚定断言。"""
    ct, cv = cache("test"), cache("val")
    y = ct["y"].astype(np.int64)
    base = ct["pred_s42"].astype(np.int64)
    qm = qmean(ct, "q")
    tau = tau_frozen_main()
    yhat = closedloop(base, qm, tau)
    a = anchor_matrix_a()
    m = full_metrics(y, yhat)
    ap = auprc(y, qm)
    assert abs(m["miou_of"] - a["miou_of"]) < 1e-9, \
        "锚定失败：learned mIoU_OF %.12f != 矩阵A %.12f" % (m["miou_of"], a["miou_of"])
    assert abs(ap - a["pooled_auprc"]) < 1e-9, \
        "锚定失败：pooled AUPRC %.12f != 矩阵A %.12f" % (ap, a["pooled_auprc"])
    print("  [锚定通过] learned 主口径 mIoU_OF=%.6f / pooled AUPRC=%.6f 与矩阵A一致"
          % (m["miou_of"], ap), flush=True)
    return dict(y=y, base=base, qm=qm, tau=tau, yhat=yhat, metrics=m, pooled_auprc=ap,
                y_val=cv["y"].astype(np.int64), base_val=cv["pred_s42"].astype(np.int64))


def per_class_table(y, yhat):
    """E4 逐类 IoU_OF 分解：返回 19 类的 support/IoU 及分解量。"""
    y = y.astype(np.int64)
    cm = S.C.miou_of_cm(y, yhat)
    r = S.C.miou_of_from_cm(cm)
    tp, den = r["tp"], r["tp"] + r["fn"] + r["fi"] + r["fp_valid"] + r["fp_invalid"]
    iou = np.divide(tp, den, out=np.zeros_like(tp), where=den > 0)
    support = np.array([int((y == c).sum()) for c in range(1, 20)], dtype=np.int64)
    return dict(iou=iou, support=support, fi=r["fi"], fp_invalid=r["fp_invalid"],
                tp=tp, denom=den)
