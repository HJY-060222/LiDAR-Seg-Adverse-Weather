# -*- coding: utf-8 -*-
"""S1-3 概率校准诊断（新增杠杆 2；零训练，CPU 秒级）。

动机：原稿 Limitations 写"未建立概率校准"，审稿人易质疑 q=softmax(dec)[1] 是否校准。
本脚本按 Guo et al. (ICML 2017) 的标准做法做 temperature scaling 诊断：
  1. 温度 T 只在验证集上最小化二分类 CE 拟合（输入 q=softmax(dec)[1] 的 logit，
     目标 invalid=1 / valid=0，掩码 keep=valid|invalid）；绝不在测试集重拟合 T。
  2. 测试集只应用一次 q_cal = sigmoid(logit(q)/T_test)，报告校准前后 ECE(15 等频 bin)
     与 Brier score，并输出 reliability diagram 数据（Figure S2）。
  3. 单调不变性检查：温度缩放是严格单调变换，在"相同拒点预算"下 top-N 排序完全不变；
     说明校准诊断用于解释绝对阈值跨域漂移，而非改变排序结论。

诚信纪律：先冻结规则再统计；T 只在 val 拟合；测试集零调参；阴性如实报。
若 V 缓存缺失 q_s* 或 y，则拒绝执行并提示。
"""
import os
import argparse
import numpy as np
import s26_common as X

RULES = [
    "S1-3 校准诊断: 温度 T 只在 validation 拟合(最小化二分类 CE, scipy minimize_scalar bounded [0.05,20])",
    "测试集只应用一次 q_cal=sigmoid(logit(q)/T), 绝不在 test 重拟合 T",
    "报告校准前后 ECE(15 等频 bin) 与 Brier score; 输出 reliability diagram 数据(Figure S2)",
    "单调不变性: 温度缩放为严格单调变换, 同拒点预算下 top-N 排序不变; 校准解释绝对阈值漂移而非改排序",
    "阴性/CI 跨零如实报; 引用 Guo et al. ICML 2017 需先核实真实出处与 DOI",
]
N_BINS = 15


def logit(p, eps=1e-7):
    p = np.clip(np.asarray(p, float), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def bce(y01, p, eps=1e-7):
    p = np.clip(np.asarray(p, float), eps, 1.0 - eps)
    return float(-np.mean(y01 * np.log(p) + (1.0 - y01) * np.log(1.0 - p)))


def fit_T(y01, q):
    """在给定集合上最小化二分类 CE 拟合温度 T。"""
    from scipy.optimize import minimize_scalar
    z = logit(q)
    res = minimize_scalar(lambda T: bce(y01, sigmoid(z / T)), bounds=(0.05, 20.0), method="bounded")
    return float(res.x), float(res.fun)


def ece_reliability(y01, p, n_bins=N_BINS):
    """等频 bin 的 ECE 与 reliability 曲线数据。"""
    y01 = np.asarray(y01, dtype=float)
    p = np.asarray(p, float)
    order = np.argsort(p, kind="mergesort")
    ps, ys = p[order], y01[order]
    edges = np.quantile(ps, np.linspace(0, 1, n_bins + 1))
    edges = np.unique(edges)
    acc, conf, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (ps >= lo) & (ps <= hi if hi == edges[-1] else ps < hi)
        if m.sum() == 0:
            continue
        counts.append(int(m.sum()))
        conf.append(float(ps[m].mean()))
        acc.append(float(ys[m].mean()))
    counts = np.asarray(counts, float)
    ece = float(np.sum(counts / counts.sum() * np.abs(np.asarray(acc) - np.asarray(conf))))
    return ece, dict(bin_conf=conf, bin_acc=acc, bin_count=counts.tolist())


def brier(y01, p):
    return float(np.mean((np.asarray(p, float) - np.asarray(y01, float)) ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-points", default=None, help="验证集逐点缓存；默认 ce_points_val.npz")
    ap.add_argument("--test-points", default=None, help="测试集逐点缓存；默认 ce_points_test.npz")
    ap.add_argument("--out-name", default="s1_3_calibration_diag.json")
    ap.add_argument("--model-tag", default="LiteUNet-B-mask-CE")
    a = ap.parse_args()

    sha, _ = X.freeze("s1_3_calibration_" + a.model_tag, RULES)
    dv = X.load_cache("val", a.val_points)
    dt = X.load_cache("test", a.test_points)
    for nm, d in (("val", dv), ("test", dt)):
        X.require_cache_keys(d, ["y"] + ["q_s%d" % s for s in X.SEEDS], "S1-3:" + nm)

    qv, qt = X.qmean(dv, "q"), X.qmean(dt, "q")
    yv, yt = dv["y"].astype(np.int64), dt["y"].astype(np.int64)
    # keep = valid(1..19) | invalid(20)
    mv = (yv >= 1) & (yv <= 20)
    mt = (yt >= 1) & (yt <= 20)
    yv01, yt01 = (yv[mv] == 20).astype(int), (yt[mt] == 20).astype(int)
    qv_k, qt_k = qv[mv], qt[mt]

    # T 只在 val 拟合
    T_val, val_ce_before = fit_T(yv01, qv_k)
    qv_cal = sigmoid(logit(qv_k) / T_val)
    val_ce_after = bce(yv01, qv_cal)
    val_ece_before, val_rel_before = ece_reliability(yv01, qv_k)
    val_ece_after, val_rel_after = ece_reliability(yv01, qv_cal)

    # test 只应用一次
    qt_cal = sigmoid(logit(qt_k) / T_val)
    test_ece_before, test_rel_before = ece_reliability(yt01, qt_k)
    test_ece_after, test_rel_after = ece_reliability(yt01, qt_cal)

    # 单调不变性：同预算下 top-N 拒点集合一致
    N = int(round(0.1204 * len(qt_k)))
    top_raw = set(np.argpartition(-qt_k, N)[:N].tolist())
    top_cal = set(np.argpartition(-qt_cal, N)[:N].tolist())
    obj = dict(experiment="s1_3_calibration_diag", model_tag=a.model_tag, prereg_sha=sha,
               val_source=os.path.basename(a.val_points or X.cache_path("val")),
               test_source=os.path.basename(a.test_points or X.cache_path("test")),
               T_fitted_on_val=T_val,
               val=dict(ce_before=val_ce_before, ce_after=val_ce_after,
                        ece_before=val_ece_before, ece_after=val_ece_after,
                        brier_before=brier(yv01, qv_k), brier_after=brier(yv01, qv_cal),
                        reliability_before=val_rel_before, reliability_after=val_rel_after),
               test=dict(ece_before=test_ece_before, ece_after=test_ece_after,
                         brier_before=brier(yt01, qt_k), brier_after=brier(yt01, qt_cal),
                         reliability_before=test_rel_before, reliability_after=test_rel_after),
               monotonic_invariance=dict(budget_frac=0.1204, n_rej=N,
                                         identical_topN=(top_raw == top_cal),
                                         note="严格单调变换不改同预算 top-N 排序; 校准仅解释绝对阈值跨域漂移"),
               boundary="温度 T 仅 val 拟合, test 零调参; calibration 为诊断而非新贡献")
    p = X.jdump(a.out_name, obj)
    print("S1-3 完成 ->", p)
    print("  T_val=%.4f | val ECE %.4f -> %.4f | test ECE %.4f -> %.4f | topN 不变=%s"
          % (T_val, val_ece_before, val_ece_after, test_ece_before, test_ece_after,
             obj["monotonic_invariance"]["identical_topN"]))


if __name__ == "__main__":
    main()
