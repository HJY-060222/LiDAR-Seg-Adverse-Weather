# -*- coding: utf-8 -*-
"""建议 2（导师意见）：标准 coverage–risk 曲线 + fixed-coverage 风险表（零训练，纯 CPU）。

对应最终综合方案「建议 2」第 2 项与 Gate C：
  - 给出标准选择性预测曲线（Figure 6 的自定义 operating plot 不能替代）。
  - 横轴 x = valid-point coverage = retained valid / all valid；
  - 纵轴 y = selective risk = retained valid 中语义错分比例（pred_s42 != y 的比例）。
  - 对比 6 个分数：learned q、MSP、entropy、MaxLogit、energy、density proxy。
  - 同一语义底图 pred_s42（seed-42 argmax，与 Figure 6 / Table 3 / Table 9 一致），
    同一 valid-point population（y in 1..19，共 5,331,015 点）。
  - invalid（label 20）与 ignore（label 0）**不进入** coverage 与 selective-risk 分母；
    invalid hallucination 仍由 mIoU_OF 与 Figure 6(a) 处理，二者不得混称。
  - no-rejection 点标在 coverage = 1 处（此时 selective risk = 全体 valid 点错分率）。
  - fixed-coverage（95% / 90% / 80%）风险表 + 74 序列块 bootstrap 95% CI
    （seed=20261215, 10000 次；序列级预聚合实现，精确且无需逐点重排序）；
    并给出 learned − score 的配对序列块 CI（同一组重采样序列）。
  - AUARC 明确定义：coverage ∈ [0.80, 1.00] 上风险曲线的梯形积分均值（越小越好），
    统一 coverage 网格线性插值；不做逐点独立 bootstrap 作为序列泛化 CI。

口径纪律（与 s1_1_matched_budget.py / s26_common.py 完全一致）：
  - 全部 npz 分数已是 "分数越大越该拒" 的 risk 方向，保留分数最小的 c 比例 valid 点；
    不对 MSP 取反，也不去掉 MaxLogit/Energy 的负号。
  - coverage–risk 曲线是描述性 operating characteristic（如 ROC），扫描所有阈值，
    不用于选择部署阈值；部署阈值仍只在 validation 冻结（τ=0.60 / T1 τ=0.40）。
  - 阈值由全体 test valid 点按目标 coverage 描述性确定，评估时固定；
    bootstrap 重采样 74 序列块重算风险的分子/分母，衡量序列块抽样不确定性。
  - 独立产物目录，不覆盖任何既有 run / 结果 JSON；阴性/CI 跨零如实报告。

用法：
  python s2_2b_coverage_risk.py
  python s2_2b_coverage_risk.py --points <同构逐点缓存.npz> --out-name <输出.json>
"""
import os
import csv
import argparse
import numpy as np
import s26_common as X

RULES = [
    "建议2 coverage-risk: valid-point population (y in 1..19), same semantic base pred_s42",
    "x=retained valid / all valid; y=misclassification rate among retained valid (pred_s42 != y)",
    "invalid(20)/ignore(0) NOT in coverage or selective-risk denominator; invalid hallucination stays in mIoU_OF/Fig6(a)",
    "6 scores risk direction (larger=reject): learned q, MSP, entropy, MaxLogit, energy, density; 3-seed avg",
    "no-rejection point at coverage=1; curve is descriptive operating characteristic, no test threshold selection",
    "fixed-coverage 95/90/80 table + 74-seq-block bootstrap CI (seed 20261215, 10000) + paired learned-score CI",
    "AUARC = trapezoidal mean of selective risk over coverage in [0.80,1.00] via linear interp (lower better)",
    "sequence-block bootstrap only (no pointwise independent bootstrap); anchor assertions on 74/5315015/1569428",
]

SCORES = ("msp", "entropy", "maxlogit", "energy", "density")
ALL_SCORES = ("learned",) + SCORES
FIXED_COV = (0.95, 0.90, 0.80)
COV_GRID = np.round(np.arange(0.05, 1.0001, 0.01), 2)  # 0.05..1.00
AUARC_COV_LO = 0.80
N_BOOT = 10000


def risk_prefix(order, mis):
    """按分数升序 order 的累计错分率：返回 (coverage_grid, risk_grid)。
    coverage_k = k / N_valid, risk_k = cumsum(mis[order[:k]]) / k。
    """
    n = len(order)
    cs = np.cumsum(mis[order], dtype=np.float64)
    ks = np.round(COV_GRID * n).astype(np.int64)
    ks = np.clip(ks, 1, n)
    cov = ks / float(n)
    risk = cs[ks - 1] / ks
    return cov, risk


def auarc(cov, risk, lo=AUARC_COV_LO):
    """coverage ∈ [lo, 1.0] 上风险曲线梯形积分均值（越小越好）。"""
    grid = np.linspace(lo, 1.0, 41)
    # cov 已按 ks 升序（0.05..1.00），np.interp 要求 xp 单调递增，直接传入
    r = np.interp(grid, cov, risk)
    return float(np.trapezoid(r, grid) / (1.0 - lo))


def seq_aggregated_risk(inv_seq, n_seq, retained_mask, mis):
    """在全体点上按序列预聚合 retained valid 的风险分子与分母（可加，供序列块 bootstrap）。"""
    w = retained_mask.astype(np.float64)
    rw = w * (mis.astype(np.float64))
    R = np.bincount(inv_seq, weights=rw, minlength=n_seq)
    A = np.bincount(inv_seq, weights=w, minlength=n_seq)
    return R, A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default=None, help="同构逐点缓存 npz；默认 ce_points_test.npz")
    ap.add_argument("--out-name", default="s2_2b_coverage_risk.json")
    ap.add_argument("--model-tag", default="LiteUNet-B-mask-CE")
    a = ap.parse_args()

    sha, prereg = X.freeze("s2_2b_coverage_risk_" + a.model_tag, RULES)
    d = X.load_cache("test", a.points)
    need = ["y", "seq", "pred_s42"] + ["q_s%d" % s for s in X.SEEDS] \
           + ["%s_s%d" % (k, s) for k in SCORES for s in X.SEEDS]
    X.require_cache_keys(d, need, "S2-2b")

    y = d["y"].astype(np.int64)
    seq = d["seq"].astype(np.int64)
    base = d["pred_s42"].astype(np.int64)
    n_points = len(y)
    useqs, inv_seq = np.unique(seq, return_inverse=True)
    n_seq = len(useqs)

    # 锚点断言：防止读错缓存或点序错位
    assert n_seq == 74, "序列数应为 74，实际 %d" % n_seq
    assert n_points == 6900443, "测试点数应为 6900443，实际 %d" % n_points
    assert int((y == 20).sum()) == 1569428, "invalid 点数应为 1569428"

    valid = (y >= 1) & (y <= 19)
    n_valid = int(valid.sum())
    assert n_valid == 5331015, "valid 点数应为 5331015，实际 %d" % n_valid
    mis = (base != y)  # 语义错分指示（全体点；仅在 valid 上取用）
    valid_idx = np.flatnonzero(valid)
    mis_valid = mis[valid_idx]

    # 6 个分数（三 seed 平均，risk 方向：越大越该拒）
    scores = {"learned": X.qmean(d, "q")}
    for nm in SCORES:
        scores[nm] = X.qmean(d, nm)

    rng = np.random.default_rng(X.BOOT_SEED)
    boot = rng.integers(0, n_seq, size=(N_BOOT, n_seq))

    curve = {}
    for nm in ALL_SCORES:
        s = scores[nm]
        s_valid = s[valid_idx]
        order = np.argsort(s_valid, kind="stable")
        cov, risk = risk_prefix(order, mis_valid)
        curve[nm] = dict(coverage=cov.tolist(), selective_risk=risk.tolist(),
                         auarc_080_100=auarc(cov, risk),
                         no_rejection_risk=float(risk[-1]))

    # no-rejection 自洽校验：所有分数 coverage=1 时应相同（全体 valid 点错分率）
    nr_set = {round(curve[nm]["no_rejection_risk"], 12) for nm in ALL_SCORES}
    assert len(nr_set) == 1, "no-rejection risk 跨分数不一致: %s" % nr_set

    # fixed-coverage 表 + 序列块 bootstrap CI + 配对差 CI
    fixed = {nm: {} for nm in ALL_SCORES}
    for nm in ALL_SCORES:
        s_valid = scores[nm][valid_idx]
        order = np.argsort(s_valid, kind="stable")
        s_sorted = s_valid[order]
        n = n_valid
        for c in FIXED_COV:
            k = int(round(c * n))
            tau = float(s_sorted[k - 1])
            retained = np.zeros(n_points, dtype=bool)
            retained[valid_idx[order[:k]]] = True
            R, A = seq_aggregated_risk(inv_seq, n_seq, retained, mis)
            risk_pt = float(R.sum() / A.sum())
            Rb = R[boot].sum(1)
            Ab = A[boot].sum(1)
            risk_b = Rb / Ab
            ci = [float(np.quantile(risk_b, 0.025)), float(np.quantile(risk_b, 0.975))]
            fixed[nm]["%.2f" % c] = dict(
                target_coverage=c, actual_coverage=float(A.sum() / n_valid),
                threshold=tau, n_retained_valid=int(A.sum()),
                selective_risk=risk_pt, ci95=ci, _R=R, _A=A)

    # learned − score 配对序列块 CI（同一组重采样序列）
    paired = {nm: {} for nm in SCORES}
    for nm in SCORES:
        for ck in ("%.2f" % c for c in FIXED_COV):
            L = fixed["learned"][ck]
            S = fixed[nm][ck]
            lb = L["_R"][boot].sum(1) / L["_A"][boot].sum(1)
            sb = S["_R"][boot].sum(1) / S["_A"][boot].sum(1)
            diff = lb - sb
            paired[nm][ck] = dict(
                learned_minus_score=L["selective_risk"] - S["selective_risk"],
                ci95=[float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))],
                significant_negative=bool(np.quantile(diff, 0.975) < 0.0))

    # 清理内部数组后落盘
    for nm in ALL_SCORES:
        for ck in fixed[nm]:
            fixed[nm][ck].pop("_R", None)
            fixed[nm][ck].pop("_A", None)

    fixed_rows = []
    for c in FIXED_COV:
        ck = "%.2f" % c
        for nm in ALL_SCORES:
            r = fixed[nm][ck]
            p = None if nm == "learned" else paired[nm][ck]
            fixed_rows.append(dict(
                coverage=c, score=nm, threshold=r["threshold"],
                n_retained_valid=r["n_retained_valid"],
                selective_risk=r["selective_risk"], ci_lo=r["ci95"][0], ci_hi=r["ci95"][1],
                learned_minus_score=None if p is None else p["learned_minus_score"],
                learned_minus_score_ci_lo=None if p is None else p["ci95"][0],
                learned_minus_score_ci_hi=None if p is None else p["ci95"][1]))

    obj = dict(
        experiment="s2_2b_coverage_risk", model_tag=a.model_tag, prereg_sha=sha,
        points_source=os.path.basename(a.points or X.cache_path("test")),
        semantic_base="pred_s42", population="valid only (y in 1..19)",
        invalid_excluded_from_denominator=True,
        n_points=n_points, n_seq=n_seq, n_valid=n_valid, n_invalid=int((y == 20).sum()),
        n_boot=N_BOOT, boot_seed=X.BOOT_SEED,
        no_rejection_risk=curve["learned"]["no_rejection_risk"],
        auarc_definition="trapezoidal mean of selective risk over coverage in [0.80,1.00], linear interp on 41-point grid, lower is better",
        curve=curve, fixed_coverage=fixed, paired_learned_minus_score=paired,
        fixed_rows=fixed_rows, rules=RULES)
    p_json = X.jdump(a.out_name, obj)
    print("saved:", p_json)

    # CSV（便于论文制表）
    csv_path = os.path.join(X.OUT, a.out_name.replace(".json", "_fixed_table.csv"))
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        cols = ["coverage", "score", "threshold", "n_retained_valid", "selective_risk",
                "ci_lo", "ci_hi", "learned_minus_score",
                "learned_minus_score_ci_lo", "learned_minus_score_ci_hi"]
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for row in fixed_rows:
            wr.writerow({k: ("" if row[k] is None else ("%.6f" % row[k] if isinstance(row[k], float) else row[k]))
                         for k in cols})
    print("saved:", csv_path)

    # 绘图：标准 coverage–risk 曲线（13.86 cm 版心宽度，与论文新图一致）
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        avail = {ft.name for ft in font_manager.fontManager.ttflist}
        font = "Palatino Linotype" if "Palatino Linotype" in avail else "DejaVu Serif"
        plt.rcParams.update({"font.family": font, "font.size": 8.5,
                             "axes.labelsize": 9.0, "xtick.labelsize": 8.0,
                             "ytick.labelsize": 8.0, "legend.fontsize": 7.4,
                             "axes.linewidth": 0.7, "svg.fonttype": "path", "pdf.fonttype": 42})
        cols = {"learned": ("#D55E00", 1.9, "-"), "msp": ("#0072B2", 1.15, "--"),
                "entropy": ("#009E73", 1.15, "-."), "maxlogit": ("#CC79A7", 1.15, ":"),
                "energy": ("#7A5195", 1.15, (0, (4, 2))), "density": ("#888888", 1.15, "-")}
        labels = {"learned": "Learned q", "msp": "MSP", "entropy": "Entropy",
                  "maxlogit": "MaxLogit", "energy": "Energy", "density": "Density proxy"}
        fig, ax = plt.subplots(figsize=(13.86 / 2.54, 9.2 / 2.54))
        for nm in ("learned",) + SCORES:
            c = np.asarray(curve[nm]["coverage"])
            r = np.asarray(curve[nm]["selective_risk"])
            col, lw, ls = cols[nm]
            ax.plot(c, r, color=col, lw=lw, ls=ls, label=labels[nm], zorder=4 if nm == "learned" else 2)
        # fixed-coverage 竖线与 learned 误差棒
        for cv in FIXED_COV:
            ax.axvline(cv, color="#BBBBBB", lw=0.6, ls=":", zorder=1)
            ck = "%.2f" % cv
            L = fixed["learned"][ck]
            ax.errorbar(cv, L["selective_risk"], yerr=[[L["selective_risk"] - L["ci95"][0]],
                                                        [L["ci95"][1] - L["selective_risk"]]],
                        fmt="o", color="#D55E00", ms=3.2, elinewidth=0.8, capsize=2, zorder=5)
        ax.set_xlim(0.0, 1.01)
        # 全范围 x 轴（0..1），避免截轴被质疑；y 轴按全曲线范围留边
        all_r = [v for nm in ALL_SCORES for v in curve[nm]["selective_risk"]]
        ylo = max(0.0, min(all_r) - 0.015)
        yhi = max(all_r) + 0.025
        ax.set_ylim(ylo, yhi)
        ax.set_xlabel("Valid-point coverage (retained valid / all valid)")
        ax.set_ylabel("Selective risk (misclassification among retained valid points)")
        ax.grid(True, alpha=0.22, lw=0.5, color="#666666")
        ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD",
                  framealpha=0.94, ncol=2, borderpad=0.4, labelspacing=0.3, handlelength=2.2)
        fig.tight_layout(pad=0.45)
        base_png = os.path.join(X.OUT, "s2_2b_coverage_risk_600dpi.png")
        fig.savefig(base_png, dpi=600, bbox_inches="tight", facecolor="white")
        fig.savefig(os.path.join(X.OUT, "s2_2b_coverage_risk.pdf"), bbox_inches="tight", facecolor="white")
        fig.savefig(os.path.join(X.OUT, "s2_2b_coverage_risk.svg"), bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print("saved:", base_png)
    except ImportError:
        print("  警告：matplotlib 不可用，仅输出 JSON/CSV")

    print("=== 摘要 ===")
    print("no-rejection selective risk = %.6f" % obj["no_rejection_risk"])
    for nm in ALL_SCORES:
        print("  %-8s AUARC[0.8,1]=%.6f" % (nm, curve[nm]["auarc_080_100"]))
    for ck in ("%.2f" % c for c in FIXED_COV):
        print("  coverage=%s: learned risk=%.6f %s | MSP risk=%.6f %s"
              % (ck, fixed["learned"][ck]["selective_risk"], fixed["learned"][ck]["ci95"],
                 fixed["msp"][ck]["selective_risk"], fixed["msp"][ck]["ci95"]))


if __name__ == "__main__":
    main()
