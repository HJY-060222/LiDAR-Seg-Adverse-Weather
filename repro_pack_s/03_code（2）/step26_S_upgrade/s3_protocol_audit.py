# -*- coding: utf-8 -*-
"""建议 3（导师意见）：评估协议扎实化——四个必问/敏感问题的统一审计（零训练，纯 CPU）。

对应最终综合方案「建议 3」3.1–3.4 与 Gate B/C，逐项闭环：
  3.1 τ=0.60 非测试最优：
      - 完整 validation threshold grid（pooled mIoU_OF，LiteUNet B-joint q + pred_s42）；
      - test 完整 operating curve（描述性，绝不作阈值选择）；
      - τ=0.5 与 τ=0.6 的配对 74 序列块 bootstrap 闭环差与 CI（直接估计两工作点之差，
        不用"CI 宽度"代替阈值差异的显著性检验）。
  3.2 C-frozen 反超的公平性：
      - 系统级（原生底图）观察：B-joint q@0.60 on pred_s42 vs C-frozen cosine q@0.50 on sem_pred_s42；
      - 同语义底图配对（在 pred_s42 与 sem_pred_s42 两个底图上分别施加 B-joint q 与 C-frozen q），
        给出 C-frozen − B-joint 的 pooled 74 序列块配对差与 CI；
      - 明确区分"系统级比较"与"同底图因果对比"，任何"解耦优于联合"的普遍结论须以同底图为准。
  3.3 74 与 69 序列口径统一：
      - 预先固定 zero-union class 规则（分母为 0 的类 IoU 记 0，计入 19 类均值，
        与官方 d3e_common.C.miou_of_from_cm 完全一致，误差 <1e-12）；
      - 对 74 序列逐一生成 20×20 CM，记录 19 类 union denominator、zero-union 类别数、invalid 点数；
      - 按同一规则重算 74 序列 mIoU_OF 与 paired difference；
      - 分开报告 pooled 74-block bootstrap、sequence-macro 74-block bootstrap、
        69 序列（invalid-positive）条件分析。
  3.4 校准可靠性图（reliability diagram）：
      - LiteUNet 与 T1 两个主干，15 等频 bin，before/after 温度缩放，validation 与 test 分开；
      - 每 bin 报告样本数、mean confidence、empirical frequency；ECE 与 Brier；
      - T 只在 validation 拟合，test 图仅诊断、不参与温度或阈值拟合。

口径纪律（与 s1_1 / s1_3 / s26_common 完全一致）：
  - 全部分数已是 "分数越大越该拒" 的 risk 方向；gate = score >= tau。
  - 唯一指标来源：官方 d3e_common.C.miou_of_cm / miou_of_from_cm；不另造指标。
  - bootstrap：74 序列块，seed=20261215，10000 次，由未四舍五入值计算。
  - 独立产物目录，不覆盖任何既有 run / 结果 JSON；阴性/CI 跨零如实报告。

用法：
  python s3_protocol_audit.py
"""
import os
import csv
import argparse
import numpy as np
import s26_common as X
from s1_3_calibration_diag import fit_T, ece_reliability, brier, logit, sigmoid

RULES = [
    "建议3 评估协议审计: 3.1 完整 val/test threshold grid + tau0.5 vs 0.6 配对 74-block 差(不用CI宽度代替检验)",
    "3.2 C-frozen 系统级(原生底图) vs 同语义底图配对; 同底图结果为因果对比基准, 不越界声称解耦普遍优于联合",
    "3.3 74/69 统一: 预先固定 zero-union 类 IoU=0 计入19类均值(与官方 miou_of_from_cm 一致); 逐序列 20x20 CM",
    "3.3 分开报告 pooled 74-block / sequence-macro 74-block / 69(invalid-positive) 条件分析",
    "3.4 reliability diagram: 15 等频 bin, before/after 温度缩放, val/test 分开, T 只在 val 拟合, test 仅诊断",
    "唯一指标来源 d3e_common.C; bootstrap 74 序列块 seed=20261215 10000; 阴性/CI 跨零如实报",
]

N_BOOT = 10000
N_BINS = 15
FINE_GRID = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99]


def official_miou(y, base, gate):
    """官方口径 mIoU_OF：yhat = 20 if gate else base，20x20 CM。"""
    cc = X.C()
    yhat = np.where(gate, 20, base).astype(np.int64)
    return float(cc.miou_of_from_cm(cc.miou_of_cm(y, yhat))["miou_of"])


def per_seq_cms(inv_seq, n_seq, y, base, gate):
    """逐序列 20x20 CM（y/base/gate 已在 M=valid|invalid 子集上）。"""
    ok = (y >= 1) & (y <= 20)
    yhat = np.where(gate, 20, base).astype(np.int64)
    C0 = np.bincount(inv_seq[ok] * 441 + (y[ok] * 21 + base[ok]),
                     minlength=n_seq * 441).reshape(n_seq, 21, 21)
    C1 = np.bincount(inv_seq[ok] * 441 + (y[ok] * 21 + yhat[ok]),
                     minlength=n_seq * 441).reshape(n_seq, 21, 21)
    return C0, C1


def miou_batch(C):
    """逐(批次)混淆矩阵 → mIoU_OF 数组（19 类均值，0 分母记 0，与官方一致）。"""
    tp = np.diagonal(C, axis1=1, axis2=2)[:, 1:20].astype(float)
    fi = C[:, 1:20, 20].astype(float)
    fn = C[:, 1:20, 1:20].sum(axis=2) - tp
    fpc = C[:, 1:20, 1:20].sum(axis=1) - tp
    fp_inv = C[:, 20, 1:20].astype(float)
    den = tp + fn + fi + fpc + fp_inv
    return np.where(den > 0, tp / np.where(den > 0, den, 1.0), 0.0).mean(axis=1)


def cm_stats(C, seq_gate):
    """逐序列 CM (n_seq,21,21) → pooled mIoU_OF 点估计与 74 序列块 bootstrap CI。"""
    pt = float(miou_batch(C.sum(0, keepdims=True))[0])
    b = miou_batch(C[seq_gate].sum(1))
    return pt, [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-prefix", default="s3_protocol_audit")
    a = ap.parse_args()

    sha, prereg = X.freeze("s3_protocol_audit", RULES)
    dv = X.load_cache("val")
    dt = X.load_cache("test")
    X.require_cache_keys(dv, ["y", "pred_s42"] + ["q_s%d" % s for s in X.SEEDS], "S3-val")
    X.require_cache_keys(dt, ["y", "seq", "pred_s42", "sem_pred_s42"]
                         + ["q_s%d" % s for s in X.SEEDS], "S3-test")
    cf = np.load(os.path.join(X.OUT, "s2_cfrozen_cosine_test_scores.npz"))
    X.require_cache_keys(cf, ["y", "seq"] + ["qC_s%d" % s for s in X.SEEDS], "S3-cfrozen-cosine")

    yv = dv["y"].astype(np.int64); mv = (yv >= 1) & (yv <= 20)
    yt = dt["y"].astype(np.int64); mt = (yt >= 1) & (yt <= 20)
    seq = dt["seq"].astype(np.int64)
    useqs, inv_seq_all = np.unique(seq, return_inverse=True)
    n_seq = len(useqs)
    assert n_seq == 74 and len(yt) == 6900443 and int((yt == 20).sum()) == 1569428
    assert int((yt[mt] >= 1).sum()) - int((yt[mt] == 20).sum()) == 5331015

    qv = X.qmean(dv, "q")[mv]
    bv = dv["pred_s42"][mv].astype(np.int64)
    qt = X.qmean(dt, "q")[mt]
    qC = X.qmean(cf, "qC")[mt]
    bt = dt["pred_s42"][mt].astype(np.int64)
    sembt = dt["sem_pred_s42"][mt].astype(np.int64)
    yv_m, yt_m = yv[mv], yt[mt]
    inv_seq = inv_seq_all[mt]
    assert np.array_equal(cf["y"], dt["y"]) and np.array_equal(cf["seq"], dt["seq"])

    rng = np.random.default_rng(X.BOOT_SEED)
    boot = rng.integers(0, n_seq, size=(N_BOOT, n_seq))

    # ---------------- 3.1 validation / test threshold grid + tau 0.5 vs 0.6 ----------------
    val_grid = {str(t): official_miou(yv_m, bv, qv >= t) for t in FINE_GRID}
    tau_val = max(FINE_GRID, key=lambda t: (val_grid[str(t)], t))
    assert tau_val == 0.60, "validation 冻结阈值应为 0.60，实际 %s" % tau_val
    test_grid = {}
    for t in FINE_GRID:
        C0, C1 = per_seq_cms(inv_seq, n_seq, yt_m, bt, qt >= t)
        pt, ci = cm_stats(C1, boot)
        test_grid[str(t)] = dict(miou_of=pt, ci95_vs_no_reject=None)  # 下面统一算 vs no-reject
    C0_ref, _ = per_seq_cms(inv_seq, n_seq, yt_m, bt, np.zeros(len(yt_m), bool))
    m0_pool = miou_batch(C0_ref[boot].sum(1))
    for t in FINE_GRID:
        _, C1 = per_seq_cms(inv_seq, n_seq, yt_m, bt, qt >= t)
        L_pool = miou_batch(C1[boot].sum(1))
        d = L_pool - m0_pool
        test_grid[str(t)]["delta_vs_no_reject"] = [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]
    # tau=0.5 vs 0.6 直接配对差（两个工作点，非显著性检验替代）
    _, C_05 = per_seq_cms(inv_seq, n_seq, yt_m, bt, qt >= 0.5)
    _, C_06 = per_seq_cms(inv_seq, n_seq, yt_m, bt, qt >= 0.6)
    d_0506 = miou_batch(C_05[boot].sum(1)) - miou_batch(C_06[boot].sum(1))
    tau0506 = dict(point=float(miou_batch(C_05.sum(0, keepdims=True))[0] - miou_batch(C_06.sum(0, keepdims=True))[0]),
                   ci95=[float(np.quantile(d_0506, 0.025)), float(np.quantile(d_0506, 0.975))],
                   note="direct paired operating-point difference; not a substitute for significance testing of threshold choice")
    assert abs(test_grid["0.5"]["miou_of"] - 0.148598) < 1e-5
    assert abs(test_grid["0.6"]["miou_of"] - 0.148291) < 1e-5

    # ---------------- 3.2 C-frozen 系统级 vs 同语义底图配对 ----------------
    gB = qt >= 0.60
    gC = qC >= 0.50
    C0_pred, CB_pred = per_seq_cms(inv_seq, n_seq, yt_m, bt, gB)
    _, CC_pred = per_seq_cms(inv_seq, n_seq, yt_m, bt, gC)
    C0_sem, CB_sem = per_seq_cms(inv_seq, n_seq, yt_m, sembt, gB)
    _, CC_sem = per_seq_cms(inv_seq, n_seq, yt_m, sembt, gC)

    def paired_gate_diff(CX, CY):
        """CY − CX 的 pooled 74-block bootstrap 配对差。"""
        pt = float(miou_batch(CY.sum(0, keepdims=True))[0] - miou_batch(CX.sum(0, keepdims=True))[0])
        d = miou_batch(CY[boot].sum(1)) - miou_batch(CX[boot].sum(1))
        return dict(point=pt, ci95=[float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))])

    native_B = cm_stats(CB_pred, boot)
    native_C = cm_stats(CC_sem, boot)
    assert abs(native_B[0] - 0.148291) < 1e-5 and abs(native_C[0] - 0.151596) < 1e-5
    samebase = {
        "pred_s42": dict(B_joint=cm_stats(CB_pred, boot), C_frozen=cm_stats(CC_pred, boot),
                         C_minus_B=paired_gate_diff(CB_pred, CC_pred)),
        "sem_pred_s42": dict(B_joint=cm_stats(CB_sem, boot), C_frozen=cm_stats(CC_sem, boot),
                             C_minus_B=paired_gate_diff(CB_sem, CC_sem)),
    }
    system_level_C_minus_B = native_C[0] - native_B[0]

    # ---------------- 3.3 74/69 序列口径统一 ----------------
    has_inv = np.array([bool((yt_m[inv_seq == i] == 20).any()) for i in range(n_seq)])
    assert int(has_inv.sum()) == 69
    m0s = miou_batch(C0_pred)
    m1s = miou_batch(CB_pred)
    dseq = m1s - m0s
    # 逐序列 19 类 union denominator 与 zero-union 类别数（no-reject CM）
    tp = np.diagonal(C0_pred, axis1=1, axis2=2)[:, 1:20].astype(float)
    fi = C0_pred[:, 1:20, 20].astype(float)
    fn = C0_pred[:, 1:20, 1:20].sum(axis=2) - tp
    fpc = C0_pred[:, 1:20, 1:20].sum(axis=1) - tp
    fp_inv = C0_pred[:, 20, 1:20].astype(float)
    union = tp + fn + fi + fpc + fp_inv
    zero_union_n = (union <= 0).sum(axis=1)
    seq_rows = []
    for i in range(n_seq):
        seq_rows.append(dict(seq=int(useqs[i]), n_points=int((inv_seq == i).sum()),
                             n_invalid=int((yt_m[inv_seq == i] == 20).sum()),
                             zero_union_classes=int(zero_union_n[i]),
                             mIoU_OF_no_reject=float(m0s[i]), mIoU_OF_gated=float(m1s[i]),
                             paired_diff=float(dseq[i])))
    assert all(np.isfinite(m0s)) and all(np.isfinite(m1s)), "74 序列 mIoU_OF 应全部有限"
    # 三种 estimand
    pooled_74_diff = dict(point=float(miou_batch(CB_pred.sum(0, keepdims=True))[0] - miou_batch(C0_pred.sum(0, keepdims=True))[0]),
                          ci95=[float(np.quantile(miou_batch(CB_pred[boot].sum(1)) - m0_pool, 0.025)),
                                float(np.quantile(miou_batch(CB_pred[boot].sum(1)) - m0_pool, 0.975))])
    seq_macro_74 = dict(mean=float(dseq.mean()), ci95=X.seq_boot_paired(dseq), n_seq=74,
                        n_positive=int((dseq > 0).sum()))
    seq_macro_69 = dict(mean=float(dseq[has_inv].mean()), ci95=X.seq_boot_paired(dseq[has_inv]),
                        n_seq=69, n_positive=int((dseq[has_inv] > 0).sum()),
                        label="conditional on invalid-positive sequences")
    assert abs(pooled_74_diff["ci95"][0] - 0.003820) < 1e-5
    assert abs(pooled_74_diff["ci95"][1] - 0.007899) < 1e-5

    # ---------------- 3.4 reliability diagram ----------------
    def rel_diag(dv_, dt_, tag):
        qv_ = X.qmean(dv_, "q"); qt_ = X.qmean(dt_, "q")
        yv_ = dv_["y"].astype(np.int64); yt_ = dt_["y"].astype(np.int64)
        mv_ = (yv_ >= 1) & (yv_ <= 20); mt_ = (yt_ >= 1) & (yt_ <= 20)
        yv01 = (yv_[mv_] == 20).astype(int); yt01 = (yt_[mt_] == 20).astype(int)
        qv_k, qt_k = qv_[mv_], qt_[mt_]
        T_val, _ = fit_T(yv01, qv_k)
        qv_cal = sigmoid(logit(qv_k) / T_val)
        qt_cal = sigmoid(logit(qt_k) / T_val)
        def pack(y01, p):
            ece, rel = ece_reliability(y01, p, N_BINS)
            rel["ece"] = ece; rel["brier"] = brier(y01, p)
            return rel
        return dict(tag=tag, T_fitted_on_val=T_val,
                    val=dict(before=pack(yv01, qv_k), after=pack(yv01, qv_cal)),
                    test=dict(before=pack(yt01, qt_k), after=pack(yt01, qt_cal)),
                    note="T fitted on validation only; test reliability is diagnostic and does not fit T or tau")
    rel_lite = rel_diag(dv, dt, "LiteUNet-B-mask-CE")
    T1_val = np.load(os.path.join(X.OUT, "T1_points_val.npz"))
    T1_test = np.load(os.path.join(X.OUT, "T1_points_test.npz"))
    rel_t1 = rel_diag(T1_val, T1_test, "T1-frozen-ResASPPNet")
    assert abs(rel_lite["T_fitted_on_val"] - 0.943635) < 1e-4
    assert abs(rel_t1["T_fitted_on_val"] - 0.934713) < 1e-4
    assert abs(rel_lite["val"]["before"]["ece"] - 0.013632) < 1e-4
    assert abs(rel_lite["test"]["before"]["ece"] - 0.036489) < 1e-4
    assert abs(rel_t1["test"]["before"]["ece"] - 0.076799) < 1e-4

    # ---------------- 落盘 ----------------
    obj = dict(experiment="s3_protocol_audit", prereg_sha=sha, rules=RULES,
               n_seq=n_seq, n_points=len(yt), n_valid=5331015, n_invalid=1569428,
               n_boot=N_BOOT, boot_seed=X.BOOT_SEED,
               zero_union_rule="class IoU=0 when union denominator=0, averaged over all 19 classes (identical to official miou_of_from_cm)",
               s3_1=dict(val_grid=val_grid, tau_frozen_on_val=tau_val, test_grid=test_grid, tau0506=tau0506),
               s3_2=dict(native=dict(B_joint_pred_s42_tau060=native_B, C_frozen_sem_pred_s42_tau050=native_C),
                         system_level_C_minus_B=system_level_C_minus_B,
                         same_base=samebase,
                         caveat="native C>B is a different-base system-level observation; on either fixed semantic base B-joint q outperforms C-frozen q, consistent with lower C-frozen AUPRC (0.6662 vs 0.7510)"),
               s3_3=dict(pooled_74_diff=pooled_74_diff, seq_macro_74=seq_macro_74,
                         seq_macro_69=seq_macro_69, per_seq=seq_rows),
               s3_4=dict(n_bins=N_BINS, LiteUNet=rel_lite, T1=rel_t1))
    p_json = X.jdump(a.out_prefix + ".json", obj)
    print("saved:", p_json)

    csv_path = os.path.join(X.OUT, a.out_prefix + "_per_seq.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(seq_rows[0].keys()))
        wr.writeheader()
        for row in seq_rows:
            wr.writerow({k: ("%.6f" % v if isinstance(v, float) else v) for k, v in row.items()})
    print("saved:", csv_path)

    # ---------------- 绘图 ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        avail = {ft.name for ft in font_manager.fontManager.ttflist}
        font = "Palatino Linotype" if "Palatino Linotype" in avail else "DejaVu Serif"
        plt.rcParams.update({"font.family": font, "font.size": 8.2,
                             "axes.labelsize": 8.8, "xtick.labelsize": 7.6,
                             "ytick.labelsize": 7.6, "legend.fontsize": 7.2,
                             "axes.linewidth": 0.7, "svg.fonttype": "path", "pdf.fonttype": 42})
        # 图 1：3.1 validation grid + test operating curve
        fig, axes = plt.subplots(1, 2, figsize=(13.86 / 2.54, 4.4 / 2.54))
        xs = FINE_GRID
        ax = axes[0]
        ax.plot(xs, [val_grid[str(t)] for t in xs], color="#0072B2", lw=1.6, marker="o", ms=2.5)
        ax.axvline(0.60, color="#D55E00", ls="--", lw=1.0)
        ax.set_title("Validation (frozen τ = 0.60)", fontsize=8.4)
        ax.set_xlabel("Threshold τ"); ax.set_ylabel("mIoU$_{\\mathrm{OF}}$")
        ax.grid(alpha=0.22, lw=0.5)
        ax = axes[1]
        ax.plot(xs, [test_grid[str(t)]["miou_of"] for t in xs], color="#0072B2", lw=1.6, marker="o", ms=2.5)
        ax.axvline(0.60, color="#D55E00", ls="--", lw=1.0, label="val-frozen τ=0.60")
        ax.axvline(0.50, color="#888888", ls=":", lw=0.9, label="τ=0.50 (descriptive)")
        ax.set_title("Test operating curve (descriptive only)", fontsize=8.4)
        ax.set_xlabel("Threshold τ"); ax.set_ylabel("mIoU$_{\\mathrm{OF}}$")
        ax.legend(loc="lower right", frameon=False, fontsize=6.8)
        ax.grid(alpha=0.22, lw=0.5)
        fig.tight_layout(pad=0.4)
        for ext in ("png", "pdf", "svg"):
            fig.savefig(os.path.join(X.OUT, "%s_tau_grid.%s" % (a.out_prefix, ext)),
                        dpi=600 if ext == "png" else None, bbox_inches="tight", facecolor="white")
        plt.close(fig)

        # 图 2：3.2 系统级 vs 同语义底图配对（C − B 差及 CI）
        fig, ax = plt.subplots(figsize=(13.86 / 2.54, 4.4 / 2.54))
        labels = ["System-level\n(native bases)", "Same base:\npred_s42", "Same base:\nsem_pred_s42"]
        pts = [system_level_C_minus_B,
               samebase["pred_s42"]["C_minus_B"]["point"],
               samebase["sem_pred_s42"]["C_minus_B"]["point"]]
        cis = [[float("nan"), float("nan")],
               samebase["pred_s42"]["C_minus_B"]["ci95"],
               samebase["sem_pred_s42"]["C_minus_B"]["ci95"]]
        xpos = np.arange(3)
        for i, (p, ci) in enumerate(zip(pts, cis)):
            ax.scatter([i], [p], color="#D55E00" if i == 0 else "#0072B2", s=32, zorder=4)
            if not np.isnan(ci[0]):
                ax.errorbar([i], [p], yerr=[[p - ci[0]], [ci[1] - p]],
                            color="#0072B2", elinewidth=1.0, capsize=3, zorder=3)
        ax.axhline(0, color="#444444", lw=0.8, ls="--")
        ax.set_xticks(xpos); ax.set_xticklabels(labels, fontsize=7.4)
        ax.set_ylabel("C-frozen − B-joint mIoU$_{\\mathrm{OF}}$")
        ax.set_title("Reversal depends on semantic base (paired 74-block bootstrap)", fontsize=8.4)
        ax.grid(axis="y", alpha=0.22, lw=0.5)
        fig.tight_layout(pad=0.4)
        for ext in ("png", "pdf", "svg"):
            fig.savefig(os.path.join(X.OUT, "%s_samebase.%s" % (a.out_prefix, ext)),
                        dpi=600 if ext == "png" else None, bbox_inches="tight", facecolor="white")
        plt.close(fig)

        # 图 3：3.4 reliability diagram（2x2：LiteUNet/T1 x val/test）
        fig, axes = plt.subplots(2, 2, figsize=(13.86 / 2.54, 9.0 / 2.54))
        for r, rel in enumerate((rel_lite, rel_t1)):
            for c, split in enumerate(("val", "test")):
                ax = axes[r][c]
                ax.plot([0, 1], [0, 1], color="#999999", ls="--", lw=0.9, label="perfect")
                for st, col, ls in (("before", "#0072B2", "-"), ("after", "#D55E00", "-")):
                    rr = rel[split][st]
                    conf = rr["bin_conf"]; acc = rr["bin_acc"]
                    ax.plot(conf, acc, color=col, ls=ls, lw=1.3, marker="o", ms=2.6,
                            label="%s (ECE=%.4f)" % (st, rr["ece"]))
                ax.set_title("%s · %s (T=%.4f on val)" % (rel["tag"], split, rel["T_fitted_on_val"]), fontsize=7.8)
                ax.set_xlabel("Mean confidence"); ax.set_ylabel("Empirical frequency")
                ax.set_xlim(0, 1); ax.set_ylim(0, 1)
                ax.legend(loc="lower right", frameon=False, fontsize=6.4)
                ax.grid(alpha=0.22, lw=0.5)
        fig.tight_layout(pad=0.4)
        for ext in ("png", "pdf", "svg"):
            fig.savefig(os.path.join(X.OUT, "%s_reliability.%s" % (a.out_prefix, ext)),
                        dpi=600 if ext == "png" else None, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print("saved figures: tau_grid / samebase / reliability")
    except ImportError:
        print("  警告：matplotlib 不可用，仅输出 JSON/CSV")

    print("=== 摘要 ===")
    print("3.1 val τ=%s (mIoU_OF=%.6f); test τ=0.5=%.6f vs τ=0.6=%.6f, paired diff=%+.6f CI=%s"
          % (tau_val, val_grid["0.6"], test_grid["0.5"]["miou_of"], test_grid["0.6"]["miou_of"],
             tau0506["point"], [round(x, 6) for x in tau0506["ci95"]]))
    print("3.2 native C−B=%+.6f; same-base pred_s42 C−B=%+.6f CI=%s; sem_pred_s42 C−B=%+.6f CI=%s"
          % (system_level_C_minus_B, samebase["pred_s42"]["C_minus_B"]["point"],
             [round(x, 6) for x in samebase["pred_s42"]["C_minus_B"]["ci95"]],
             samebase["sem_pred_s42"]["C_minus_B"]["point"],
             [round(x, 6) for x in samebase["sem_pred_s42"]["C_minus_B"]["ci95"]]))
    print("3.3 pooled 74 diff=%+.6f CI=%s; seq-macro 74=%+.6f CI=%s; 69-cond=%+.6f CI=%s"
          % (pooled_74_diff["point"], [round(x, 6) for x in pooled_74_diff["ci95"]],
             seq_macro_74["mean"], [round(x, 6) for x in seq_macro_74["ci95"]],
             seq_macro_69["mean"], [round(x, 6) for x in seq_macro_69["ci95"]]))
    print("3.4 LiteUNet T=%.4f test ECE %.4f→%.4f; T1 T=%.4f test ECE %.4f→%.4f"
          % (rel_lite["T_fitted_on_val"], rel_lite["test"]["before"]["ece"], rel_lite["test"]["after"]["ece"],
             rel_t1["T_fitted_on_val"], rel_t1["test"]["before"]["ece"], rel_t1["test"]["after"]["ece"]))


if __name__ == "__main__":
    main()
