# -*- coding: utf-8 -*-
"""S1-2 拒绝预算扫描曲线（原方案新增杠杆 1；零训练，CPU 约 1 分钟）。

动机：单报 tau=0.60 一个工作点（+0.0059）会被问"是否刚好挑了有利阈值"。
本脚本在 0.5%–25% 全拒点预算上报告 30 个网格点（全部报告，不挑点），
画 "横轴=拒点预算比例、纵轴=mIoU_OF" 的扫描曲线，并给关键预算点的
74 序列块配对差 95% CI，直观呈现学习分数在宽预算范围内的优势区间。

输出：
  - JSON：s1_2_budget_sweep.json（全网格数值 + 关键预算 CI）
  - CSV：s1_2_budget_sweep.csv（供绘图/Excel 复算）
  - 图：s1_2_budget_sweep.pdf / .svg / 600dpi.png（如 --plot 且 matplotlib 可用）
"""
import os
import argparse
import numpy as np
import s26_common as X
from s1_1_matched_budget import per_seq_cms, miou_batch, decompose, SCORES

RULES = [
    "S1-2 拒绝预算扫描: 0.5%-25% 全网格 30 点全部报告, 绝不事后挑点; post-hoc top-N 诊断",
    "横轴=拒点预算比例(相对参与评估的 ok 点集 y in [1,20]), 纵轴=mIoU_OF(19 有效类均值)",
    "每个分数按降序 argpartition(-s, N) 取 top-N; 风险方向已含在 npz 中, 不取反/不去负号",
    "关键预算点(1%/2%/5%/10%/12%/20%)配对差 CI = 74 序列块成块 bootstrap(seed=20261215, 10000次)",
    "若优势仅存在于部分预算区间, 正文精确限定该区间, 不夸大为全区间占优",
]

# 30 个拒点比例点（0.5%–25%），全部报告
BUDGET_FRACS = np.round(np.concatenate([
    np.linspace(0.005, 0.01, 2),
    np.linspace(0.015, 0.05, 8),
    np.linspace(0.06, 0.25, 20),
]), 4)
KEY_FRACS = (0.01, 0.02, 0.05, 0.10, 0.1204, 0.20)


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default=None)
    ap.add_argument("--out-name", default="s1_2_budget_sweep.json")
    ap.add_argument("--model-tag", default="LiteUNet-B-mask-CE")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()

    sha, _ = X.freeze("s1_2_budget_sweep_" + a.model_tag, RULES)
    d = X.load_cache("test", a.points)
    X.require_cache_keys(d, ["y", "seq", "pred_s42", "q_s42"], "S1-2")
    y, seq, base = d["y"].astype(np.int64), d["seq"].astype(np.int64), d["pred_s42"].astype(np.int64)
    useqs, inv_seq = np.unique(seq, return_inverse=True)
    n_seq = len(useqs)
    n_ok = int(((y >= 1) & (y <= 20)).sum())
    scores = {"Learned q": X.qmean(d, "q")}
    for nm in SCORES:
        scores[nm] = X.qmean(d, nm)

    rng = np.random.default_rng(X.BOOT_SEED)
    idx = rng.integers(0, n_seq, size=(10000, n_seq))
    C0, _ = per_seq_cms(inv_seq, n_seq, y, base, np.zeros(len(y), dtype=bool))
    m0 = miou_batch(C0.sum(0, keepdims=True))[0]

    grid = []
    for frac in BUDGET_FRACS:
        N = int(round(frac * n_ok))
        row = dict(budget_frac=float(frac), n_rej=N)
        for nm, s in scores.items():
            gate = np.zeros(len(y), dtype=bool)
            gate[np.argpartition(-s, N)[:N]] = True
            _, CB = per_seq_cms(inv_seq, n_seq, y, base, gate)
            row[nm] = decompose(CB.sum(0, keepdims=True)[0])["miou_of"]
        grid.append(row)

    key_ci = {}
    for frac in KEY_FRACS:
        N = int(round(frac * n_ok))
        gate_l = np.zeros(len(y), dtype=bool)
        gate_l[np.argpartition(-scores["Learned q"], N)[:N]] = True
        _, CL = per_seq_cms(inv_seq, n_seq, y, base, gate_l)
        L_pool = miou_batch(CL[idx].sum(1))
        d_main = L_pool - miou_batch(C0[idx].sum(1))
        entry = dict(budget_frac=float(frac), n_rej=N,
                     learned_vs_no_reject=dict(mean=float(d_main.mean()), ci95=X.seq_boot_paired(d_main)))
        for nm in SCORES:
            gate = np.zeros(len(y), dtype=bool)
            gate[np.argpartition(-scores[nm], N)[:N]] = True
            _, CB = per_seq_cms(inv_seq, n_seq, y, base, gate)
            diff = L_pool - miou_batch(CB[idx].sum(1))
            entry["learned_minus_" + nm] = dict(mean=float(diff.mean()), ci95=X.seq_boot_paired(diff))
        key_ci["%.4f" % frac] = entry

    # 优势区间（学习分数相对最强基线 mIoU_OF 为正的预算集合）
    strongest = max(SCORES, key=lambda nm: max(r[nm] for r in grid))
    adv_fracs = [r["budget_frac"] for r in grid if r["Learned q"] > r[strongest]]
    obj = dict(experiment="s1_2_budget_sweep", model_tag=a.model_tag, prereg_sha=sha,
               points_source=os.path.basename(a.points or X.cache_path("test")),
               n_ok=n_ok, n_seq=n_seq, no_reject_miou_of=m0,
               budget_fracs=[float(f) for f in BUDGET_FRACS],
               strongest_baseline=strongest,
               learned_advantage_fracs=adv_fracs,
               advantage_range=[min(adv_fracs), max(adv_fracs)] if adv_fracs else None,
               grid=grid, key_budget_ci=key_ci,
               note="post-hoc top-N 诊断; 全网格报告不挑点; 优势区间如实限定")
    p = X.jdump(a.out_name, obj)
    csvp = os.path.join(X.OUT, "s1_2_budget_sweep.csv")
    os.makedirs(X.OUT, exist_ok=True)
    hdr = ["budget_frac", "n_rej"] + list(scores.keys())
    with open(csvp, "w", encoding="utf-8") as f:
        f.write(",".join(hdr) + "\n")
        for r in grid:
            f.write(",".join("%.6g" % r[k] for k in hdr) + "\n")
    print("S1-2 完成 ->", p, "及", csvp)
    print("  优势区间(vs %s): %s" % (strongest, obj["advantage_range"]))
    if a.plot:
        try_plot(grid, scores, strongest, a.model_tag)
    return obj


def try_plot(grid, scores, strongest, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    plt.rcParams["svg.fonttype"] = "path"
    font = "Arial" if any("Arial" in f.name for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
    plt.rcParams["font.family"] = font
    xs = [r["budget_frac"] * 100 for r in grid]
    fig, ax = plt.subplots(figsize=(13.8 / 2.54, 7.5 / 2.54))
    colors = {"Learned q": "#D55E00"}
    palette = ["#0072B2", "#009E73", "#CC79A7", "#56B4E9", "#E69F00"]
    for i, nm in enumerate(scores):
        c = colors.get(nm, palette[i % len(palette)])
        ax.plot(xs, [r[nm] for r in grid], linewidth=2.2 if nm == "Learned q" else 1.3,
                color=c, label=nm)
    ax.set_xlabel("Rejected budget (% of evaluated points)")
    ax.set_ylabel("mIoU_OF (19 valid classes)")
    ax.set_title("Matched-budget rejection sweep (%s, post-hoc)" % tag, fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    for ext in ("pdf", "svg"):
        fig.savefig(os.path.join(X.OUT, "s1_2_budget_sweep.%s" % ext), bbox_inches="tight")
    fig.savefig(os.path.join(X.OUT, "s1_2_budget_sweep_600dpi.png"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("  已输出扫描曲线 pdf/svg/600dpi.png")


if __name__ == "__main__":
    run()
