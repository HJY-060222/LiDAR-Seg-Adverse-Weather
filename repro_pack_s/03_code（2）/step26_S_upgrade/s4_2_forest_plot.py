# -*- coding: utf-8 -*-
"""S4-2 序列级配对差森林图（Figure S1；零训练，读 T1 逐点缓存）。

动机：展示正增益不是靠几条大序列拉起来的。读 T1 逐点缓存（或既有 ce_points_test.npz），
按 74 序列块计算 Learned − no-reject 的逐序列 ΔmIoU_OF（或按序列 AUPRC 差），
画排序后的点估计森林图 + 0 参考线，输出矢量 PDF/SVG 与 600 dpi PNG 及 JSON。

用法：python s4_2_forest_plot.py [--points <逐点缓存.npz>] [--metric miou_of|auprc]
"""
import os
import argparse
import numpy as np
import s26_common as X
from s1_1_matched_budget import per_seq_cms, miou_batch

RULES = [
    "S4-2 森林图: 74 序列块逐序列配对差, 按点估计排序, 画 0 参考线; 仅展示不挑序列",
    "正文引用如实报正增益序列数(如 X of 69 evaluable sequences), 与全序列口径区分",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default=None)
    ap.add_argument("--metric", choices=("miou_of", "auprc"), default="miou_of")
    ap.add_argument("--tau", type=float, default=0.60)
    a = ap.parse_args()
    X.arg_root()
    X.freeze("s4_2_forest_plot", RULES)
    d = X.load_cache("test", a.points)
    X.require_cache_keys(d, ["y", "seq", "pred_s42", "q_s42"], "S4-2")
    y, seq, base = d["y"].astype(np.int64), d["seq"].astype(np.int64), d["pred_s42"].astype(np.int64)
    useqs, inv_seq = np.unique(seq, return_inverse=True)
    n_seq = len(useqs)
    Q = X.qmean(d, "q")
    C0, CL = per_seq_cms(inv_seq, n_seq, y, base, Q >= a.tau)
    m0, mL = miou_batch(C0), miou_batch(CL)
    delta = mL - m0
    order = np.argsort(delta)
    obj = dict(experiment="s4_2_forest_plot", metric="delta_miou_of_per_sequence",
               points_source=os.path.basename(a.points or X.cache_path("test")),
               n_seq=n_seq, n_positive=int((delta > 0).sum()),
               mean=float(delta.mean()), ci95=X.seq_boot_paired(delta),
               per_seq=[dict(seq=int(useqs[i]), delta=float(delta[i])) for i in order])
    X.jdump("s4_2_forest_plot.json", obj)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        plt.rcParams["svg.fonttype"] = "path"
        font = "Arial" if any("Arial" in f.name for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
        plt.rcParams["font.family"] = font
        fig, ax = plt.subplots(figsize=(13.8 / 2.54, 12.0 / 2.54))
        ax.scatter(delta[order], np.arange(n_seq), s=9, color="#0072B2", zorder=3)
        ax.axvline(0.0, color="#999999", linewidth=0.8, linestyle="--")
        ax.set_xlabel("Δ mIoU_OF (gated − no-reject)")
        ax.set_ylabel("Sequence (sorted)")
        ax.set_title("Per-sequence paired gain (%d sequences, %d positive)" % (n_seq, int((delta > 0).sum())), fontsize=9)
        ax.grid(axis="x", alpha=0.25, linewidth=0.5)
        fig.tight_layout()
        for ext in ("pdf", "svg"):
            fig.savefig(os.path.join(X.OUT, "s4_2_forest_plot.%s" % ext), bbox_inches="tight")
        fig.savefig(os.path.join(X.OUT, "s4_2_forest_plot_600dpi.png"), dpi=600, bbox_inches="tight")
        plt.close(fig)
    except ImportError:
        print("  警告：matplotlib 不可用，仅输出 JSON")
    print("S4-2 完成 -> 正增益序列 %d/%d，均值 %+.6f CI=%s"
          % (obj["n_positive"], n_seq, obj["mean"], obj["ci95"]))


if __name__ == "__main__":
    main()
