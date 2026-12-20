# -*- coding: utf-8 -*-
"""复现包内脚本：从 CE 逐点缓存与权威 JSON 重绘 Figure 4/5/6（零训练，包内相对路径）。

输出 out/image4.png, image5.png, image6.png 与 out/figure4_6_reproduced.json。
本版替代旧简化图：τ 固定从 final_numbers.json 读取（当前 0.60），不再写死 0.5。
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN = os.environ.get("CE_FROZEN") or os.path.normpath(os.path.join(HERE, "..", "frozen"))
OUTP = os.environ.get("CE_OUT") or os.path.normpath(os.path.join(HERE, "..", "out"))
if not os.path.exists(os.path.join(FROZEN, "ce_points_test.npz")) and os.path.exists(os.path.join(HERE, "ce_points_test.npz")):
    FROZEN = HERE
os.makedirs(OUTP, exist_ok=True)
SEEDS = ("42", "123", "2024")
AUTH_NATIVE_AUPRC = 0.2804
AUTH_FIXED_AUPRC = 0.1981


def load_json(names):
    for nm in names:
        p = os.path.join(FROZEN, nm)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError("缺权威 JSON：%s" % (names,))


def main():
    FN = load_json(("p1_08_final_numbers.json", "final_numbers.json"))
    tes = np.load(os.path.join(FROZEN, "ce_points_test.npz"), allow_pickle=False)
    y = tes["y"].astype(np.int64)
    inv = (y == 20)
    qmean = np.mean([tes["q_s%s" % s].astype(float) for s in SEEDS], axis=0)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                         "figure.facecolor": "white"})
    produced = {}

    au = [FN["auprc"]["B"][s] for s in SEEDS]
    mean, sd = float(np.mean(au)), float(np.std(au, ddof=1))
    fig, ax = plt.subplots(1, 2, figsize=(16, 7.15), dpi=100)
    ax[0].bar(SEEDS, au, color="#4C72B0", width=0.55)
    ax[0].axhline(mean, color="#4C72B0", ls="--", lw=1.2, label="mean = %.4f" % mean)
    ax[0].axhspan(mean - sd, mean + sd, color="#4C72B0", alpha=0.15,
                  label="mean ± SD (%.4f)" % sd)
    for x, v in zip(SEEDS, au):
        ax[0].text(x, v + 0.002, "%.4f" % v, ha="center", va="bottom")
    ax[0].set_ylim(0, 1)
    ax[0].set(xlabel="Training seed", ylabel="Global pooled test AUPRC")
    ax[0].set_title("(a) B-mask seed replication")
    ax[0].legend(loc="lower right", fontsize=8)
    names = ["B-mask\nensemble", "Native 3D\nDSOR", "Fixed-radius\nneighbor count", "Random\n(prevalence)"]
    vals = [FN["auprc"]["B_ens"], AUTH_NATIVE_AUPRC, AUTH_FIXED_AUPRC, float(inv.mean())]
    cols = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    ax[1].barh(names[::-1], vals[::-1], color=cols[::-1])
    for i, v in enumerate(vals[::-1]):
        ax[1].text(v + 0.01, i, "%.4f" % v, va="center")
    ax[1].set_xlim(0, 1)
    ax[1].set(xlabel="Global pooled test AUPRC", title="(b) Reference scores on the same points")
    fig.tight_layout()
    produced["image4"] = os.path.join(OUTP, "image4.png")
    fig.savefig(produced["image4"], dpi=100)
    plt.close(fig)

    scores = dict(learned=qmean,
                  MSP=tes["msp_s42"].astype(float),
                  entropy=tes["entropy_s42"].astype(float),
                  MaxLogit=tes["maxlogit_s42"].astype(float),
                  energy=tes["energy_s42"].astype(float),
                  **{"range-view density proxy": tes["density_s42"].astype(float) /
                     np.maximum(tes["rng_s42"].astype(float), 1e-3)})
    cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    fig, ax = plt.subplots(1, 3, figsize=(45, 14.4), dpi=100,
                           gridspec_kw={"width_ratios": [1.25, 1, 1]})
    for (name, s), c in zip(scores.items(), cols):
        p, r, _ = precision_recall_curve(inv.astype(int), s)
        step = max(1, len(r) // 5000)
        ax[0].plot(r[::step], p[::step], label=name, color=c, lw=1.2)
    ax[0].set(xlabel="Recall", ylabel="Precision", title="(a) Snow test: PR curves")
    ax[0].set_xlim(0, 1); ax[0].set_ylim(0, 1.02); ax[0].legend(loc="upper left", fontsize=8)
    vg = FN["val_gridB"]
    ax[1].plot([t for t, _ in vg], [v for _, v in vg], "-o", color="#1f77b4")
    ax[1].axvline(FN["tauB"], color="red", ls="-.", lw=1.2,
                  label="frozen τ = %.2f" % FN["tauB"])
    ax[1].set(xlabel="τ", ylabel="Validation mIoUOF", title="(b) Validation threshold scan")
    ax[1].legend(loc="upper right", fontsize=8)
    S_sys = FN["systems"]
    refs = [("invalid oracle", S_sys["oracle"]["miou"]),
            ("C-frozen gating", S_sys["C_gated"]["miou"]),
            ("semantic-only\nno rejection", S_sys["S_noreject"]["miou"]),
            ("learned gating", S_sys["B_gated"]["miou"]),
            ("no rejection", S_sys["B_noreject"]["miou"])]
    ax[2].barh([n for n, _ in refs][::-1], [v for _, v in refs][::-1],
               color=["#55A868", "#4C72B0", "#8172B3", "#1f77b4", "#7f7f7f"][::-1])
    for i, (_, v) in enumerate(refs[::-1]):
        ax[2].text(v + 0.002, i, "%.4f" % v, va="center", fontsize=8)
    ax[2].set_xlim(0, 0.19)
    ax[2].set(xlabel="Test mIoUOF", title="(c) Snow-test reference points")
    fig.tight_layout()
    produced["image5"] = os.path.join(OUTP, "image5.png")
    fig.savefig(produced["image5"], dpi=100)
    plt.close(fig)

    op = FN["operating_curve"]
    fig, ax = plt.subplots(1, 2, figsize=(20.39, 7.4), dpi=100)
    ax[0].plot([o["fi"] for o in op], [o["suppression"] * 100 for o in op], "-o", color="#1f77b4")
    for o in op:
        ax[0].annotate("%.2g" % o["tau"], (o["fi"], o["suppression"] * 100),
                       textcoords="offset points", xytext=(4, 4), fontsize=8)
    f0 = [o for o in op if abs(o["tau"] - FN["tauB"]) < 1e-9][0]
    ax[0].plot([f0["fi"]], [f0["suppression"] * 100], "o", color="red", ms=10)
    ax[0].annotate("frozen τ = %.2f" % FN["tauB"], (f0["fi"], f0["suppression"] * 100),
                   textcoords="offset points", xytext=(-20, -18), color="red", fontsize=9)
    ax[0].set(xlabel="False-invalid rejections (points)",
              ylabel="Hallucination suppression (%)",
              title="(a) Suppression–rejection trade-off (snow test)")
    ax[1].plot([o["valid_coverage"] for o in op], [o["selective_risk"] for o in op],
               "-o", color="#2ca02c")
    for o in op:
        ax[1].annotate("%.2g" % o["tau"], (o["valid_coverage"], o["selective_risk"]),
                       textcoords="offset points", xytext=(3, 4), fontsize=8)
    ax[1].plot([f0["valid_coverage"]], [f0["selective_risk"]], "o", color="red", ms=10)
    ax[1].annotate("frozen τ = %.2f" % FN["tauB"], (f0["valid_coverage"], f0["selective_risk"]),
                   textcoords="offset points", xytext=(-60, -18), color="red", fontsize=9)
    ax[1].set(xlabel="Coverage (fraction of valid points not rejected)",
              ylabel="Selective risk (error rate on retained valid points)",
              title="(b) Coverage–risk operating curve (snow test)")
    fig.tight_layout()
    produced["image6"] = os.path.join(OUTP, "image6.png")
    fig.savefig(produced["image6"], dpi=100)
    plt.close(fig)

    with open(os.path.join(OUTP, "figure4_6_reproduced.json"), "w", encoding="utf-8") as f:
        json.dump(dict(experiment="reproduce_figure_4_5_6", tau=FN["tauB"], files=produced),
                  f, ensure_ascii=False, indent=2)
    print("Figures 4/5/6 重绘完成 ->", OUTP)


if __name__ == "__main__":
    main()
