# -*- coding: utf-8 -*-
"""第二步：重算 Figure 4 三面板（对应论文 Figure 4 a/b/c）。零训练。

(a) PR 曲线：learned 三seed逐点平均 vs MSP/entropy/MaxLogit/energy/density proxy
(b) validation mIoU_OF(τ) 扫描，τ=0.5 冻结
(c) test 参考点：no-reject / learned gating / oracle（74序列 pooled 点估计）
输出 out/figure4_reproduced.png。用法：python reproduce_figure.py
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import d3e_common_bridge as B

ENH = B.ENH; D3E = B.D3E
PTS = os.path.join(B.ROOT, "03_code（2）", "d3_enhanced_directions", "outputs", "s78", "test_points.npz")


def density_proxy(density, rng, k=16, gamma=1.0, alpha=1.0):
    mu, sd = np.mean(density), np.std(density)
    theta = gamma * (mu + alpha * sd) * np.maximum(rng, 1.0)
    return 1.0 / np.maximum(density, 1e-6) / np.maximum(theta, 1e-6)


def pr_curve(y, s):
    o = np.argsort(-s, kind="mergesort"); yy = y[o].astype(np.int64)
    tp = np.cumsum(yy); fp = np.cumsum(1 - yy)
    return tp / max(int(yy.sum()), 1), tp / np.maximum(tp + fp, 1)


def main():
    sha, _ = B.freeze("reproduce_figure", [
        "Figure4三面板从s78 test_points.npz + s78_miouof_summary.json重绘,零前向",
        "左panel density proxy明确标range-view statistic,不冒充原生3D DSOR",
        "中panel只用val tau scan,右panel用74序列pooled参考点",
    ])
    z = np.load(PTS)
    s_all = z["score"].reshape(3, -1).mean(axis=0)
    y0 = (z["label"] == 20).reshape(3, -1)[0]
    sig = dict(learned=s_all, MSP=z["msp"].reshape(3, -1)[0],
               entropy=z["entropy"].reshape(3, -1)[0], MaxLogit=z["maxlogit"].reshape(3, -1)[0],
               energy=z["energy"].reshape(3, -1)[0],
               density_proxy=density_proxy(z["density"].reshape(3, -1)[0],
                                           z["rng"].reshape(3, -1)[0]))
    sig["range-view density proxy"] = sig.pop("density_proxy")
    s78 = json.load(open(os.path.join(ENH, "s78_miouof_summary.json"), encoding="utf-8"))
    r74f = json.load(open(os.path.join(D3E, "recompute_74seq_fast.json"), encoding="utf-8"))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for nm, s in sig.items():
        rec, prec = pr_curve(y0, s); ax[0].plot(rec, prec, lw=1.5, label=nm)
    ax[0].set(xlabel="Recall", ylabel="Precision", title="(a) Snow-test PR (oracle-free)")
    ax[0].legend(fontsize=7); ax[0].grid(alpha=.3); ax[0].set_xlim(0,1); ax[0].set_ylim(0,1)
    scan = s78["val_tau_scan"]
    ax[1].plot([r["tau"] for r in scan], [r["miou_of"] for r in scan], "o-", lw=1.8)
    ax[1].axvline(s78["tau_frozen"], ls="-.", c="red", label="frozen tau=0.5")
    ax[1].set(xlabel="tau", ylabel="mIoU_OF", title="(b) Validation tau scan")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    refs = [("no rejection", r74f["R1_s78_noreject"]["point"]),
            ("learned gating", r74f["R1_s78_tau05"]["point"]),
            ("invalid oracle", r74f["R1_s78_oracle"]["point"])]
    for i, (nm, val) in enumerate(refs):
        ax[2].barh(i, val, color=["gray", "steelblue", "green"][i])
        ax[2].text(val + .002, i, "%.5f" % val, va="center", fontsize=8)
    ax[2].set_yticks(range(3), [r[0] for r in refs]); ax[2].set(xlabel="mIoU_OF",
              title="(c) Snow-test reference (74 seq)", xlim=(0, .18)); ax[2].grid(alpha=.3, axis="x")
    fig.suptitle("Oracle-free closed-loop decidability (reproduced)", fontsize=11)
    fig.tight_layout()
    p = os.path.join(B.OUT_REPRO, "figure4_reproduced.png")
    fig.savefig(p, dpi=160); plt.close(fig)
    B.jdump(os.path.join(B.OUT_REPRO, "figure4_reproduced.json"),
            dict(experiment="reproduce_figure", prereg_sha=sha, output=p,
                 reference_points=[dict(name=n, value=round(v, 6)) for n, v in refs]))
    print("Figure 4 重绘完成 ->", p)


if __name__ == "__main__":
    main()
