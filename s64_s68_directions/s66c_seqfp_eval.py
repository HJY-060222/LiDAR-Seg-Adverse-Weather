# -*- coding: utf-8 -*-
"""方向二十九 阶段3（评估与判据）：s66c_seqfp_eval.py

唯一主终点：LOSO AUROC（序列块 bootstrap 10000 次、ddof=1）。
Go：AUROC >= 0.75、95% CI 下界 > 0.5、且经 Holm 校正优于全部基线。
功效不足（序列 < 40 或正类 < 8）时按先导证据口径报告，不出定量结论。
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C           # noqa: E402

D29 = C.CFG["d29"]
BASELINES = ["prior", "first_frame", "uncertainty"]
SENSITIVITY = ["model_k5"]
ARMS = ["model"] + BASELINES + SENSITIVITY


def boot_auroc(y, s, groups, n_boot=None, seed=None):
    """序列块 bootstrap：重采样序列后重算 pooled AUROC。"""
    n_boot = int(C.BOOT["n"] if n_boot is None else n_boot)
    seed = int(C.BOOT["seed"] if seed is None else seed)
    ok = np.isfinite(s)
    y = np.asarray(y, dtype=np.int64)[ok]
    s = np.asarray(s, dtype=np.float64)[ok]
    g = np.asarray(groups)[ok]
    uniq = np.unique(g)
    point = C.auroc(y, s)
    if len(uniq) < 2:
        return {"point": point, "lo": None, "hi": None, "sd": None, "n_boot": 0,
                "n_blocks": int(len(uniq)), "p_one_sided": None}
    idx_by = [np.nonzero(g == u)[0] for u in uniq]
    rng = np.random.default_rng(seed)
    stats = np.full(n_boot, np.nan)
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        ii = np.concatenate([idx_by[i] for i in pick])
        stats[b] = C.auroc(y[ii], s[ii])
    okb = np.isfinite(stats)
    stats = stats[okb]
    if len(stats) == 0:
        return {"point": point, "lo": None, "hi": None, "sd": None, "n_boot": 0,
                "n_blocks": int(len(uniq)), "p_one_sided": None}
    return {"point": point,
            "lo": float(np.percentile(stats, C.BOOT["ci"][0])),
            "hi": float(np.percentile(stats, C.BOOT["ci"][1])),
            "sd": float(np.std(stats, ddof=int(C.BOOT["ddof"]))),
            "n_boot": int(len(stats)), "n_blocks": int(len(uniq)),
            "p_one_sided": float((stats <= 0.5).mean())}


def paired_auroc_delta(y, s_model, s_base, groups, n_boot=None, seed=None):
    """配对块 bootstrap：同一重采样下 AUROC(model) - AUROC(base)。"""
    n_boot = int(C.BOOT["n"] if n_boot is None else n_boot)
    seed = int(C.BOOT["seed"] if seed is None else seed)
    ok = np.isfinite(s_model) & np.isfinite(s_base)
    y = np.asarray(y, dtype=np.int64)[ok]
    sm = np.asarray(s_model, dtype=np.float64)[ok]
    sb = np.asarray(s_base, dtype=np.float64)[ok]
    g = np.asarray(groups)[ok]
    uniq = np.unique(g)
    point = C.auroc(y, sm) - C.auroc(y, sb)
    if len(uniq) < 2:
        return {"point": float(point), "lo": None, "hi": None, "sd": None,
                "n_boot": 0, "n_blocks": int(len(uniq)), "p_one_sided": None}
    idx_by = [np.nonzero(g == u)[0] for u in uniq]
    rng = np.random.default_rng(seed)
    stats = np.full(n_boot, np.nan)
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        ii = np.concatenate([idx_by[i] for i in pick])
        stats[b] = C.auroc(y[ii], sm[ii]) - C.auroc(y[ii], sb[ii])
    stats = stats[np.isfinite(stats)]
    if len(stats) == 0:
        return {"point": float(point), "lo": None, "hi": None, "sd": None,
                "n_boot": 0, "n_blocks": int(len(uniq)), "p_one_sided": None}
    return {"point": float(point),
            "lo": float(np.percentile(stats, C.BOOT["ci"][0])),
            "hi": float(np.percentile(stats, C.BOOT["ci"][1])),
            "sd": float(np.std(stats, ddof=int(C.BOOT["ddof"]))),
            "n_boot": int(len(stats)), "n_blocks": int(len(uniq)),
            "p_one_sided": float((stats <= 0.0).mean())}


def main():
    ap = argparse.ArgumentParser(description="方向二十九 阶段3：LOSO AUROC 与判据")
    ap.add_argument("--root", default=None)
    args = ap.parse_args()
    C.exp_root(args.root)
    C.stage_banner("方向二十九 阶段3：序列级早期预警判决")

    d = C.out_path("d29")
    z = np.load(os.path.join(d, "oof_scores.npz"), allow_pickle=False)
    build = C.jload(os.path.join(d, "build.json"))
    y = z["y"].astype(np.int64)
    groups = np.array([str(g) for g in z["groups"]])
    seeds = [int(s) for s in z["seeds"]]
    pilot = bool(build.get("pilot_mode"))

    scores = {}
    for seed in seeds:
        for arm in ARMS:
            key = "%s_s%d" % (arm, seed)
            if key in z.files:
                scores[(arm, seed)] = z[key].astype(np.float64)

    per = {}
    for (arm, seed), s in scores.items():
        per["%s|seed%d" % (arm, seed)] = boot_auroc(y, s, groups)
    model_keys = ["model|seed%d" % s for s in seeds if ("model", s) in scores]
    base_keys = [k for k in per if k.split("|")[0] in BASELINES]
    sens_keys = [k for k in per if k.split("|")[0] in SENSITIVITY]
    if not model_keys:
        raise RuntimeError("缺少模型 OOF 分数")

    model_auc = [per[k]["point"] for k in model_keys]
    model_ci = per[model_keys[0]]
    deltas, pvals, names = [], [], []
    for bk in sorted(base_keys):
        arm = bk.split("|")[0]
        seed = int(bk.split("|")[1][4:])
        if ("model", seed) not in scores:
            continue
        dlt = paired_auroc_delta(y, scores[("model", seed)], scores[(arm, seed)], groups)
        deltas.append({"baseline": arm, "seed": seed, "delta": dlt})
        if seed == seeds[0]:
            pvals.append(dlt["p_one_sided"] if dlt["p_one_sided"] is not None else 1.0)
            names.append("model - %s" % arm)
    adj, rej = C.holm(pvals, alpha=float(D29["gates"]["holm_alpha"]))

    base_auc = {k: per[k]["point"] for k in base_keys}
    best_base = max(base_auc.values()) if base_auc else float("nan")
    mean_auc = float(np.mean(model_auc))
    # 辅助：recall@10%FPR（不参与判据）
    rec = {}
    for arm, seed in [(a, s) for a in ("model",) + tuple(BASELINES) + tuple(SENSITIVITY) for s in seeds]:
        key = (arm, seed)
        if key not in scores:
            continue
        r10, thr10 = C.recall_at_fpr(y, scores[key], fpr=0.10)
        rec["%s|seed%d" % (arm, seed)] = {"recall_at_10pct_fpr": r10, "threshold": thr10}
    k5_auc = {k: per[k]["point"] for k in sens_keys}
    gate = {"auroc": float(D29["gates"]["auroc"]), "ci_lower": float(D29["gates"]["ci_lower"])}
    pass_auc = bool(mean_auc >= gate["auroc"])
    # 三种子口径：每个种子的序列块 bootstrap CI 下界都要 > ci_lower，不能只看 seed42
    pass_ci = bool(model_keys) and all(
        per[k]["lo"] is not None and per[k]["lo"] > gate["ci_lower"] for k in model_keys)
    pass_holm = bool(all(rej)) if rej else False
    main_seed_deltas = [x["delta"]["point"] for x in deltas if x["seed"] == seeds[0]]
    pass_delta = bool(main_seed_deltas and all(d > 0 for d in main_seed_deltas))

    if pilot:
        status = "PILOT_ONLY"
        reason = ("功效不足（序列 %d 或正类 %d 未达预注册下限）：按先导证据口径报告，不出定量结论"
                  % (build["n_sequences"], build["n_positive"]))
    elif pass_auc and pass_ci and pass_holm and pass_delta:
        status = "GO"
        reason = ("LOSO AUROC=%.4f（95%%CI [%s, %s]）达标，且经 Holm 校正优于全部基线"
                  % (mean_auc, C.fmt(model_ci["lo"]), C.fmt(model_ci["hi"])))
    else:
        bad = []
        if not pass_auc:
            bad.append("AUROC %.4f < %.2f" % (mean_auc, gate["auroc"]))
        if not pass_ci:
            bad.append("95%%CI 下界 %s 未 > %.1f" % (C.fmt(model_ci["lo"]), gate["ci_lower"]))
        if not pass_delta:
            bad.append("配对 AUROC 差未全为正")
        if not pass_holm:
            bad.append("Holm 校正后未同时优于全部基线")
        status, reason = "NO_GO", "；".join(bad)

    result = {
        "direction": "29", "stage": "stage3_eval", "status": status, "reason": reason,
        "pilot_mode": pilot,
        "power": {"n_sequences": build["n_sequences"], "n_positive": build["n_positive"],
                  "gate": D29["power"]},
        "k": build["k"], "threshold": build["threshold"],
        "auroc": {"per_seed": model_auc, "mean": mean_auc,
                  "sd": float(np.std(model_auc, ddof=1)) if len(model_auc) > 1 else None,
                  "primary": model_ci, "baselines": per},
        "paired": deltas, "holm": {"names": names, "adjusted_p": adj, "reject": rej},
        "best_baseline_auroc": best_base,
        "aux_recall_at_10pct_fpr": rec,
        "k_sensitivity": {"k5_auroc": k5_auc,
                          "note": "k 敏感性只用于解释，不参与判据；k=20 与预注册 k<=10 冲突，未执行"},
        "k_sensitivity_note": D29["k_sensitivity_note"],
        "test_access": "forbidden",
    }
    C.jdump(os.path.join(d, "eval.json"), result)
    C.decision_file("d29", result)

    lines = ["# 方向二十九 判决（高误报序列早期预警）", "",
             "- 状态：**%s**" % status, "- 原因：%s" % reason,
             "- 序列数 %d（正类 %d），k=%d，误报密度阈值 %.3f" %
             (build["n_sequences"], build["n_positive"], build["k"], build["threshold"]), "",
             "## LOSO AUROC", "",
             "| 臂 | AUROC | 95%CI |", "|---|---|---|"]
    for k in model_keys + sorted(base_keys):
        v = per[k]
        lines.append("| %s | %s | [%s, %s] |" % (k, C.fmt(v["point"]), C.fmt(v["lo"]), C.fmt(v["hi"])))
    lines += ["", "## 配对比较（seed %d）" % seeds[0], ""]
    for x in deltas:
        if x["seed"] == seeds[0]:
            lines.append("- model - %s：Δ=%s，95%%CI [%s, %s]" %
                         (x["baseline"], C.fmt(x["delta"]["point"]),
                          C.fmt(x["delta"]["lo"]), C.fmt(x["delta"]["hi"])))
    lines += ["", D29["k_sensitivity_note"], ""]
    if rec:
        lines += ["## 辅助：recall@10%FPR（不参与判据）", ""]
        for k in sorted(rec):
            lines.append("- %s：%s（阈值 %s）" % (k, C.fmt(rec[k]["recall_at_10pct_fpr"]),
                                                C.fmt(rec[k]["threshold"])))
    if k5_auc:
        lines += ["", "## k 敏感性（k=5，仅解释）", ""]
        for k, v in k5_auc.items():
            lines.append("- %s：AUROC %s" % (k, C.fmt(v)))
    with open(os.path.join(d, "decision.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    C.log("判定：%s —— %s" % (status, reason))


if __name__ == "__main__":
    main()
