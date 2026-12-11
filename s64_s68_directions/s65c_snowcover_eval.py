# -*- coding: utf-8 -*-
"""方向二十八 阶段3（评估与判据）：s65c_snowcover_eval.py

唯一主终点：LOSO 积雪 IoU（序列块 bootstrap 10000 次、ddof=1）。
辅助：F2 与 PR-AUC（与自然正例率同报；类别极不平衡时 PR 指标必须带正例率才可读）。

Go：LOSO 均值 IoU 相对最优基线配对提升 >= 0.05 且 95% CI 下界 > 0（三种子同向）。
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C           # noqa: E402

D28 = C.CFG["d28"]


def iou_of(tp, fp, fn):
    d = tp + fp + fn
    return float(tp / d) if d > 0 else float("nan")


def fbeta_of(tp, fp, fn, beta=2.0):
    b2 = beta * beta
    denom = (1 + b2) * tp + b2 * fn + fp
    return float((1 + b2) * tp / denom) if denom > 0 else float("nan")


def ap_from_hist(hp, hn, edges):
    """由分数直方图算 average precision（降序阈值步进，中点近似）。"""
    hp = np.asarray(hp, dtype=np.float64)
    hn = np.asarray(hn, dtype=np.float64)
    P = hp.sum()
    if P <= 0:
        return float("nan")
    order = np.arange(len(hp))[::-1]  # 从高分到低分
    tp = np.cumsum(hp[order])
    fp = np.cumsum(hn[order])
    prec = tp / np.maximum(tp + fp, 1e-12)
    rec = tp / P
    drec = np.diff(np.concatenate([[0.0], rec]))
    return float((prec * drec).sum())


def main():
    ap = argparse.ArgumentParser(description="方向二十八 阶段3：LOSO 评估与判据")
    ap.add_argument("--root", default=None)
    args = ap.parse_args()
    C.exp_root(args.root)
    C.stage_banner("方向二十八 阶段3：LOSO 积雪 IoU 与 Go/No-Go")

    d = C.out_path("d28")
    z = np.load(os.path.join(d, "fold_metrics.npz"), allow_pickle=False)
    fold = z["fold"].astype(str)
    arm = z["arm"].astype(str)
    seed = z["seed"].astype(np.int64)
    tp, fp, fn, tn = z["tp"], z["fp"], z["fn"], z["tn"]
    folds = [str(x) for x in z["fold_order"]] if "fold_order" in z.files else sorted(set(fold.tolist()))
    seeds = [int(x) for x in z["seed_order"]] if "seed_order" in z.files else sorted(set(seed.tolist()))
    seeds = [s for s in seeds if s >= 0]
    arms = [a for a in ("model", "h_intensity", "h_ground", "all_negative") if a in set(arm.tolist())]
    nat_rate = None
    if os.path.exists(os.path.join(d, "label_audit.json")):
        nat_rate = C.jload(os.path.join(d, "label_audit.json")).get("natural_positive_rate")

    def fold_ious(a, s):
        out = {}
        m = (arm == a) & (seed == s)
        for f in folds:
            mm = m & (fold == f)
            if not mm.any():
                continue
            out[f] = iou_of(tp[mm].sum(), fp[mm].sum(), fn[mm].sum())
        return out

    per = {}   # key = "arm|seedN"
    for a in arms:
        for s in (seeds if a == "model" else [-1]):
            fi = fold_ious(a, s)
            vals = np.array([v for v in fi.values() if np.isfinite(v)], dtype=np.float64)
            if len(vals) == 0:
                continue
            per["%s|seed%d" % (a, s)] = {
                "per_fold": fi,
                "mean_fold_iou": float(vals.mean()),
                "sd_fold_iou": float(vals.std(ddof=1)) if len(vals) > 1 else None,
                "n_folds": int(len(vals)),
                "bootstrap": C.boot_mean_ci(np.array([fi[f] for f in folds]),
                                            np.array(folds), n_boot=C.BOOT["n"]),
            }

    model_keys = [k for k in per if k.startswith("model|")]
    base_keys = [k for k in per if k.startswith("h_")]
    if not model_keys or not base_keys:
        raise RuntimeError("缺少模型或基线结果，请先跑 s65b")

    best_base = max(base_keys, key=lambda k: per[k]["mean_fold_iou"])
    best_base_name = best_base.split("|")[0]
    model_mean = float(np.mean([per[k]["mean_fold_iou"] for k in model_keys]))
    model_sd = float(np.std([per[k]["mean_fold_iou"] for k in model_keys], ddof=1)) if len(model_keys) > 1 else None

    # 配对：同 fold 同种子，模型 - 基线
    deltas, pvals, names = [], [], []
    for bk in base_keys:
        bf = per[bk]["per_fold"]
        seed_deltas = []
        for k in model_keys:
            mf = per[k]["per_fold"]
            common_folds = [f for f in folds if f in mf and f in bf]
            va = np.array([mf[f] for f in common_folds], dtype=np.float64)
            vb = np.array([bf[f] for f in common_folds], dtype=np.float64)
            res = C.boot_paired_mean_delta(va, vb, np.array(common_folds))
            seed_deltas.append(res)
        prim = seed_deltas[0]
        deltas.append({"baseline": bk, "delta_seed42": prim,
                       "delta_over_seeds": [x["point"] for x in seed_deltas],
                       "all_seeds_positive": bool(all((x["point"] or 0) > 0 for x in seed_deltas))})
        pvals.append(prim.get("p_one_sided") if prim.get("p_one_sided") is not None else 1.0)
        names.append("model - %s" % bk)
    adj, rej = C.holm(pvals, alpha=float(D28["gates"]["holm_alpha"]))

    # F2 / PR-AUC（pooled 像素计数；PR 指标与自然正例率同报）
    aux = {}
    for k in model_keys:
        a, s = k.split("|")
        s = int(s[4:])
        m = (arm == "model") & (seed == s)
        TP, FP, FN = int(tp[m].sum()), int(fp[m].sum()), int(fn[m].sum())
        aux[k] = {"f2_pooled": fbeta_of(TP, FP, FN, 2.0)}
    if "hist_pos" in z.files:
        edges = z["hist_edges"]
        aps = []
        for si, s in enumerate(seeds):
            hp = z["hist_pos"][:, si, :].sum(0)
            hn = z["hist_neg"][:, si, :].sum(0)
            if hp.sum() + hn.sum() > 0:
                aps.append(ap_from_hist(hp, hn, edges))
        aux["pr_auc_model"] = {"mean": float(np.nanmean(aps)) if aps else None,
                               "per_seed": aps}
    for bk in base_keys:
        bf = per[bk]["per_fold"]
        aux[bk] = {"f2_pooled": None,
                   "note": "二值启发式基线没有分数排序，PR-AUC 退化为其工作点的 precision"}

    best_delta = next(x for x in deltas if x["baseline"] == best_base)
    gain = float(np.mean([d for d in best_delta["delta_over_seeds"] if d is not None]))
    ci_lo = best_delta["delta_seed42"]["lo"]
    gate_gain = float(D28["gates"]["iou_gain"])
    # Holm：rej 与 base_keys 同序（pvals/names 逐基线 append），最优基线必须也通过多重比较校正
    best_pos = base_keys.index(best_base) if best_base in base_keys else -1
    pass_holm_best = bool(best_pos >= 0 and best_pos < len(rej) and rej[best_pos])
    passed = bool(np.isfinite(gain) and gain >= gate_gain and ci_lo is not None and ci_lo > 0
                  and best_delta["all_seeds_positive"] and pass_holm_best)
    status = "GO" if passed else "NO_GO"
    reason = ("LOSO 均值 IoU 相对 %s 配对提升 %+.4f（95%%CI [%s, %s]，三种子同向=%s），门槛 +%.2f 且 CI 下界>0"
              % (best_base_name, gain, C.fmt(ci_lo), C.fmt(best_delta["delta_seed42"]["hi"]),
                 best_delta["all_seeds_positive"], gate_gain))
    if not passed:
        reason += " -> 未达标，按阴性如实记录（不扩类、不换口径）"

    result = {
        "direction": "28", "stage": "stage3_eval", "status": status, "reason": reason,
        "loso": {"model_mean_iou": model_mean, "model_sd_iou": model_sd,
                 "n_folds": per[model_keys[0]]["n_folds"], "per_seed": {k: per[k] for k in model_keys},
                 "baselines": {k: per[k] for k in base_keys}},
        "paired_vs_baselines": deltas, "best_baseline": best_base,
        "holm": {"names": names, "adjusted_p": adj, "reject": rej,
                 "alpha": float(D28["gates"]["holm_alpha"]),
                 "best_baseline_rejected": pass_holm_best},
        "gate_detail": {"pass_holm_best": pass_holm_best,
                        "baseline_selection_note":
                            "best_base 按留出折 IoU 选取（与预注册一致：两条启发式基线在训练折拟合阈值后，"
                            "留出折上比较）；该选择本身使用留出信息，已在报告登记为保守口径"},
        "aux": aux, "natural_positive_rate": nat_rate,
        "gate": {"iou_gain": gate_gain, "passed": passed},
        "prereg_sha256": C.prereg_sha("v28"),
        "test_access": "forbidden",
    }
    C.jdump(os.path.join(d, "eval.json"), result)
    C.decision_file("d28", result)

    lines = ["# 方向二十八 判决（WADS 积雪覆盖分割）", "",
             "- 状态：**%s**" % status, "- 原因：%s" % reason,
             "- 自然正例率（积雪点数/有效点）：%s" % C.fmt(nat_rate, 6), "",
             "## LOSO IoU（三种子）", "",
             "| 臂 | 均值 IoU | 跨种子 sd | 逐折范围 |", "|---|---|---|---|"]
    for k in model_keys + base_keys:
        v = per[k]
        vals = [x for x in v["per_fold"].values() if np.isfinite(x)]
        lines.append("| %s | %s | %s | [%s, %s] |" % (
            k, C.fmt(v["mean_fold_iou"]), C.fmt(v["sd_fold_iou"]),
            C.fmt(min(vals) if vals else None), C.fmt(max(vals) if vals else None)))
    lines += ["", "## 配对比较（相对各基线）", ""]
    for x in deltas:
        lines.append("- %s：Δ=%s，95%%CI [%s, %s]，逐种子 %s" % (
            x["baseline"], C.fmt(x["delta_seed42"]["point"]), C.fmt(x["delta_seed42"]["lo"]),
            C.fmt(x["delta_seed42"]["hi"]), [C.fmt(v) for v in x["delta_over_seeds"]]))
    lines += ["", "## 辅助指标", "", "- 模型 F2（pooled）：%s" % C.fmt(aux.get(model_keys[0], {}).get("f2_pooled")),
              "- 模型 PR-AUC：%s（自然正例率 %s）" % (
                  C.fmt(aux.get("pr_auc_model", {}).get("mean")), C.fmt(nat_rate, 6)), ""]
    with open(os.path.join(d, "decision.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    C.log("判定：%s —— %s" % (status, reason))


if __name__ == "__main__":
    main()
