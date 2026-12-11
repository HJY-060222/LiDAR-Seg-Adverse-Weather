# -*- coding: utf-8 -*-
"""方向29 功效补足 阶段3：合并序列正式判据（GO=绿 / NO_GO=红）。

复用 s66c_seqfp_eval.py 的 boot_auroc / paired_auroc_delta 口径（序列块 bootstrap 10000 次）。
与 s66c 的唯一区别：功效达标后不再输出 PILOT_ONLY，而是按固定判据给正式 GO/NO_GO。
"""
import argparse
import os
import sys

import numpy as np

import dr_common as R

SIBLING = os.path.join(os.path.dirname(R.HERE), "s64_s68_directions")
sys.path.insert(0, SIBLING)
import s66c_seqfp_eval as E  # noqa: E402  复用 bootstrap/CI 口径

BASELINES = ["prior", "first_frame", "uncertainty"]
SENSITIVITY = ["model_k5"]
ARMS = ["model"] + BASELINES + SENSITIVITY


def verdict(powered, pass_auc, pass_ci, pass_holm, pass_delta, mean_auc, model_ci_lo,
            n_seq, n_pos, gate):
    """纯函数：按预注册判据给出 (status, color, reason)。便于单测，不写盘。"""
    if not powered:
        return ("PILOT_ONLY", "黄",
                "合并后仍未达功效门槛（序列 %d 或正类 %d 未达门槛），无法定论" % (n_seq, n_pos))
    if pass_auc and pass_ci and pass_holm and pass_delta:
        return ("GO", "绿",
                "功效达标（序列 %d、正类 %d）且 LOSO AUROC=%.4f 达标、Holm 优于全部基线"
                % (n_seq, n_pos, mean_auc))
    bad = []
    if not pass_auc:
        bad.append("AUROC %.4f < %.2f" % (mean_auc, gate["auroc"]))
    if not pass_ci:
        bad.append("95%%CI 下界 %s 未 > %.1f" % (R.fmt(model_ci_lo), gate["ci_lower"]))
    if not pass_delta:
        bad.append("配对 AUROC 差未全为正")
    if not pass_holm:
        bad.append("Holm 校正后未同时优于全部基线")
    return ("NO_GO", "红",
            "功效达标（序列 %d、正类 %d），但 %s —— 正式否证" % (n_seq, n_pos, "；".join(bad)))


def main():
    ap = argparse.ArgumentParser(description="方向29 功效补足：正式判据判红/绿")
    ap.add_argument("--root", default=None)
    args = ap.parse_args()
    R.exp_root(args.root)
    R.stage_banner("方向29 功效补足：合并序列正式判决")
    R.assert_config_frozen("v29_power")

    d = R.out_path("")
    z = np.load(os.path.join(d, "oof_scores.npz"), allow_pickle=False)
    build = R.jload(R.out_path("build.json"))
    y = z["y"].astype(np.int64)
    groups = np.array([str(g) for g in z["groups"]])
    seeds = [int(s) for s in z["seeds"]]
    powered = bool(build["powered"])

    scores = {}
    for seed in seeds:
        for arm in ARMS:
            key = "%s_s%d" % (arm, seed)
            if key in z.files:
                scores[(arm, seed)] = z[key].astype(np.float64)

    per = {}
    for (arm, seed), s in scores.items():
        per["%s|seed%d" % (arm, seed)] = E.boot_auroc(y, s, groups)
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
        dlt = E.paired_auroc_delta(y, scores[("model", seed)], scores[(arm, seed)], groups)
        deltas.append({"baseline": arm, "seed": seed, "delta": dlt})
        if seed == seeds[0]:
            pvals.append(dlt["p_one_sided"] if dlt["p_one_sided"] is not None else 1.0)
            names.append("model - %s" % arm)
    adj, rej = R.holm(pvals, alpha=float(R.CFGD29["gates"]["holm_alpha"]))

    best_base = max([per[k]["point"] for k in base_keys]) if base_keys else float("nan")
    mean_auc = float(np.mean(model_auc))
    gate = {"auroc": float(R.CFGD29["gates"]["auroc"]), "ci_lower": float(R.CFGD29["gates"]["ci_lower"])}
    pass_auc = bool(mean_auc >= gate["auroc"])
    pass_ci = bool(model_keys) and all(per[k]["lo"] is not None and per[k]["lo"] > gate["ci_lower"]
                                       for k in model_keys)
    pass_holm = bool(all(rej)) if rej else False
    main_delta = [x["delta"]["point"] for x in deltas if x["seed"] == seeds[0]]
    pass_delta = bool(main_delta and all(v > 0 for v in main_delta))

    status, color, reason = verdict(
        powered, pass_auc, pass_ci, pass_holm, pass_delta, mean_auc,
        model_ci["lo"], build["n_sequences"], build["n_positive"], gate)

    result = {
        "direction": "29", "stage": "stage3_eval_power", "status": status, "color": color,
        "reason": reason, "powered": powered,
        "data_definition": "merged 4 weathers official train+val",
        "power": {"n_sequences": build["n_sequences"], "n_positive": build["n_positive"],
                  "gate": R.CFGD29["power"]},
        "k": build["k"], "threshold": build["threshold"],
        "auroc": {"per_seed": model_auc, "mean": mean_auc,
                  "sd": float(np.std(model_auc, ddof=1)) if len(model_auc) > 1 else None,
                  "primary": model_ci, "baselines": per},
        "paired": deltas, "holm": {"names": names, "adjusted_p": adj, "reject": rej},
        "best_baseline_auroc": best_base,
        "gate": gate,
        "gates": {"pass_auc": pass_auc, "pass_ci": pass_ci, "pass_holm": pass_holm, "pass_delta": pass_delta},
        "k_sensitivity_note": R.CFGD29["k_sensitivity_note"],
        "boundary": ("判红/绿仅针对四天气合并域这一新数据定义，不外推为所有域；"
                     "先导接近随机且不确定性基线更强为负面信号，正式否证以本充足功效实验为准。"),
        "prereg_sha256": R.prereg_sha("v29_power"),
        "test_access": "forbidden",
    }
    R.jdump(R.out_path("eval.json"), result)
    R.decision_file("d29", result)   # 写到本实验 outputs/d29/decision.json

    lines = ["# 方向29 功效补足判决（四天气合并）", "",
             "- 状态：**%s**（颜色：%s）" % (status, color), "- 原因：%s" % reason, "",
             "## 功效", "- 序列 %d、正类 %d、达标=%s" %
             (build["n_sequences"], build["n_positive"], powered), "",
             "## LOSO AUROC", "", "| 臂 | AUROC | 95%CI |", "|---|---|---|"]
    for k in model_keys + sorted(base_keys):
        v = per[k]
        lines.append("| %s | %s | [%s, %s] |" % (k, R.fmt(v["point"]), R.fmt(v["lo"]), R.fmt(v["hi"])))
    lines += ["", "## 配对比较（seed %d）" % seeds[0], ""]
    for x in deltas:
        if x["seed"] == seeds[0]:
            lines.append("- model - %s：Δ=%s，CI [%s, %s]" %
                         (x["baseline"], R.fmt(x["delta"]["point"]),
                          R.fmt(x["delta"]["lo"]), R.fmt(x["delta"]["hi"])))
    lines += ["", "## 判据门", "- " + str(result["gates"]), "",
              "## 边界", result["boundary"]]
    with open(R.out_path("decision.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    R.log("判定：%s（颜色：%s） —— %s" % (status, color, reason))


if __name__ == "__main__":
    main()
