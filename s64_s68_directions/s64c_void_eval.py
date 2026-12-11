# -*- coding: utf-8 -*-
"""方向二十七 阶段3（评估与判据）：s64c_void_eval.py

唯一主终点：人工金标上的宏 F1（序列块 bootstrap 10000 次，ddof=1）。
辅助：银标一致性、Cohen kappa、KITTI 晴天特异性。

判据（预注册）：
  Go = 每个金标天气的宏 F1 相对最优基线配对提升 >= 0.05 且 95% CI 下界 > 0，
       三种子方向一致；且 KITTI 特异性 >= 0.9；且 kappa >= 0.4。
  金标未回填 -> GOLD_PENDING（不出定量结论，只给银标侧辅助数）。
  kappa < 0.4 -> 结论收窄为"启发式银标上的蒸馏复现"，不做类型判别的物理断言。

用法：把 gold_template.csv 复制为 gold_labels.csv，两位标注者分别填 annotatorA/B
（填 shadow / attenuation），分歧填 arbitrated，再跑本脚本。
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C           # noqa: E402

D27 = C.CFG["d27"]
LABEL_MAP = {
    "shadow": 0, "occlusion": 0, "遮挡": 0, "阴影": 0, "遮挡阴影": 0, "0": 0,
    "attenuation": 1, "weather": 1, "衰减": 1, "衰减空洞": 1, "1": 1,
}


def parse_label(v):
    if v is None:
        return None
    s = str(v).strip().lower()
    if not s:
        return None
    return LABEL_MAP.get(s, None)


def load_gold(path):
    rows = C.read_csv(path)
    rec = []
    for r in rows:
        a = parse_label(r.get("annotatorA"))
        b = parse_label(r.get("annotatorB"))
        arb = parse_label(r.get("arbitrated"))
        if arb is not None:
            final, how = arb, "arbitrated"
        elif a is not None and b is not None and a == b:
            final, how = a, "agreed"
        else:
            final, how = None, "unresolved"
        rec.append({"weather": r.get("weather"), "frame_id": r.get("frame_id"),
                    "unit_id": int(float(r.get("unit_id"))), "a": a, "b": b, "arb": arb,
                    "final": final, "how": how})
    return rec


def kappa_of(rec):
    a = [r["a"] for r in rec if r["a"] is not None and r["b"] is not None]
    b = [r["b"] for r in rec if r["a"] is not None and r["b"] is not None]
    if not a:
        return float("nan"), 0
    return C.cohen_kappa(np.array(a), np.array(b), labels=(0, 1))


def load_preds(d27_dir):
    out = []
    for seed in C.SEEDS:
        p = os.path.join(d27_dir, "preds_s%d.npz" % seed)
        if not os.path.exists(p):
            raise RuntimeError("缺少 %s，请先跑 s64b_void_train.py" % os.path.basename(p))
        with np.load(p, allow_pickle=False) as z:
            out.append({"seed": seed,
                        "score_val": z["score_val"], "score_kitti": z["score_kitti"],
                        "key_val": [str(k) for k in z["key_val"]],
                        "key_kitti": [str(k) for k in z["key_kitti"]],
                        "rule_val": z["rule_val"], "rule_kitti": z["rule_kitti"],
                        "intensity_val": z["intensity_val"], "intensity_kitti": z["intensity_kitti"]})
    return out


def main():
    ap = argparse.ArgumentParser(description="方向二十七 阶段3：金标评估与判据")
    ap.add_argument("--root", default=None)
    ap.add_argument("--gold", default=None, help="回填后的金标 CSV（默认 outputs/d27/gold_labels.csv）")
    args = ap.parse_args()
    C.exp_root(args.root)
    C.stage_banner("方向二十七 阶段3：金标评估与 Go/No-Go")

    d = C.out_path("d27")
    gold_path = args.gold or os.path.join(d, "gold_labels.csv")
    preds = load_preds(d)
    va_rows = C.read_csv(os.path.join(d, "cells_val.csv"))
    key_to_row = {"%s|%s|%s" % (r["weather"], r["frame_id"], r["unit_id"]): r for r in va_rows}
    seq_by_key = {"%s|%s|%s" % (r["weather"], r["frame_id"], r["unit_id"]): r["seq"] for r in va_rows}

    # ---------- KITTI 特异性（无金标也可算） ----------
    # 规则侧用"总体标签比例"（全量扫描统计），模型侧用均匀抽样单元；两者都是自然分布下的比例。
    man = C.jload(os.path.join(d, "manifest.json"))
    pop = {"units": 0, "by_label": {"shadow": 0, "attenuation": 0, "ambiguous": 0}}
    for blk in man.get("kitti", []):
        if "kitti_population" in blk:
            pop = blk["kitti_population"]
    pop_total = int(pop.get("units") or 0)
    rule_rate_pop = (pop["by_label"]["attenuation"] / pop_total) if pop_total else float("nan")

    spec = {}
    for seed_pred in preds:
        rk = np.asarray(seed_pred["rule_kitti"], dtype=np.int64)
        sk = np.asarray(seed_pred["score_kitti"], dtype=np.float64)
        ok = rk >= 0
        rate_rule_sample = float((rk[ok] == 1).mean()) if ok.any() else float("nan")
        rate_model = float((sk >= 0.5).mean()) if len(sk) else float("nan")
        spec[seed_pred["seed"]] = {"kitti_cells_sampled": int(len(sk)),
                                   "kitti_population_units": pop_total,
                                   "attenuation_rate_rule_sample": rate_rule_sample,
                                   "attenuation_rate_rule_population": rule_rate_pop,
                                   "attenuation_rate_model": rate_model,
                                   "specificity_rule": 1.0 - rule_rate_pop if np.isfinite(rule_rate_pop) else None,
                                   "specificity_model": 1.0 - rate_model if np.isfinite(rate_model) else None}
    spec_min = min((min(v["specificity_rule"], v["specificity_model"])
                    for v in spec.values()), default=float("nan"))

    # ---------- 银标侧辅助（与规则对比只作诊断，不作证据） ----------
    aux = {}
    for weather in D27["weathers"]:
        idx = [i for i, r in enumerate(va_rows) if r["weather"] == weather
               and str(r["heuristic_label"]) in ("shadow", "attenuation")]
        if not idx:
            continue
        y = np.array([0 if va_rows[i]["heuristic_label"] == "shadow" else 1 for i in idx], dtype=np.int64)
        g = [seq_by_key["%s|%s|%s" % (va_rows[i]["weather"], va_rows[i]["frame_id"], va_rows[i]["unit_id"])]
             for i in idx]
        f1_seeds = []
        for sp in preds:
            sc = np.asarray(sp["score_val"], dtype=np.float64)[idx]
            f1_seeds.append(C.macro_f1(C.cm2(y, (sc >= 0.5).astype(np.int64), 2)))
        aux[weather] = {"n_cells": len(idx),
                        "model_silver_macro_f1": C.mean_pm_sd(f1_seeds),
                        "note": "银标即规则生成的标签，规则侧恒为 1.0，故此列只作蒸馏保真度诊断"}

    # ---------- 金标 ----------
    if not os.path.exists(gold_path):
        decision = {
            "direction": "27", "status": "GOLD_PENDING",
            "reason": "人工金标文件不存在：%s。预注册的唯一主终点依赖人工金标，未回填不出定量结论。"
                      % os.path.relpath(gold_path, HERE),
            "kitti_specificity": spec, "kitti_specificity_min": spec_min,
            "silver_auxiliary": aux,
            "next": "复制 gold_template.csv 为 gold_labels.csv，双人盲标 + 仲裁后重跑本脚本（s64a/b 不必重跑）",
        }
        C.jdump(os.path.join(d, "gold_metrics.json"), decision)
        C.decision_file("d27", decision)
        _write_md(d, decision, None)
        C.log("GOLD_PENDING：缺 %s" % gold_path)
        return

    rec = load_gold(gold_path)
    kap, n_pair = kappa_of(rec)
    labeled = [r for r in rec if r["final"] is not None]
    unresolved = [r for r in rec if r["final"] is None and (r["a"] is not None or r["b"] is not None)]
    C.log("金标：总 %d，可用 %d，分歧未仲裁 %d，双人已填 %d，kappa=%.4f" %
          (len(rec), len(labeled), len(unresolved), n_pair, kap))

    if len(labeled) < 10:
        decision = {"direction": "27", "status": "GOLD_PENDING",
                    "reason": "可用金标仅 %d 条（<10），不足以做序列块 bootstrap" % len(labeled),
                    "kappa": kap, "n_labeled": len(labeled),
                    "kitti_specificity": spec, "kitti_specificity_min": spec_min,
                    "silver_auxiliary": aux}
        C.jdump(os.path.join(d, "gold_metrics.json"), decision)
        C.decision_file("d27", decision)
        _write_md(d, decision, None)
        return

    # 只在金标天气上做主要比较
    weathers = [w for w in D27["gold"]["weathers"] if any(r["weather"] == w and r["final"] is not None for r in labeled)]
    rows_out = []
    per_weather = {}
    deltas_for_holm, names_for_holm = [], []
    for weather in weathers:
        sel = [r for r in labeled if r["weather"] == weather]
        if len(sel) < 10:
            C.log("[warn] %s 金标仅 %d 条，跳过" % (weather, len(sel)))
            continue
        keys = ["%s|%s|%d" % (r["weather"], r["frame_id"], r["unit_id"]) for r in sel]
        if any(k not in key_to_row for k in keys):
            raise RuntimeError("%s 有金标单元不在 cells_val.csv 中（单元表变了？请重跑 s64a/b）" % weather)
        y = np.array([r["final"] for r in sel], dtype=np.int64)
        g = np.array([seq_by_key[k] for k in keys])
        pos = {"%s|%s|%s" % (r["weather"], r["frame_id"], r["unit_id"]): i for i, r in enumerate(va_rows)}
        vidx = np.array([pos[k] for k in keys], dtype=np.int64)
        rule = np.array([int(key_to_row[k]["heuristic_label"] == "attenuation") for k in keys], dtype=np.int64)
        f_rule = C.macro_f1(C.cm2(y, rule, 2))

        # 最优基线只用 seed42 的点估计选定，之后三种子共用同一基线（避免按种子挑对照）
        sp0 = preds[0]
        sc0 = np.asarray(sp0["score_val"], dtype=np.float64)[vidx]
        pi0 = np.asarray(sp0["intensity_val"], dtype=np.int64)[vidx]
        ok_i0 = pi0 >= 0
        # 两条基线在同一批单元（强度基线可用的那批）上比，避免"少算的那条显得更好"
        f_int0 = C.macro_f1(C.cm2(y[ok_i0], pi0[ok_i0], 2)) if ok_i0.sum() >= 10 else float("nan")
        f_rule0 = C.macro_f1(C.cm2(y[ok_i0], rule[ok_i0], 2)) if ok_i0.sum() >= 10 else float("nan")
        base_name = "intensity" if (np.isfinite(f_int0) and f_int0 > f_rule0) else "rule"

        model_f1, inten_f1 = [], []
        auprc_seeds, kappa_seeds = [], []
        seed_deltas = []
        primary = None
        n_eval = 0
        for sp in preds:
            sc = np.asarray(sp["score_val"], dtype=np.float64)[vidx]
            pred_m = (sc >= 0.5).astype(np.int64)
            pred_i = np.asarray(sp["intensity_val"], dtype=np.int64)[vidx]
            base_pred = pred_i if base_name == "intensity" else rule
            # 两侧用同一批单元比较（强度基线在 it_shoulder 缺失处无预测，不能只让基线少算）
            bk = base_pred >= 0
            y_e, g_e = y[bk], g[bk]
            pm_e, pb_e = pred_m[bk], base_pred[bk]
            n_eval = int(bk.sum())
            f_m = C.macro_f1(C.cm2(y_e, pm_e, 2))
            ok_i = pred_i >= 0
            f_i = C.macro_f1(C.cm2(y[ok_i], pred_i[ok_i], 2)) if ok_i.sum() >= 10 else float("nan")
            model_f1.append(f_m)
            inten_f1.append(f_i)
            auprc_seeds.append(C.average_precision(y_e, sc[bk]))
            kappa_seeds.append(C.cohen_kappa(rule[bk], pm_e)[0])
            seqs = sorted(set(g_e.tolist()))
            m_by_seq = [C.cm2(y_e[g_e == s], pm_e[g_e == s], 2) for s in seqs]
            b_by_seq = [C.cm2(y_e[g_e == s], pb_e[g_e == s], 2) for s in seqs]
            dlt = C.boot_paired_metric_delta(m_by_seq, b_by_seq, C.macro_f1)
            seed_deltas.append(dlt)
            if sp["seed"] == C.SEEDS[0]:
                primary = {"delta": dlt, "model_f1": f_m,
                           "baseline_f1": C.macro_f1(np.sum(b_by_seq, axis=0)),
                           "baseline": base_name, "model_ci": C.boot_metric_ci(m_by_seq, C.macro_f1),
                           "baseline_ci": C.boot_metric_ci(b_by_seq, C.macro_f1)}

        d_primary = primary["delta"]["point"]
        per_weather[weather] = {
            "n_cells": int(len(y)), "n_sequences": int(len(set(g.tolist()))),
            "class_balance": {"shadow": int((y == 0).sum()), "attenuation": int((y == 1).sum())},
            "model_macro_f1": C.mean_pm_sd(model_f1),
            "intensity_macro_f1": C.mean_pm_sd(inten_f1),
            "rule_macro_f1": f_rule,
            "auprc": C.mean_pm_sd(auprc_seeds),
            "kappa_model_vs_silver": C.mean_pm_sd(kappa_seeds),
            "best_baseline": base_name,
            "primary_seed42": primary,
            "paired_delta_all_seeds": seed_deltas,
            "delta_mean_over_seeds": float(np.nanmean([d["point"] for d in seed_deltas])),
            "all_seeds_positive": bool(all(d["point"] is not None and d["point"] > 0 for d in seed_deltas)),
            "p_one_sided": primary["delta"].get("p_one_sided"),
        }
        deltas_for_holm.append(primary["delta"].get("p_one_sided") if primary["delta"].get("p_one_sided") is not None else 1.0)
        names_for_holm.append(weather)
        rows_out.append({"weather": weather, "n_cells": len(y),
                         "model_f1": C.fmt(per_weather[weather]["model_macro_f1"]["mean"]),
                         "model_sd": C.fmt(per_weather[weather]["model_macro_f1"]["sd"]),
                         "rule_f1": C.fmt(per_weather[weather]["rule_macro_f1"]),
                         "intensity_f1": C.fmt(per_weather[weather]["intensity_macro_f1"]["mean"]),
                         "auprc": C.fmt(per_weather[weather]["auprc"]["mean"]),
                         "kappa_vs_silver": C.fmt(per_weather[weather]["kappa_model_vs_silver"]["mean"]),
                         "best_baseline": base_name,
                         "delta_seed42": C.fmt(d_primary),
                         "ci_lo": C.fmt(primary["delta"]["lo"]),
                         "ci_hi": C.fmt(primary["delta"]["hi"]),
                         "all_seeds_positive": per_weather[weather]["all_seeds_positive"]})
        C.log("  %-10s n=%4d 模型F1=%.4f±%.4f 规则=%.4f 强度=%.4f delta=%+.4f [%s, %s]" %
              (weather, len(y), per_weather[weather]["model_macro_f1"]["mean"],
               C.nanify(per_weather[weather]["model_macro_f1"]["sd"]),
               per_weather[weather]["rule_macro_f1"],
               C.nanify(per_weather[weather]["intensity_macro_f1"]["mean"]),
               d_primary, C.fmt(primary["delta"]["lo"]), C.fmt(primary["delta"]["hi"])))

    adj, rej = C.holm(deltas_for_holm) if deltas_for_holm else ([], [])
    # rej 与 names_for_holm（= 各天气遍历顺序）一一对应；映射回天气便于门控取用
    holm_by_weather = dict(zip(names_for_holm, rej))
    C.write_csv(os.path.join(d, "evidence.csv"), rows_out,
                ["weather", "n_cells", "model_f1", "model_sd", "rule_f1", "intensity_f1",
                 "auprc", "kappa_vs_silver", "best_baseline", "delta_seed42", "ci_lo", "ci_hi",
                 "all_seeds_positive"])

    gates = {"macro_f1_gain": D27["gates"]["macro_f1_gain"],
             "kitti_specificity": D27["gates"]["kitti_specificity"],
             "min_kappa": D27["gold"]["min_kappa"],
             "holm_alpha": D27["gates"]["holm_alpha"]}

    def _seed_ci_all_positive(w):
        """三种子配对差的 95%CI 下界均 >0（不能只查 seed42）。"""
        ds = w.get("paired_delta_all_seeds", [])
        return bool(ds) and all(d.get("lo") is not None and d["lo"] > 0 for d in ds)

    pass_gain = bool(per_weather) and all(
        (w["delta_mean_over_seeds"] >= gates["macro_f1_gain"]
         and _seed_ci_all_positive(w)
         and w["all_seeds_positive"]
         and holm_by_weather.get(wx, False))
        for wx, w in per_weather.items())
    pass_spec = bool(np.isfinite(spec_min) and spec_min >= gates["kitti_specificity"])
    pass_kappa = bool(np.isfinite(kap) and kap >= gates["min_kappa"])

    if not per_weather:
        status, reason = "INCONCLUSIVE", "金标可用单元不足以覆盖任何天气"
    elif pass_gain and pass_spec and pass_kappa:
        status, reason = "GO", "金标宏F1 相对最优基线配对提升达标、KITTI 特异性达标、kappa 达标"
    elif not pass_kappa:
        status, reason = "NARROWED", ("双人金标 Cohen kappa=%.3f < %.1f：按预注册收窄为"
                                      "'启发式银标上的蒸馏复现'，不做类型判别的物理断言" %
                                      (kap, gates["min_kappa"]))
    else:
        bad = []
        if not pass_gain:
            bad.append("金标宏F1 未达 +%.2f/CI 下界>0/三种子同向" % gates["macro_f1_gain"])
        if not pass_spec:
            bad.append("KITTI 晴天特异性 %.3f < %.2f" % (spec_min, gates["kitti_specificity"]))
        status, reason = "NO_GO", "；".join(bad)

    decision = {
        "direction": "27", "status": status, "reason": reason,
        "gates": {"pass_gain": pass_gain, "pass_specificity": pass_spec, "pass_kappa": pass_kappa,
                  "thresholds": gates},
        "kappa": kap, "n_gold_labeled": len(labeled), "n_unresolved": len(unresolved),
        "per_weather": per_weather,
        "holm": {"names": names_for_holm, "adjusted_p": adj, "reject": rej,
                 "alpha": gates["holm_alpha"],
                 "note": "p 值来自配对块 bootstrap 单侧检验 P(delta<=0)（delta=模型F1-基线F1，越大越好）；"
                         "Holm 校正后须全部拒绝才计入 GO"},
        "kitti_specificity": spec, "kitti_specificity_min": spec_min,
        "silver_auxiliary": aux,
        "evidence_csv": os.path.relpath(os.path.join(d, "evidence.csv"), HERE),
        "stage4_confirmation": ("预注册阶段4（dense_fog 确认集，test_once）只在 GO 且另发书面授权后"
                                "执行一次；本脚本全程不访问 test"),
        "test_access": "forbidden",
        "files": C.db_sha(gold_path, os.path.join(d, "cells_val.csv")),
    }
    C.jdump(os.path.join(d, "gold_metrics.json"), decision)
    C.decision_file("d27", decision)
    _write_md(d, decision, per_weather)
    C.log("判定：%s —— %s" % (status, reason))


def _write_md(d, decision, per_weather):
    lines = ["# 方向二十七 判决（单帧空洞类型判别）", "",
             "- 状态：**%s**" % decision.get("status"),
             "- 原因：%s" % decision.get("reason"), "",
             "## 门槛", ""]
    for k, v in (decision.get("gates", {}) or {}).items():
        lines.append("- %s: %s" % (k, v))
    if per_weather:
        lines += ["", "## 逐天气（人工金标）", "",
                  "| 天气 | 金标单元 | 模型宏F1(三种子) | 规则基线 | 强度基线 | 最优基线 | Δ(seed42) | 95%CI |",
                  "|---|---|---|---|---|---|---|---|"]
        for w, v in per_weather.items():
            m = v["model_macro_f1"]
            p = v["primary_seed42"]
            lines.append("| %s | %d | %s ± %s | %s | %s | %s | %s | [%s, %s] |" % (
                w, v["n_cells"], C.fmt(m["mean"]), C.fmt(m["sd"]), C.fmt(v["rule_macro_f1"]),
                C.fmt(v["intensity_macro_f1"]["mean"]), v["best_baseline"],
                C.fmt(p["delta"]["point"]), C.fmt(p["delta"]["lo"]), C.fmt(p["delta"]["hi"])))
    ks = decision.get("kitti_specificity_min")
    lines += ["", "## KITTI 晴天特异性", "", "- 最小值（规则/模型取小）：%s" % C.fmt(ks), ""]
    if per_weather:
        lines += ["- 模型 AUPRC（金标，三种子）：%s" %
                  "；".join("%s %s" % (w, C.fmt(v["auprc"]["mean"])) for w, v in per_weather.items()),
                  "- 模型 vs 银标 Cohen kappa：%s" %
                  "；".join("%s %s" % (w, C.fmt(v["kappa_model_vs_silver"]["mean"]))
                           for w, v in per_weather.items()), ""]
    if decision.get("silver_auxiliary"):
        lines += ["## 银标侧辅助（不作证据）", ""]
        for w, v in decision["silver_auxiliary"].items():
            lines.append("- %s：n=%d，模型在银标上的宏F1=%s（规则侧恒 1.0）" %
                         (w, v["n_cells"], C.fmt(v["model_silver_macro_f1"]["mean"])))
    with open(os.path.join(d, "decision.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
