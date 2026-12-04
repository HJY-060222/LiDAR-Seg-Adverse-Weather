# -*- coding: utf-8 -*-
"""s29 不确定性三信号对照（玻尔 2026-12-03 §五）：副头 vs 免费基线。

在同一模型的同一批像素上比较三个误分排序信号：
  unc     副头 log-variance（学习得到的不确定性，仅 O1/A8/M01/A2 等副头模型有）
  entropy 预测熵（免费）
  msp     max softmax prob（免费，取负作为"越不确定越大"）
正样本 = 有效像素中被误分者（pred != gt, gt>0）。
指标：AUROC / AUPRC / recall@10%FPR / 选择性预测 AURC（risk-coverage 曲线下面积）。
统计：帧级 bootstrap 10000 次（seed=42），同一帧的三种子先逐帧平均再抽样；
配对差（unc−entropy、unc−msp）同样按帧配对；主要比较 Holm 校正。
输出：05_results/uncertainty_compare.csv + uncertainty_compare.json（唯一结果源供 s32 汇总）

用法：
  python s29_uncertainty_compare.py                      # 默认 O1,A8,M01,A2,B1 × 4 天气 × 3 种子
  python s29_uncertainty_compare.py --exps O1,A8 --weathers dense_fog
"""
import os, sys, json, argparse, csv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ASSETS = os.path.join(ROOT, "05_results", "assets")
RES = os.path.join(ROOT, "05_results")
N_BOOT = 10000
BOOT_SEED = 42

def frame_scores(path):
    """单帧 → (mis, dict of score arrays) 只保留有效像素。"""
    z = np.load(path)
    valid = z["mask"] & (z["gt"] > 0)
    mis = (z["pred"] != z["gt"])[valid]
    s = {"entropy": z["entropy"][valid], "msp": -z["msp"][valid]}
    if "unc" in z:
        s["unc"] = z["unc"][valid]
    return mis, s

def metrics(mis, score):
    """误分排序指标。score 越大=越不确定；正样本 = 误分像素。

    - recall@10%FPR：取最不确定的 k=10%×正确像素数 个样本判为"误分"，
      recall = 其中真实误分数 / 全部误分数（不是 precision）。
    - AURC：按置信度从高到低逐步纳入样本，risk(cov)=累计误分/已纳入数，
      AURC=∫risk dcov（越低越好；不是 1-acc 的面积）。
    """
    from sklearn.metrics import roc_auc_score, average_precision_score
    n_pos = int(mis.sum()); n = len(mis)
    if n_pos == 0 or n_pos == n:
        return dict(auroc=np.nan, auprc=np.nan, rec10fpr=np.nan, aurc=np.nan)
    auroc = roc_auc_score(mis, score)
    auprc = average_precision_score(mis, score)

    order_unc = np.argsort(-score, kind="mergesort")   # 最不确定在前
    k = max(1, int(round(0.1 * (n - n_pos))))
    rec10 = float(mis[order_unc[:k]].sum()) / n_pos

    order_cer = np.argsort(score, kind="mergesort")    # 最确定在前（覆盖顺序）
    cum_err = np.cumsum(mis[order_cer])
    cov = np.arange(1, n + 1) / n
    risk = cum_err / np.arange(1, n + 1)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    aurc = float(trapezoid(risk, cov))
    return dict(auroc=float(auroc), auprc=float(auprc), rec10fpr=float(rec10), aurc=aurc)

def bootstrap_ci(vals, seed=BOOT_SEED, n_boot=N_BOOT):
    """vals: (n_frames,) 帧级量 → 均值与 95% CI。"""
    vals = np.asarray(vals, dtype=np.float64)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(vals), size=(n_boot, len(vals)))
    boots = vals[idx].mean(axis=1)
    return float(vals.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

def paired_ci(a, b, seed=BOOT_SEED, n_boot=N_BOOT):
    """配对帧级差 a−b → 均值、CI、双侧 bootstrap p（差值分布跨零比例）。"""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    p = float(2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    p = max(p, 1.0 / n_boot)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), p

def holm(pvals):
    """Holm 逐步校正 → 校正后 p 值列表（与输入同序）。"""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * pvals[i]
        running = max(running, min(val, 1.0))
        adj[i] = running
    return adj

def main():
    ap = argparse.ArgumentParser(description="不确定性三信号对照")
    ap.add_argument("--exps", default="O1,A8,M01,A2,B1")
    ap.add_argument("--seeds", default="42,123,2024")
    ap.add_argument("--weathers", default="dense_fog,snow,rain,light_fog")
    args = ap.parse_args()
    exps = [e.strip() for e in args.exps.split(",") if e.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    weathers = [w.strip() for w in args.weathers.split(",") if w.strip()]

    rows, pairs = [], []   # pairs: 主要比较（unc−entropy, unc−msp 的 AUROC/AUPRC）
    for exp in exps:
        for w in weathers:
            # 收集 (seed, frame) → 逐帧指标
            per = {}   # signal -> list per (seed, frame)
            avail_seeds = []
            for s in seeds:
                d = os.path.join(ASSETS, f"{exp}_s{s}", w)
                ix = os.path.join(d, "index.csv")
                if not os.path.exists(ix):
                    continue
                avail_seeds.append(s)
                files = [r[3] for r in csv.reader(open(ix, encoding="utf-8-sig"))][1:]
                for fn in files:
                    mis, sc = frame_scores(os.path.join(d, fn))
                    for sig, arr in sc.items():
                        per.setdefault(sig, {})[(s, fn)] = metrics(mis, arr)
            if not avail_seeds:
                print(f"  [warn] {exp}/{w} 无资产，跳过"); continue
            for sig, m in per.items():
                # 先对三种子逐帧平均 → 帧级序列
                keys = sorted(m.keys())
                by_frame = {}
                for (s, fn) in keys:
                    by_frame.setdefault(fn, []).append(m[(s, fn)])
                for metric in ("auroc", "auprc", "rec10fpr", "aurc"):
                    vals = np.array([np.nanmean([by_frame[fn][i][metric] for i in range(len(by_frame[fn]))])
                                     for fn in sorted(by_frame)])
                    mean, lo, hi = bootstrap_ci(vals)
                    rows.append(dict(exp=exp, weather=w, signal=sig, n_seeds=len(avail_seeds),
                                     n_frames=len(vals), metric=metric,
                                     mean=round(mean, 5), ci_lo=round(lo, 5), ci_hi=round(hi, 5)))
            # 主要比较：unc − entropy / unc − msp（AUROC 与 AURC），按帧配对
            if "unc" in per:
                for sig2 in ("entropy", "msp"):
                    for metric in ("auroc", "aurc"):
                        keys = sorted(set(per["unc"]) & set(per[sig2]))
                        if not keys:
                            continue
                        by_frame = {}
                        for k in keys:
                            by_frame.setdefault(k[1], []).append(k)
                        a = np.array([np.nanmean([per["unc"][k][metric] for k in by_frame[fn]]) for fn in sorted(by_frame)])
                        b = np.array([np.nanmean([per[sig2][k][metric] for k in by_frame[fn]]) for fn in sorted(by_frame)])
                        d, lo, hi, p = paired_ci(a, b)
                        pairs.append(dict(exp=exp, weather=w, comparison=f"unc-{sig2}",
                                          metric=metric, delta=round(d, 5),
                                          ci_lo=round(lo, 5), ci_hi=round(hi, 5), p_raw=p))

    # Holm 校正：主要比较 = 全部 unc-vs-free 的 AUROC 差
    main_idx = [i for i, p in enumerate(pairs) if p["metric"] == "auroc"]
    adj = holm([pairs[i]["p_raw"] for i in main_idx])
    for j, i in enumerate(main_idx):
        pairs[i]["p_holm"] = round(adj[j], 6)

    outp = os.path.join(RES, "uncertainty_compare.csv")
    with open(outp, "w", newline="", encoding="utf-8-sig") as f:
        w_ = csv.DictWriter(f, fieldnames=["exp", "weather", "signal", "n_seeds", "n_frames",
                                           "metric", "mean", "ci_lo", "ci_hi"])
        w_.writeheader(); w_.writerows(rows)
    outj = os.path.join(RES, "uncertainty_compare.json")
    json.dump({"n_boot": N_BOOT, "boot_seed": BOOT_SEED, "unit": "frame",
               "main_comparisons_holm": pairs, "all_metrics": rows},
              open(outj, "w"), indent=1, ensure_ascii=False)
    print(f"指标 {len(rows)} 行 -> {outp}")
    print(f"主要比较 {len(pairs)} 项（AUROC 已 Holm）-> {outj}")
    for p in pairs:
        if p["metric"] == "auroc":
            print(f"  {p['exp']:4s}/{p['weather']:10s} {p['comparison']:12s} "
                  f"ΔAUROC={p['delta']:+.4f} CI[{p['ci_lo']:+.4f},{p['ci_hi']:+.4f}] p_holm={p.get('p_holm')}")

if __name__ == "__main__":
    main()
