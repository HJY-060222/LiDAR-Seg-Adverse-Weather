# -*- coding: utf-8 -*-
"""s32 门3 结果封箱：生成唯一结果源（玻尔 2026-12-03 §六）。

产出 6 个文件到 05_results/final/（正文、表格、图片只允许从这组文件取数，禁止手抄）：
  data_audit.json        数据审计（投影诊断 + 划分清单哈希 + 单元测试结论）
  split_manifest.csv     frame_id, sequence_id, split, weather, sha256（全部帧）
  run_manifest.csv       每个 run 的配置摘要 + 代码/配置哈希 + 最佳 val + epoch 数
  final_frame_metrics.csv 逐帧 mIoU/F1 长表（来自 frame_ious/*.npy）
  final_results.csv      每配置×天气 均值±SD(ddof=1) + 主要比较配对 CI + Holm
  final_statistics.json  统计规则 + 全部汇总（机器可读唯一真源）

主要比较（预注册，限这几项，其余一律标探索性）：
  B2c−B1（两阶段滤波收益）、O1−B1（完整方法）、A8−B2c（跨方法对照）
配对单位=同一测试帧；三种子先逐帧平均再 bootstrap 10000 次（seed=42）。
口径：CI 跨零写"证据不足"，不写"证明无差异"。

用法：
  python s32_freeze_results.py                 # 全量重建
  python s32_freeze_results.py --exps B1,B2c,O1,A8,B5,B3,M01,A1,A2,A3,SALSA
"""
import os, sys, json, csv, glob, argparse, hashlib, time, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = os.path.join(ROOT, "04_runs")
RES = os.path.join(ROOT, "05_results")
SPLITS = os.path.join(ROOT, "02_processed", "splits")
FINAL = os.path.join(RES, "final")
N_BOOT = 10000
BOOT_SEED = 42
MAIN_PAIRS = [("B2c", "B1"), ("O1", "B1"), ("A8", "B2c")]

def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def bootstrap_paired(a, b, seed=BOOT_SEED, n_boot=N_BOOT):
    d = a - b
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    p = float(2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), max(p, 1 / n_boot)

def holm(pvals):
    m = len(pvals); order = np.argsort(pvals); adj = [0.0] * m; running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min((m - rank) * pvals[i], 1.0)); adj[i] = running
    return adj

def build_data_audit():
    audit = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": {}}
    # 投影诊断
    pdiag = os.path.join(ROOT, "02_processed", "projection_signature.json")
    if os.path.exists(pdiag):
        audit["checks"]["projection"] = json.load(open(pdiag, encoding="utf-8"))
    # 划分清单哈希
    man_hash = {}
    for mj in sorted(glob.glob(os.path.join(SPLITS, "*_manifest.json"))):
        man_hash[os.path.basename(mj)] = sha256_of(mj)
    audit["checks"]["split_manifests_sha256"] = man_hash
    shap = os.path.join(ROOT, "06_archive", "splits_manifest_official.sha256")
    if os.path.exists(shap):
        audit["checks"]["splits_freeze_sha256_file"] = open(shap, encoding="gbk", errors="replace").read().strip()
    # 单元测试结论（约定：跑完 s25 后写一个标记文件）
    mark = os.path.join(RES, "unit_tests_passed.txt")
    audit["checks"]["unit_tests"] = open(mark, encoding="utf-8").read().strip() if os.path.exists(mark) else "未运行"
    return audit

def build_split_manifest():
    rows = []
    for mj in sorted(glob.glob(os.path.join(SPLITS, "*_manifest.json"))):
        weather = os.path.basename(mj).replace("_manifest.json", "")
        try:
            man = json.load(open(mj, encoding="utf-8"))
        except Exception:
            continue
        if isinstance(man, dict):
            frames = man.get("frames", [])
        elif isinstance(man, list):
            frames = man
        else:
            frames = []
        for f in frames:
            rows.append(dict(weather=weather, frame_id=f.get("frame_id", ""),
                             sequence_id=f.get("sequence_id", ""), split=f.get("split", ""),
                             sha256=f.get("sha256", "")))
    return rows

def build_run_manifest(exps_filter):
    rows = []
    for cfgp in sorted(glob.glob(os.path.join(RUNS, "*", "config.yaml"))):
        run_dir = os.path.dirname(cfgp)
        name = os.path.basename(run_dir)
        try:
            cfg = json.load(open(cfgp, encoding="utf-8"))
        except Exception:
            continue
        exp = name.rsplit("_s", 1)[0]
        if exps_filter and exp not in exps_filter:
            continue
        logp = os.path.join(run_dir, "log.csv")
        n_ep, best = 0, np.nan
        if os.path.exists(logp):
            ls = open(logp).read().strip().splitlines()
            n_ep = max(0, len(ls) - 1)
            if n_ep:
                best = max(float(r.split(",")[2]) for r in ls[1:])
        sig = {}
        sp = os.path.join(run_dir, "run_signature.json")
        if os.path.exists(sp):
            s = json.load(open(sp, encoding="utf-8"))
            sig = {"config_sha256": s.get("config_sha256", ""), "code_sha256": s.get("code_sha256", "")}
        rows.append(dict(run=name, exp_id=cfg.get("exp_id", exp), seed=cfg.get("seed", ""),
                         weathers=";".join(cfg.get("weathers", [])), params_M=cfg.get("params_M", ""),
                         prefilter=cfg.get("prefilter", ""), aug=cfg.get("aug", ""),
                         use_wads=cfg.get("use_wads", ""), use_unc=cfg.get("use_uncertainty_head", ""),
                         use_conf=cfg.get("use_conf_weight", ""), sim_aug=cfg.get("sim_aug", ""),
                         use_pretrained=cfg.get("use_pretrained", ""),
                         epochs_run=n_ep, best_val_miou=round(best, 5) if best == best else "",
                         best_pth_sha256=sha256_of(os.path.join(run_dir, "best.pth"))
                         if os.path.exists(os.path.join(run_dir, "best.pth")) else "", **sig))
    return rows

def build_frame_metrics():
    rows = []
    pat = re.compile(r"^(?P<exp>.+?)_s(?P<seed>\d+)_(?P<weather>.+)$")
    for npy in sorted(glob.glob(os.path.join(RES, "frame_ious", "*.npy"))):
        base = os.path.basename(npy)[:-4]
        m = pat.match(base)
        if not m:
            print(f"[warn] 无法解析 frame_ious 文件名: {base}")
            continue
        exp = m.group("exp"); seed = int(m.group("seed")); weather = m.group("weather")
        arr = np.load(npy)
        for i, (mi, f1) in enumerate(arr):
            rows.append(dict(exp_id=exp, seed=int(seed), weather=weather, frame=i,
                             miou=round(float(mi), 6), f1=round(float(f1), 6) if f1 == f1 else ""))
    return rows

def build_final_results(frame_rows):
    """每配置×天气 均值±SD(ddof=1)（三种子）+ 主要比较配对 CI + Holm。"""
    from collections import defaultdict
    by = defaultdict(list)
    for r in frame_rows:
        by[(r["exp_id"], r["weather"])].append((r["seed"], r["miou"]))
    out = []
    for (exp, w), vals in sorted(by.items()):
        per_seed = defaultdict(list)
        for s, v in vals:
            per_seed[s].append(v)
        seed_means = [float(np.mean(v)) for _, v in sorted(per_seed.items())]
        if len(seed_means) >= 2:
            sd = float(np.std(seed_means, ddof=1))
        else:
            sd = np.nan
        out.append(dict(exp_id=exp, weather=w, n_seeds=len(seed_means),
                        miou_mean=round(float(np.mean(seed_means)), 5),
                        miou_sd=round(sd, 5) if sd == sd else ""))
    # 主要比较：需要逐帧×种子对齐 → 回到 frame_rows
    comp_rows = []
    pvals = []
    for a, b in MAIN_PAIRS:
        for w in sorted({r["weather"] for r in frame_rows}):
            A = {(r["seed"], r["frame"]): r["miou"] for r in frame_rows if r["exp_id"] == a and r["weather"] == w}
            B = {(r["seed"], r["frame"]): r["miou"] for r in frame_rows if r["exp_id"] == b and r["weather"] == w}
            keys = sorted(set(A) & set(B))
            if len(keys) < 10:
                continue
            # 三种子逐帧平均 → 帧级差
            by_frame = {}
            for k in keys:
                by_frame.setdefault(k[1], []).append(k)
            fa = np.array([np.mean([A[k] for k in by_frame[f]]) for f in sorted(by_frame)])
            fb = np.array([np.mean([B[k] for k in by_frame[f]]) for f in sorted(by_frame)])
            d, lo, hi, p = bootstrap_paired(fa, fb)
            comp_rows.append(dict(comparison=f"{a}-{b}", weather=w, delta=round(d, 5),
                                  ci_lo=round(lo, 5), ci_hi=round(hi, 5), p_raw=round(p, 6),
                                  p_holm="", verdict="显著" if (lo > 0 or hi < 0) else "证据不足",
                                  n_frames=len(fa)))
            pvals.append(p)
    adj = holm(pvals) if pvals else []
    idx = 0
    for r in comp_rows:
        if r["p_raw"] != "" and idx < len(adj):
            r["p_holm"] = round(adj[idx], 6); idx += 1
    return out, comp_rows

def main():
    ap = argparse.ArgumentParser(description="门3 结果封箱")
    ap.add_argument("--exps", default="", help="只汇总这些配置（逗号分隔），默认全部")
    args = ap.parse_args()
    os.makedirs(FINAL, exist_ok=True)
    exps_filter = set(e.strip() for e in args.exps.split(",") if e.strip())

    audit = build_data_audit()
    json.dump(audit, open(os.path.join(FINAL, "data_audit.json"), "w"), indent=1, ensure_ascii=False)

    sm = build_split_manifest()
    with open(os.path.join(FINAL, "split_manifest.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w_ = csv.DictWriter(f, fieldnames=["weather", "frame_id", "sequence_id", "split", "sha256"])
        w_.writeheader(); w_.writerows(sm)

    rm = build_run_manifest(exps_filter)
    if rm:
        with open(os.path.join(FINAL, "run_manifest.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w_ = csv.DictWriter(f, fieldnames=list(rm[0].keys()))
            w_.writeheader(); w_.writerows(rm)

    fm = build_frame_metrics()
    if exps_filter:
        fm = [r for r in fm if r["exp_id"] in exps_filter]
    with open(os.path.join(FINAL, "final_frame_metrics.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w_ = csv.DictWriter(f, fieldnames=["exp_id", "seed", "weather", "frame", "miou", "f1"])
        w_.writeheader(); w_.writerows(fm)

    fr, comp = build_final_results(fm)
    with open(os.path.join(FINAL, "final_results.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w_ = csv.DictWriter(f, fieldnames=["exp_id", "weather", "n_seeds", "miou_mean", "miou_sd"])
        w_.writeheader(); w_.writerows(fr)
    with open(os.path.join(FINAL, "main_comparisons.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w_ = csv.DictWriter(f, fieldnames=["comparison", "weather", "delta", "ci_lo", "ci_hi",
                                           "p_raw", "p_holm", "verdict", "n_frames"])
        w_.writeheader(); w_.writerows(comp)

    json.dump({
        "rules": {"seeds": [42, 123, 2024], "sd_ddof": 1, "unit": "frame",
                  "n_bootstrap": N_BOOT, "boot_seed": BOOT_SEED,
                  "main_pairs": MAIN_PAIRS, "correction": "Holm",
                  "ci_cross_zero_verdict": "证据不足"},
        "results": fr, "main_comparisons": comp,
        "unit_tests": audit["checks"].get("unit_tests", ""),
    }, open(os.path.join(FINAL, "final_statistics.json"), "w"), indent=1, ensure_ascii=False)

    print(f"唯一结果源 -> {FINAL}")
    print(f"  split_manifest {len(sm)} 行 | run_manifest {len(rm)} 行 | frame_metrics {len(fm)} 行")
    print(f"  final_results {len(fr)} 行 | 主要比较 {len(comp)} 项（已 Holm）")
    for c in comp:
        print(f"  {c['comparison']:8s} {c['weather']:10s} Δ={c['delta']:+.4f} "
              f"CI[{c['ci_lo']},{c['ci_hi']}] {c['verdict']} p_holm={c['p_holm']}")

if __name__ == "__main__":
    main()
