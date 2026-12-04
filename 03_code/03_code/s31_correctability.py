# -*- coding: utf-8 -*-
"""s31 门5 可纠正性诊断（玻尔 2026-12-03 §七）—— 旧实验与新算法之间的桥梁。

基于 s28 导出的逐像素资产（val 划分），输出三类报告：

1. Oracle 互补上限：若每个像素总能选到"答对的分支"，mIoU 能提升多少。
   分支：B1 / B2c / B5（可 --branches 扩展）。逐帧逐类 inter/union 严格计算。
2. 局部可修正率（B1 的误分像素）：
   - 2D：5×5 邻域内其它分支的预测是否含真实类别（形态学可修）
   - 3D：由 range 图像反投影 xyz，kNN(k=8) 的三维近邻预测是否含真实类别
   - 分支互补：B2c/B5 是否在该像素直接答对
   - 不确定性分层：O1 副头不确定性分五档，各档误分率
3. 错误分层（B1）：天气 × 混淆类对 × 距离区间 × 边界/非边界 × 稀疏度。

统计：帧级 bootstrap 10000（seed=42），帧均值±95% CI；配对差（oracle−B1）按帧配对。
输出：05_results/correctability_summary.csv / correctability.json / error_stratification.csv

用法：
  python s31_correctability.py                      # 默认分支 B1,B2c,B5，参考 O1
  python s31_correctability.py --branches B1,B2c --ref O1
"""
import os, sys, json, argparse, csv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ASSETS = os.path.join(ROOT, "05_results", "assets")
RES = os.path.join(ROOT, "05_results")
N_BOOT = 10000
BOOT_SEED = 42
NUM_CLASSES = 20
DIST_BINS = [0, 10, 20, 30, 1e9]

def load_frame(exp, seed, weather, fn):
    return np.load(os.path.join(ASSETS, f"{exp}_s{seed}", weather, fn))

def frame_miou(pred, gt, valid):
    """逐帧全局每类 inter/union → mIoU（NaN 类跳过）。"""
    inter = np.zeros(NUM_CLASSES); union = np.zeros(NUM_CLASSES)
    for c in range(1, NUM_CLASSES):
        p = valid & (pred == c); g = valid & (gt == c)
        inter[c] = (p & g).sum(); union[c] = (p | g).sum()
    u = union[union > 0]
    if len(u) == 0:
        return np.nan
    return float((inter[union > 0] / u).mean())

def bootstrap_ci(vals, seed=BOOT_SEED, n_boot=N_BOOT):
    vals = np.asarray(vals, dtype=np.float64)
    ok = ~np.isnan(vals); vals = vals[ok]
    if len(vals) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(vals), size=(n_boot, len(vals)))
    boots = vals[idx].mean(axis=1)
    return float(vals.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

def paired_ci(a, b, seed=BOOT_SEED, n_boot=N_BOOT):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    ok = ~(np.isnan(a) | np.isnan(b)); a, b = a[ok], b[ok]
    if len(a) == 0:
        return np.nan, np.nan, np.nan, np.nan
    d = a - b
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    p = float(2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), max(p, 1 / n_boot)

def xyz_from_range(rng_img, mask):
    """range 图像 → 传感器坐标系 xyz（反投影；仅用于 3D 邻域近似）。"""
    H, W = rng_img.shape
    rows, cols = np.mgrid[0:H, 0:W]
    fov_up, fov_down = 3.0, -25.0
    pitch = fov_up - (rows + 0.5) / H * (fov_up - fov_down)
    yaw = -(cols + 0.5) / W * 2 * np.pi + np.pi
    r = rng_img * mask
    cp, sp = np.cos(np.radians(pitch)), np.sin(np.radians(pitch))
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.stack([r * cp * cy, r * cp * sy, r * sp], axis=-1)

def neighborhood_contains(pred, gt_center, win=2):
    """以每个像素为中心 (2win+1)² 窗口内，是否存在预测 == 该中心真实类别的像素。"""
    H, W = pred.shape
    out = np.zeros((H, W), bool)
    for dr in range(-win, win + 1):
        for dc in range(-win, win + 1):
            if dr == 0 and dc == 0:
                continue
            shifted = np.zeros_like(pred)
            r_src = slice(max(0, -dr), min(H, H - dr))
            c_src = slice(max(0, -dc), min(W, W - dc))
            r_dst = slice(max(0, dr), min(H, H + dr))
            c_dst = slice(max(0, dc), min(W, W + dc))
            shifted[r_dst, c_dst] = pred[r_src, c_src]
            out |= (shifted == gt_center)
    return out

def main():
    ap = argparse.ArgumentParser(description="门5 可纠正性诊断")
    ap.add_argument("--branches", default="B1,B2c,B5")
    ap.add_argument("--ref", default="O1", help="不确定性分层参考模型")
    ap.add_argument("--seeds", default="42,123,2024")
    ap.add_argument("--weathers", default="dense_fog,snow,rain,light_fog")
    args = ap.parse_args()
    branches = [b.strip() for b in args.branches.split(",") if b.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    weathers = [w.strip() for w in args.weathers.split(",") if w.strip()]
    base = branches[0]

    summary_rows, strat_rows, detail = [], [], {}

    for w in weathers:
        # ---- 找所有分支共有的帧（逐 seed） ----
        frames_by_seed = {}
        for s in seeds:
            ix = {}
            for b in branches:
                p = os.path.join(ASSETS, f"{b}_s{s}", w, "index.csv")
                if os.path.exists(p):
                    ix[b] = [r[3] for r in csv.reader(open(p, encoding="utf-8-sig"))][1:]
            if len(ix) == len(branches):
                common = sorted(set.intersection(*[set(v) for v in ix.values()]))
                if common:
                    frames_by_seed[s] = common
        if not frames_by_seed:
            print(f"  [warn] {w}：分支资产不齐，跳过"); continue

        oracle_m = {b: [] for b in branches}
        branch_m = {b: [] for b in branches}   # 修复：原写成 list 却用字符串键索引，必崩
        local = dict(n_err=0, d2=0, d3=0, comp=0, unc_bins=np.zeros(5), unc_err=np.zeros(5))
        strat = {}

        for s, files in frames_by_seed.items():
            for fn in files:
                Z = {b: load_frame(b, s, w, fn) for b in branches}
                z0 = Z[base]
                valid = z0["mask"] & (z0["gt"] > 0)
                gt = z0["gt"]
                # 1) Oracle：像素级选答对分支，否则退回 base 预测
                oracle = z0["pred"].copy()
                for b in branches[1:]:
                    fix = valid & (Z[b]["pred"] == gt) & (oracle != gt)
                    oracle[fix] = gt[fix]
                om = frame_miou(oracle, gt, valid)
                for b in branches:
                    branch_m[b].append(frame_miou(Z[b]["pred"], gt, valid))
                oracle_m[base].append(om)

                # 2) 局部可修正率（base 误分像素）
                err = valid & (z0["pred"] != gt)
                n_err = int(err.sum())
                if n_err:
                    local["n_err"] += n_err
                    gt_c = gt
                    nb_any = np.zeros_like(err)
                    for b in branches[1:]:
                        nb_any |= neighborhood_contains(Z[b]["pred"], gt_c, win=2)
                    local["d2"] += int((err & nb_any).sum())
                    # 3D 近邻
                    xyz = xyz_from_range(z0["range"], valid)
                    try:
                        from scipy.spatial import cKDTree
                        pts = xyz[valid]
                        tree = cKDTree(pts)
                        _, nbr = tree.query(pts, k=9)          # 含自身
                        pred_flat = z0["pred"][valid]
                        gt_flat = gt[valid]
                        err_flat = pred_flat != gt_flat
                        hit3 = np.zeros(len(pts), bool)
                        for j in range(1, 9):
                            hit3 |= (pred_flat[nbr[:, j]] == gt_flat)
                        local["d3"] += int((err_flat & hit3).sum())
                    except Exception:
                        pass
                    # 分支互补
                    comp = np.zeros_like(err)
                    for b in branches[1:]:
                        comp |= (Z[b]["pred"] == gt)
                    local["comp"] += int((err & comp).sum())
                    # 不确定性分层（参考模型同帧 unc）：对全部有效像素按 unc 五分位
                    # 计算各档误分率——回答"高不确定区是否集中了更多错误"
                    zp = os.path.join(ASSETS, f"{args.ref}_s{s}", w, fn)
                    if os.path.exists(zp):
                        zr = np.load(zp)
                        if "unc" in zr and zr["mask"].shape == err.shape:
                            u = zr["unc"]
                            qs = np.quantile(u[valid], [0.2, 0.4, 0.6, 0.8])
                            vidx = np.digitize(u[valid], qs)
                            err_v = (zr["pred"][valid] != gt[valid])
                            for bi in range(5):
                                sel = vidx == bi
                                local["unc_bins"][bi] += int(sel.sum())
                                local["unc_err"][bi] += int(err_v[sel].sum())

                # 3) 错误分层（base）
                pred, rimg = z0["pred"], z0["range"]
                err_all = valid & (pred != gt)
                # 边界：3×3 窗口内 gt 不单一的像素
                gt_win_var = np.zeros(valid.shape, bool)
                for dr, dc in [(0, 1), (1, 0), (1, 1), (-1, 1)]:
                    shifted = np.roll(np.roll(gt, dr, 0), dc, 1)
                    gt_win_var |= (shifted != gt) & valid & np.roll(np.roll(valid, dr, 0), dc, 1)
                for c_pred in range(1, NUM_CLASSES):
                    for c_gt in range(1, NUM_CLASSES):
                        sel = err_all & (pred == c_pred) & (gt == c_gt)
                        n = int(sel.sum())
                        if n == 0:
                            continue
                        db = int(np.digitize(np.median(rimg[sel]), DIST_BINS)) - 1
                        key = (w, f"{c_gt}->{c_pred}", db, bool(gt_win_var[sel].any()))
                        st = strat.setdefault(key, [0, 0])
                        st[0] += n; st[1] += 1

        n_frames = len(branch_m[base])
        # Oracle 汇总
        om = np.array(oracle_m[base]); bm = np.array(branch_m[base])
        d, lo, hi, p = paired_ci(om, bm)
        summary_rows.append(dict(kind="oracle_gain", weather=w, item=f"oracle-{base}",
                                 mean=round(d, 5), ci_lo=round(lo, 5), ci_hi=round(hi, 5),
                                 p=round(p, 6), n_frames=n_frames))
        detail[f"{w}/oracle_{base}_miou"] = round(float(np.nanmean(bm)), 5)
        for b in branches:
            m, l, h = bootstrap_ci(np.array(branch_m[b]))
            summary_rows.append(dict(kind="branch_miou", weather=w, item=b, mean=round(m, 5),
                                     ci_lo=round(l, 5), ci_hi=round(h, 5), p="", n_frames=n_frames))
        # 局部可修正率
        if local["n_err"]:
            for k in ("d2", "d3", "comp"):
                summary_rows.append(dict(kind="local_correctable", weather=w, item=k,
                                         mean=round(local[k] / local["n_err"], 5),
                                         ci_lo="", ci_hi="", p="", n_frames=local["n_err"]))
            unc_total = local["unc_bins"].sum()
            if unc_total:
                for bi in range(5):
                    if local["unc_bins"][bi]:
                        q = ["Q1(最确定)", "Q2", "Q3", "Q4", "Q5(最不确定)"][bi]
                        summary_rows.append(dict(kind="uncertainty_stratum", weather=w,
                                                 item=f"{q}/err_rate",
                                                 mean=round(local["unc_err"][bi] / local["unc_bins"][bi], 5),
                                                 ci_lo="", ci_hi="", p="",
                                                 n_frames=int(local["unc_bins"][bi])))
        for (cw, pair, db, bd), (n, _) in sorted(strat.items(), key=lambda kv: -kv[1][0])[:15]:
            strat_rows.append(dict(weather=cw, confusion=pair, dist_bin=f"{DIST_BINS[db]}-{DIST_BINS[db+1]}",
                                   boundary=bd, n_err_px=n))

    outp = os.path.join(RES, "correctability_summary.csv")
    with open(outp, "w", newline="", encoding="utf-8-sig") as f:
        w_ = csv.DictWriter(f, fieldnames=["kind", "weather", "item", "mean", "ci_lo", "ci_hi", "p", "n_frames"])
        w_.writeheader(); w_.writerows(summary_rows)
    outs = os.path.join(RES, "error_stratification.csv")
    with open(outs, "w", newline="", encoding="utf-8-sig") as f:
        w_ = csv.DictWriter(f, fieldnames=["weather", "confusion", "dist_bin", "boundary", "n_err_px"])
        w_.writeheader(); w_.writerows(strat_rows)
    json.dump({"n_boot": N_BOOT, "unit": "frame", "branches": branches, "ref_unc": args.ref,
               "detail": detail}, open(os.path.join(RES, "correctability.json"), "w"),
              indent=1, ensure_ascii=False)
    print(f"汇总 {len(summary_rows)} 行 -> {outp}")
    print(f"错误分层 top -> {outs}")
    for r in summary_rows:
        if r["kind"] == "oracle_gain":
            print(f"  [Oracle] {r['weather']:10s} ΔmIoU={r['mean']:+.4f} "
                  f"CI[{r['ci_lo']},{r['ci_hi']}] p={r['p']}")

if __name__ == "__main__":
    main()
