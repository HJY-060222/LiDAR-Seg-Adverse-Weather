# -*- coding: utf-8 -*-
"""阶段三前置：频域诊断（玻尔 2026-12-03 阶段三的两个必做诊断）。

【目的】回答"DWT 该不该做"，而不是默认它涨点。玻尔指出距离图像的高频同时含：
  雨雾噪声 / 小目标 / 边界 / 遮挡轮廓 / 远距稀疏点变化，
直接滤高频可能删掉最难分割的边界和小目标。所以先做两项诊断：

诊断1  高频/低频能量与误分率的关系：
  用 s28 导出的逐像素资产（val 划分），对每帧的 logits 或 range 图做 2D DWT，
  计算高频能量占比，按分位分档统计误分率 → 若误分率随高频能量单调升，
  说明高频与错误相关（支持"滤高频"假说）；若无关系或反向，则不支持。

诊断2  误分区高频是噪声还是有效边界：
  对每个误分像素，判断它是否位于语义边界（真值标签 3×3 邻域存在异类），
  并比较其高频能量分布：
    - 若误分像素高频高且多为边界 → 高频是有效结构，滤它会掉点，禁止 DWT；
    - 若误分像素高频高且多为非边界（孤立点）→ 高频可能是噪声，可进入 DWT 对照。

输出：05_results/frequency_diagnosis.csv / frequency_diagnosis.json
判据（写死，不事后改）：
  GO_DWT = (诊断1误分率随高频能量上升显著) AND (诊断2误分高频中非边界占比≥0.6)
  否则 NO-GO：跳过 DWT，不影响后续研究。

用法：
  python s34_frequency_diagnosis.py            # 默认 B1/O1 的验证集资产
  python s34_frequency_diagnosis.py --exps B1,C2 --weathers dense_fog,snow
"""
import os, sys, json, csv, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
RES = os.path.join(ROOT, "05_results"); ASSETS = os.path.join(RES, "assets")

def dwt_bands(img):
    """单层 Haar DWT（无 PyWavelets 依赖）：返回 (LL, 高频能量图)。
    高频能量 = (LH²+HL²+HH²)/3，按 2×2 块上采样回原分辨率。"""
    h, w = img.shape
    h2, w2 = h // 2, w // 2
    a = img[:h2*2, :w2*2].reshape(h2, 2, w2, 2).astype(np.float64)
    ll = (a[:, 0, :, 0] + a[:, 0, :, 1] + a[:, 1, :, 0] + a[:, 1, :, 1]) / 4
    lh = (a[:, 0, :, 0] + a[:, 0, :, 1] - a[:, 1, :, 0] - a[:, 1, :, 1]) / 4
    hl = (a[:, 0, :, 0] - a[:, 0, :, 1] + a[:, 1, :, 0] - a[:, 1, :, 1]) / 4
    hh = (a[:, 0, :, 0] - a[:, 0, :, 1] - a[:, 1, :, 0] + a[:, 1, :, 1]) / 4
    hi = (lh**2 + hl**2 + hh**2) / 3
    hi_full = np.repeat(np.repeat(hi, 2, 0), 2, 1)[:h, :w]
    return ll, hi_full

def boundary_mask(gt):
    """真值语义边界：3×3 邻域存在异类（忽略 0）。"""
    m = np.zeros_like(gt, bool)
    for dr, dc in [(0,1),(1,0),(1,1),(-1,1)]:
        s = np.roll(np.roll(gt, dr, 0), dc, 1)
        # 边界定义：当前像素有标注(gt>0)且邻域类别不同（邻域可为ignore=0，也算边界）
        diff = (s != gt) & (gt > 0)
        m |= diff
    return m

def analyze_one(exp, seed, weather, fn):
    p = os.path.join(ASSETS, f"{exp}_s{seed}", weather, fn)
    z = np.load(p)
    valid = z["mask"] & (z["gt"] > 0)
    if valid.sum() < 100: return None
    rng = z["range"].astype(np.float64)
    _, hi = dwt_bands(rng)
    gt = z["gt"]; pred = z["pred"]
    mis = valid & (pred != gt)
    hv = hi[valid]
    # 诊断1：把有效像素按高频能量五分位分档，统计每档误分率
    qs = np.quantile(hv, [0.2, 0.4, 0.6, 0.8])
    bins = np.digitize(hv, qs)
    rates = [float(mis[valid][bins == b].mean()) if (bins == b).sum() else np.nan for b in range(5)]
    # 诊断2：误分像素中边界 vs 非边界的高频能量分布
    bd = boundary_mask(gt)
    mis_bd = mis & bd; mis_nbd = mis & ~bd
    hi_mis_bd = float(hi[mis_bd].mean()) if mis_bd.sum() else np.nan
    hi_mis_nbd = float(hi[mis_nbd].mean()) if mis_nbd.sum() else np.nan
    return dict(exp=exp, seed=seed, weather=weather, frame=fn,
                n_valid=int(valid.sum()), n_mis=int(mis.sum()),
                err_q1=round(rates[0], 5), err_q2=round(rates[1], 5),
                err_q3=round(rates[2], 5), err_q4=round(rates[3], 5), err_q5=round(rates[4], 5),
                hi_mis_boundary=round(hi_mis_bd, 4) if hi_mis_bd == hi_mis_bd else "",
                hi_mis_nonboundary=round(hi_mis_nbd, 4) if hi_mis_nbd == hi_mis_nbd else "",
                mis_boundary_ratio=round(float(mis_bd.sum() / max(mis.sum(), 1)), 4))

def main():
    ap = argparse.ArgumentParser(description="阶段三前置 频域诊断")
    ap.add_argument("--exps", default="B1,O1")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--weathers", default="dense_fog,snow,rain,light_fog")
    args = ap.parse_args()
    rows = []
    for exp in [e.strip() for e in args.exps.split(",") if e.strip()]:
        for seed in [int(s) for s in args.seeds.split(",") if s.strip()]:
            for w in [x.strip() for x in args.weathers.split(",") if x.strip()]:
                d = os.path.join(ASSETS, f"{exp}_s{seed}", w)
                ix = os.path.join(d, "index.csv")
                if not os.path.exists(ix):
                    print(f"[skip] {exp}_s{seed}/{w} 无资产"); continue
                files = [r[3] for r in csv.reader(open(ix, encoding="utf-8-sig"))][1:]
                for fn in files:
                    r = analyze_one(exp, seed, w, fn)
                    if r: rows.append(r)
    if not rows:
        print("无可用资产：请先跑 s28_export_assets.py"); return
    out = os.path.join(RES, "frequency_diagnosis.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w_ = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w_.writeheader(); w_.writerows(rows)
    # 汇总判据
    err_cols = ["err_q1", "err_q2", "err_q3", "err_q4", "err_q5"]
    means = [float(np.nanmean([float(r[c]) for r in rows if r[c] != ""])) for c in err_cols]
    monotonic = all(means[i] <= means[i+1] for i in range(4))
    nbd_ratio = float(np.nanmean([float(r["hi_mis_nonboundary"]) for r in rows if r["hi_mis_nonboundary"] != ""]))
    bd_ratio = float(np.nanmean([float(r["hi_mis_boundary"]) for r in rows if r["hi_mis_boundary"] != ""]))
    mis_bd_share = float(np.nanmean([float(r["mis_boundary_ratio"]) for r in rows]))
    go_dwt = bool(monotonic and nbd_ratio > bd_ratio and mis_bd_share < 0.6)
    verdict = {
        "frames": len(rows),
        "err_rate_by_highfreq_quintile": [round(x, 5) for x in means],
        "monotonic_increasing": monotonic,
        "mean_highfreq_in_mis_boundary": round(bd_ratio, 4),
        "mean_highfreq_in_mis_nonboundary": round(nbd_ratio, 4),
        "mis_boundary_share": round(mis_bd_share, 4),
        "GO_DWT": go_dwt,
        "rule": "GO_DWT = 误分率随高频能量单调升 AND 非边界误分高频能量>边界 AND 误分边界占比<0.6",
        "decision": "进入阶段三DWT四组对照" if go_dwt else "NO-GO：跳过DWT，不影响后续研究",
    }
    json.dump(verdict, open(os.path.join(RES, "frequency_diagnosis.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print(f"诊断 {len(rows)} 帧 -> {out}")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
