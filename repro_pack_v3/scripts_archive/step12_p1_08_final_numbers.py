# -*- coding: utf-8 -*-
"""P1-7: 固化玻尔复核后的全部权威数字（从 CE 逐点缓存现算）。

输出：
  p1_08_final_numbers.json —— Table3/4/5/6、阈值、FI 分解、操作曲线、AUPRC、paired CI
  p1_derived_summary.json  —— sequence-exclusive、sequence-resolved、Table6 备选口径、C-frozen 四系统

该脚本替代散落在玻尔本机的 final_numbers.py；所有路径均来自 p1_common，用户可在仓库内一键复算。
"""
import os, json
import numpy as np
from sklearn.metrics import average_precision_score as AP
import p1_common as S

GRID = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
SEEDS = ("42", "123", "2024")


def cm_of(y, yh):
    return np.bincount(y * 21 + yh, minlength=441).reshape(21, 21).astype(np.float64)


def miou_cm(c):
    tp = np.diag(c)[1:20]
    fi = c[1:20, 20]
    fn = np.array([c[k, 1:20].sum() - c[k, k] for k in range(1, 20)])
    fpv = np.array([c[1:20, k].sum() - c[k, k] for k in range(1, 20)])
    fpi = c[20, 1:20]
    den = tp + fi + fn + fpv + fpi
    return float(np.divide(tp, den, out=np.zeros_like(tp), where=den > 0).mean())


def miou(y, yh):
    c = cm_of(y, yh)
    return miou_cm(c), c


def qmean(d, prefix, seeds=SEEDS):
    return np.mean([d["%s_s%s" % (prefix, s)].astype(np.float64) for s in seeds], axis=0)


def ap(y, score):
    return float(AP((y == 20).astype(int), score))


def frame_sem_miou(y, pred, valid, fid):
    vals = []
    for f in np.unique(fid):
        m = (fid == f) & valid
        if not m.any():
            continue
        yy, pp = y[m], pred[m]
        ious = []
        for c in range(1, 20):
            a, b = (yy == c), (pp == c)
            u = (a | b).sum()
            if u:
                ious.append((a & b).sum() / u)
        if ious:
            vals.append(float(np.mean(ious)))
    return float(np.mean(vals)), len(vals)


def batch4_sem_miou(y, pred, valid, fid, bs=4):
    vals = []
    for b0 in range(0, int(fid.max()) + 1, bs):
        m = valid & (fid >= b0) & (fid < b0 + bs)
        if not m.any():
            continue
        yy, pp = y[m], pred[m]
        ious = []
        for c in range(1, 20):
            a, b = (yy == c), (pp == c)
            u = (a | b).sum()
            if u:
                ious.append((a & b).sum() / u)
        vals.append(float(np.mean(ious)))
    return float(np.mean(vals)), len(vals)


def get_frame(z):
    for k in ("frame_id", "frame"):
        if k in z.files:
            return z[k].astype(np.int64)
    raise KeyError("CE 缓存缺 frame_id/frame")


def boot(cms, cms69, a, b, nboot=10000, seed=20261215):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(cms[a]), size=(nboot, len(cms[a])))
    point_pool = miou_cm(cms[a].sum(0)) - miou_cm(cms[b].sum(0))
    d = np.array([miou_cm(cms69[a][i]) - miou_cm(cms69[b][i]) for i in range(len(cms69[a]))])
    pool = np.empty(nboot); macro = np.empty(nboot)
    for j in range(nboot):
        sel = idx[j]
        pool[j] = miou_cm(cms[a][sel].sum(0)) - miou_cm(cms[b][sel].sum(0))
        macro[j] = d[rng.integers(0, len(d), size=len(d))].mean()
    return dict(pooled_point=float(point_pool),
                pooled_ci=[float(np.quantile(pool, .025)), float(np.quantile(pool, .975))],
                macro_mean=float(d.mean()),
                macro_ci=[float(np.quantile(macro, .025)), float(np.quantile(macro, .975))],
                n_sequences=len(d), n_total=len(cms[a]))


def recompute_sequence_exclusive(derived):
    """用 p1_00 重训的 seqsplit CE checkpoint 导出的逐点数组复核额外口径。"""
    p = os.path.join(S.OUT, "seqsplit_ce_arrays.npz")
    if not os.path.exists(p):
        return derived.get("sequence_exclusive_CE", {})
    z = np.load(p, allow_pickle=False)
    Qt = np.stack([z["Qt"][i].astype(np.float64) for i in range(3)])
    y, base, seq = z["y"].astype(np.int64), z["base"].astype(np.int64), z["seq"].astype(np.int64)
    yh60 = np.where(np.mean(Qt, axis=0) >= 0.6, 20, base).astype(np.int64)
    cms = np.stack([cm_of(y[seq == g], yh60[seq == g]) for g in np.unique(seq)])
    useq = [g for g in np.unique(seq) if (y[seq == g] == 20).sum() > 0]
    cms69 = np.stack([cm_of(y[seq == g], yh60[seq == g]) for g in useq])
    b69 = np.stack([cm_of(y[seq == g], base[seq == g]) for g in useq])
    diffs = np.array([miou_cm(cms69[i]) - miou_cm(b69[i]) for i in range(len(useq))])
    rng = np.random.default_rng(20261215)
    ci = [float(np.quantile(rng.choice(diffs, size=(10000, len(diffs))).mean(1), q)) for q in (.025, .975)]
    out = dict(derived.get("sequence_exclusive_CE", {}))
    out.update(dict(
        test_auprc={s: round(ap(y,Qt[i]), 6) for i, s in enumerate(SEEDS)},
        test_auprc_mean=round(float(np.mean([ap(y,Qt[i]) for i in range(3)])), 6),
        test_auprc_ensemble=round(ap(y,np.mean(Qt, axis=0)), 6),
        validation_frozen_tau=0.6,
        test_miou_of=round(miou_cm(cms.sum(0)), 6),
        test_miou_of_no_rejection=round(miou_cm(np.stack([cm_of(y, base)]).sum(0)), 6),
        sequence_macro_paired_diff=round(float(diffs.mean()), 6),
        sequence_macro_ci95=ci,
        n_evaluable_sequences=len(useq),
    ))
    return out


def main():
    S.freeze("p1_final_numbers", [
        "从CE逐点缓存现算final_numbers;τ在validation上冻结;test每配置评一次",
        "Table4 pooled点估计配pooled序列bootstrap;sequence-macro差单列",
        "Table6采用全部valid点pooled19类混淆矩阵;额外口径从seqsplit CE数组复核",
    ])
    val, tes = S.load_cache("val"), S.load_cache("test")
    yv, yt = val["y"].astype(np.int64), tes["y"].astype(np.int64)
    fidv, fidt = get_frame(val), get_frame(tes)
    seq = tes["seq"].astype(np.int64)

    qBv, qCv = qmean(val, "q"), qmean(val, "qC")
    qBt, qCt = qmean(tes, "q"), qmean(tes, "qC")
    pBv, pSv = val["pred_s42"].astype(np.int64), val["sem_pred_s42"].astype(np.int64)
    pBt, pSt = tes["pred_s42"].astype(np.int64), tes["sem_pred_s42"].astype(np.int64)

    gridB = [(t, miou(yv, np.where(qBv >= t, 20, pBv))[0]) for t in GRID]
    gridC = [(t, miou(yv, np.where(qCv >= t, 20, pSv))[0]) for t in GRID]
    tauB = max(gridB, key=lambda x: (x[1], x[0]))[0]
    tauC = max(gridC, key=lambda x: (x[1], x[0]))[0]

    proxy_v = val["density_s42"].astype(np.float64) / np.maximum(val["rng_s42"].astype(np.float64), 1e-3)
    proxy_t = tes["density_s42"].astype(np.float64) / np.maximum(tes["rng_s42"].astype(np.float64), 1e-3)
    pGRID = sorted(set(GRID + [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]))
    pgrid = [(t, miou(yv, np.where(proxy_v >= t, 20, pBv))[0]) for t in pGRID]
    tauP = max(pgrid, key=lambda x: (x[1], x[0]))[0]

    systems = dict(S_noreject=pSt.copy(), B_noreject=pBt.copy(),
                   B_gated=np.where(qBt >= tauB, 20, pBt),
                   C_gated=np.where(qCt >= tauC, 20, pSt),
                   C_gated_tau04=np.where(qCt >= 0.4, 20, pSt),
                   C_gated_tau05=np.where(qCt >= 0.5, 20, pSt),
                   proxy=np.where(proxy_t >= tauP, 20, pBt),
                   oracle=np.where(yt == 20, 20, pBt))
    res = dict(tauB=tauB, tauC=tauC, val_gridB=gridB, val_gridC=gridC, tauP=tauP, proxy_val_grid=pgrid)
    sysstats = {}
    for k, yh in systems.items():
        m, c = miou(yt, yh)
        sysstats[k] = dict(miou=m, fp=int(c[20, 1:20].sum()), fi=int(c[1:20, 20].sum()),
                           fn=int(c[1:20, 1:20].sum() - np.diag(c)[1:20].sum()),
                           fnc=int((yt != 20).sum()))
    res["systems"] = sysstats

    allq = [int(s) for s in np.unique(seq)]
    useq = [int(s) for s in allq if (yt[seq == s] == 20).sum() > 0]
    cms = {k: np.stack([cm_of(yt[seq == g], yh[seq == g]) for g in allq]) for k, yh in systems.items()}
    cms69 = {k: np.stack([cm_of(yt[seq == g], yh[seq == g]) for g in useq]) for k, yh in systems.items()}
    pairs = [("B_gated", "B_noreject"), ("B_gated", "S_noreject"), ("C_gated", "S_noreject"),
             ("C_gated", "B_gated"), ("B_gated", "oracle"), ("C_gated", "B_noreject"),
             ("proxy", "B_noreject"), ("B_gated", "proxy")]
    res["paired"] = {"%s-%s" % (a, b): boot(cms, cms69, a, b) for a, b in pairs}

    marg = {}
    for k in ("B_noreject", "B_gated", "oracle", "S_noreject", "C_gated"):
        rng = np.random.default_rng(20261215)
        idx = rng.integers(0, len(allq), size=(10000, len(allq)))
        vals = np.array([miou_cm(cms[k][sel].sum(0)) for sel in idx])
        marg[k] = dict(point=sysstats[k]["miou"], ci=[float(np.quantile(vals, .025)), float(np.quantile(vals, .975))])
    res["marginal_ci"] = marg

    vm = (yt >= 1) & (yt <= 19)
    sem = dict(test_frames=int(fidt.max() + 1), per_seed={}, batch4={})
    for s in SEEDS:
        pb, ps = tes["pred_s%s" % s].astype(np.int64), tes["sem_pred_s%s" % s].astype(np.int64)
        mb, nb = frame_sem_miou(yt, pb, vm, fidt)
        ms, ns = frame_sem_miou(yt, ps, vm, fidt)
        mb4, _ = batch4_sem_miou(yt, pb, vm, fidt)
        ms4, _ = batch4_sem_miou(yt, ps, vm, fidt)
        sem["per_seed"][s] = dict(B=mb, S=ms, diff=mb - ms)
        sem["batch4"][s] = dict(B=mb4, S=ms4, diff=mb4 - ms4)
    for key in ("B", "S", "diff"):
        v = np.array([sem["per_seed"][s][key] for s in SEEDS])
        sem["per_frame_%s_mean" % key] = float(v.mean())
        sem["per_frame_%s_sd" % key] = float(v.std(ddof=1))
        v4 = np.array([sem["batch4"][s][key] for s in SEEDS])
        sem["batch4_%s_mean" % key] = float(v4.mean())
        sem["batch4_%s_sd" % key] = float(v4.std(ddof=1))
    res["semantic"] = sem

    res["auprc"] = dict(B={s: ap(yt, tes["q_s%s" % s].astype(float)) for s in SEEDS},
                         C={s: ap(yt, tes["qC_s%s" % s].astype(float)) for s in SEEDS},
                         B_ens=ap(yt, qBt))

    rej = (qBt >= tauB) & vm
    fi, fp = yt[rej], pBt[rej]
    res["fi_decomp"] = dict(tau=tauB, fi=int(rej.sum()), correct=int((fp == fi).sum()),
                            wrong=int((fp != fi).sum()),
                            correct_pct=float((fp == fi).mean() * 100),
                            wrong_pct=float((fp != fi).mean() * 100),
                            cls2_7=int(((fi >= 2) & (fi <= 7)).sum()),
                            cls2_7_pct=float(((fi >= 2) & (fi <= 7)).mean() * 100),
                            hist={str(c): int((fi == c).sum()) for c in range(1, 20) if (fi == c).any()})

    ret = vm & (qBt < tauB)
    res["selective"] = dict(tau=tauB, valid_coverage=float(ret.sum() / vm.sum()),
                            selective_risk=float((pBt[ret] != yt[ret]).mean()),
                            invalid_retention=float(((yt == 20) & (qBt < tauB)).sum() / (yt == 20).sum()))
    op = []
    for t in GRID:
        rejv, retv = vm & (qBt >= t), vm & (qBt < t)
        op.append(dict(tau=t, fi=int(rejv.sum()),
                       suppression=float(((yt == 20) & (qBt >= t)).sum() / (yt == 20).sum()),
                       valid_coverage=float(retv.sum() / vm.sum()),
                       selective_risk=float((pBt[retv] != yt[retv]).mean())))
    res["operating_curve"] = op

    # native 3D / fixed-radius AUPRC 供 Figure 4 使用（若 p1_03 已写）
    n3p = os.path.join(S.OUT, "p1_native3d_full.json")
    if os.path.exists(n3p):
        with open(n3p, encoding="utf-8") as f:
            n3 = json.load(f)
        res["reference_auprc"] = {r.get("score"): r.get("test_auprc") for r in n3.get("rows", [])
                                  if r.get("test_auprc") is not None}

    S.jdump("p1_08_final_numbers.json", res)

    src = os.path.join(HERE_DIR(), "p1_derived_summary_source.json")
    derived = json.load(open(src, encoding="utf-8")) if os.path.exists(src) else {}
    derived["sequence_exclusive_CE"] = recompute_sequence_exclusive(derived)
    derived["c_frozen_four_system"] = dict(
        note="CE-retrained qC three-seed average, validation-frozen tau=0.60, base=semantic-only seed42",
        test_miou_of=sysstats["C_gated"]["miou"], fp_invalid=sysstats["C_gated"]["fp"], fi=sysstats["C_gated"]["fi"],
        pooled_minus_semantic_only=res["paired"]["C_gated-S_noreject"]["pooled_point"],
        pooled_minus_B_gated=res["paired"]["C_gated-B_gated"]["pooled_point"])
    S.jdump("p1_derived_summary.json", derived)
    print("P1 权威数字完成: tauB=%s tauC=%s tauP=%s" % (tauB, tauC, tauP))
    for k in ("S_noreject", "B_noreject", "B_gated", "C_gated", "proxy", "oracle"):
        v = sysstats[k]
        print("  %-12s %.6f FP=%d FI=%d" % (k, v["miou"], v["fp"], v["fi"]))


def HERE_DIR():
    return os.path.dirname(os.path.abspath(__file__))


if __name__ == "__main__":
    main()
