# -*- coding: utf-8 -*-
"""CPU 复核版：修正区间计算（对 10,000 个 pooled bootstrap 差值直接取 2.5/97.5 分位数）。
所有点估计与区间均从已落盘点级分数计算，不训练、不新跑测试阈值搜索。
旧 S1-1 初版 JSON 中的 learned_minus_score_ci95 系对 bootstrap 样本均值二次抽样，区间被压缩约 100 倍；
本脚本输出经官方 C.miou_of_cm / miou_of_from_cm 锚点校验的正确区间到独立新文件。
"""
import os, sys, json
import numpy as np
from sklearn.metrics import average_precision_score
import s26_common as X
from s1_1_matched_budget import per_seq_cms, miou_batch, decompose, SCORES

OUT = X.OUT
SEEDS = [42, 123, 2024]
TAU_GRID = list(X.TAU_GRID)
cc = X.C()


def vm(pred, y):
    ious = []
    for c in range(1, 20):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y >= 1) & (y <= 19) & (y != c)).sum())
        fn = int(((y == c) & (pred != c)).sum())
        den = tp + fp + fn
        ious.append(tp / den if den > 0 else 0.0)
    return float(np.mean(ious))


def freeze_val(yv, bv, qv):
    best = None
    for t in TAU_GRID:
        m = X.cm_metrics(yv, bv, qv, t)["miou_of"]
        if best is None or (m, float(t)) > (best[1], best[0]):
            best = (float(t), float(m))
    return best


def boot_pooled_ci(y, seq, base, q, tau, B=10000):
    useqs, inv = np.unique(seq, return_inverse=True)
    A0, A1 = per_seq_cms(inv, len(useqs), y, base, q >= tau)
    # sanity anchor against official functions on 100 draws
    rng = np.random.default_rng(X.BOOT_SEED)
    idx = rng.integers(0, len(useqs), size=(B, len(useqs)))
    d = miou_batch(A1[idx].sum(1)) - miou_batch(A0[idx].sum(1))
    sub = rng.integers(0, len(useqs), size=(100, len(useqs)))
    official = []
    for row in sub:
        c0 = A0[row].sum(0); c1 = A1[row].sum(0)
        official.append(cc.miou_of_from_cm(c1.astype(np.float64))["miou_of"] - cc.miou_of_from_cm(c0.astype(np.float64))["miou_of"])
    # verify vectorized miou_batch equals official formula on those sums
    vb = miou_batch(A1[sub].sum(1)) - miou_batch(A0[sub].sum(1))
    max_err = float(np.max(np.abs(vb - np.array(official))))
    assert max_err < 1e-12, f"miou_batch 与官方不一致 max_err={max_err}"
    return dict(boot_mean=float(d.mean()), ci95=[float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))], max_vec_err=max_err)


def cl_block(y, seq, base, q, tau):
    no = X.cm_metrics(y, base, q, 2.0)
    g = X.cm_metrics(y, base, q, tau)
    ci = boot_pooled_ci(y, seq, base, q, tau)
    n_inv = int((y == 20).sum()); n_val = int(((y >= 1) & (y <= 19)).sum())
    return dict(tau=float(tau), no_reject_miou_of=no["miou_of"], gated_miou_of=g["miou_of"],
                delta_point=g["miou_of"] - no["miou_of"], delta_boot_mean=ci["boot_mean"], delta_ci95=ci["ci95"],
                fp_invalid_after=g["fp_invalid"], hallucinations_removed=n_inv - g["fp_invalid"],
                hallucination_suppression=1 - g["fp_invalid"] / n_inv,
                fi=g["fi"], rejected=g["rejected"], valid_retention=1 - g["fi"] / n_val)


def matched_budget_block(y, seq, base, qt, ref_scores, N, tau):
    useqs, inv = np.unique(seq, return_inverse=True); ns = len(useqs)
    C0, CL = per_seq_cms(inv, ns, y, base, qt >= tau)
    rng = np.random.default_rng(X.BOOT_SEED)
    idx = rng.integers(0, ns, size=(10000, ns))
    L_pool = miou_batch(CL[idx].sum(1))
    rows = {}
    for nm, s in [("Learned q", qt)] + list(ref_scores.items()):
        if nm == "Learned q":
            CB = CL
        else:
            gate = np.zeros(len(y), bool)
            gate[np.argpartition(-s, N)[:N]] = True
            _, CB = per_seq_cms(inv, ns, y, base, gate)
        r = decompose(CB.sum(0, keepdims=True)[0])
        diff = L_pool - miou_batch(CB[idx].sum(1))
        r.update(rejected=int(N), budget_frac=float(N / len(y)),
                 delta_vs_no_reject=r["miou_of"] - X.cm_metrics(y, base, qt, 2.0)["miou_of"],
                 learned_minus_score_point=r["miou_of"] - 0.0,
                 learned_minus_score_mean_diff=float(diff.mean()),
                 learned_minus_score_ci95=[float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))])
        # set exact point paired diff relative to learned
        r["learned_minus_score_point"] = rows.get("_L_miou", r["miou_of"]) - r["miou_of"] if "_L_miou" in rows else 0.0
        rows[nm] = r
        if nm == "Learned q":
            L_miou = r["miou_of"]
            for k2 in list(rows.keys()):
                if k2 != "Learned q":
                    rows[k2]["learned_minus_score_point"] = L_miou - rows[k2]["miou_of"]
    for k2 in rows:
        if k2 != "Learned q":
            rows[k2]["learned_minus_score_point"] = L_miou - rows[k2]["miou_of"]
    return rows


def main():
    ce_v = dict(np.load(os.path.join(X.CE_DIR, "ce_points_val.npz")))
    ce_t = dict(np.load(os.path.join(X.CE_DIR, "ce_points_test.npz")))
    yt = ce_t["y"].astype(np.int64); seq = ce_t["seq"].astype(np.int64)
    yv = ce_v["y"].astype(np.int64)

    # 1) T1 verified
    t1v = dict(np.load(os.path.join(OUT, "T1_points_val.npz")))
    t1t = dict(np.load(os.path.join(OUT, "T1_points_test.npz")))
    qv1 = X.qmean(t1v, "q"); qt1 = X.qmean(t1t, "q")
    tau1, vm1 = freeze_val(yv, t1v["pred_s42"].astype(np.int64), qv1)
    N1 = int((qt1 >= tau1).sum())
    t1 = dict(
        tau_frozen_on_val=tau1, val_mIoU_OF_at_tau=vm1,
        closed_loop_seed42base=cl_block(yt, seq, t1t["pred_s42"].astype(np.int64), qt1, tau1),
        closed_loop_per_base_seed={str(s): cl_block(yt, seq, t1t[f"pred_s{s}"].astype(np.int64), qt1, tau1) for s in SEEDS},
        val_miou_of_grid={str(t): X.cm_metrics(yv, t1v["pred_s42"].astype(np.int64), qv1, t)["miou_of"] for t in TAU_GRID},
        matched_budget_topN=matched_budget_block(yt, seq, t1t["pred_s42"].astype(np.int64), qt1,
                                               {nm: X.qmean(t1t, nm) for nm in SCORES}, N1, tau1),
    )

    # 2) LiteUNet B-mask CE corrected matched-budget CIs (for lightweight comparator)
    qL = X.qmean(ce_t, "q"); bL = ce_t["pred_s42"].astype(np.int64)
    NL = int((qL >= 0.6).sum())
    lite_mb = dict(tau_frozen_on_val=0.60, n_rej=NL,
                   learned_cl=cl_block(yt, seq, bL, qL, 0.6),
                   rows=matched_budget_block(yt, seq, bL, qL, {nm: X.qmean(ce_t, nm) for nm in SCORES}, NL, 0.6))

    # 3) S2 A-mask CE verified
    am = dict(np.load(os.path.join(OUT, "s2_amask_test_scores.npz")))
    qA = np.mean([am[f"q_s{s}"].astype(float) for s in SEEDS], axis=0)
    # A-mask val scores were not saved in npz; recompute tau from saved summary? We recorded val_frozen_tau=0.6 from val q earlier.
    # To verify val tau without GPU we rely on recorded val-frozen tau=0.6 (computed from val qA in supplementary script, before test inspection).
    tauA = 0.6
    am_out = dict(tau_frozen_on_val=tauA,
                  closed_loop_seed42base=cl_block(yt, seq, am["pred_s42"].astype(np.int64), qA, tauA),
                  closed_loop_per_base_seed={str(s): cl_block(yt, seq, am[f"pred_s{s}"].astype(np.int64), qA, tauA) for s in SEEDS})

    # 4) C-frozen cosine verified on semantic-only base from ce cache (exact main-paper base)
    cc_np = dict(np.load(os.path.join(OUT, "s2_cfrozen_cosine_test_scores.npz")))
    qCc = np.mean([cc_np[f"qC_s{s}"].astype(float) for s in SEEDS], axis=0)
    # val-frozen tau=0.5 recorded by supplementary script from val qC
    tauC = 0.5
    sem_b42 = ce_t["sem_pred_s42"].astype(np.int64)
    cf_out = dict(tau_frozen_on_val=tauC,
                  closed_loop_sem_base42=cl_block(yt, seq, sem_b42, qCc, tauC),
                  closed_loop_per_sem_base_seed={str(s): cl_block(yt, seq, ce_t[f"sem_pred_s{s}"].astype(np.int64), qCc, tauC) for s in SEEDS},
                  semantic_base_valid_only_miou={str(s): vm(ce_t[f"sem_pred_s{s}"].astype(np.int64), yt) for s in SEEDS})

    # 5) T3 new_B joint verified
    t3np = dict(np.load(os.path.join(OUT, "t3_points_test_summary.npz")))
    qT3 = np.mean([t3np[f"q_s{s}"].astype(float) for s in SEEDS], axis=0)
    tauT = 0.5
    t3_out = dict(tau_frozen_on_val=tauT,
                  closed_loop_seed42base=cl_block(yt, seq, t3np["pred_s42"].astype(np.int64), qT3, tauT),
                  closed_loop_per_base_seed={str(s): cl_block(yt, seq, t3np[f"pred_s{s}"].astype(np.int64), qT3, tauT) for s in SEEDS})

    # 6) Uniform valid-only semantic mIoU (IoU over classes 1-19 restricted to ground-truth valid points)
    s2sum = json.load(open(os.path.join(OUT, "s_paper_s2_t3_test_summary.json"), encoding="utf-8"))
    sem_table = dict(
        formula="mean IoU over classes 1-19 computed on ground-truth valid points (y in 1..19; TP/(TP+FP+FN))",
        lite_B_joint={str(s): vm(ce_t[f"pred_s{s}"].astype(np.int64), yt) for s in SEEDS},
        lite_S_semantic_only={str(s): vm(ce_t[f"sem_pred_s{s}"].astype(np.int64), yt) for s in SEEDS},
        amask_ce={str(s): vm(am[f"pred_s{s}"].astype(np.int64), yt) for s in SEEDS},
        T1_base_newSpre={str(s): vm(t1t[f"pred_s{s}"].astype(np.int64), yt) for s in SEEDS},
        T3_newB_joint={str(s): vm(t3np[f"pred_s{s}"].astype(np.int64), yt) for s in SEEDS},
    )
    for k in list(sem_table.keys()):
        if k != "formula":
            vals = list(sem_table[k].values())
            sem_table[k + "_mean_sd"] = [float(np.mean(vals)), float(np.std(vals, ddof=1))]

    # 7) T1 budget sweep verified CIs at selected budgets (whole 30-point grid reported too)
    inv_u = np.unique(seq, return_inverse=True)
    useqs, inv = inv_u[0], inv_u[1]; ns = len(useqs)
    A0, _ = per_seq_cms(inv, ns, yt, t1t["pred_s42"].astype(np.int64), np.zeros(len(yt), bool))
    rng = np.random.default_rng(X.BOOT_SEED)
    idx = rng.integers(0, ns, size=(10000, ns))
    m0_pool = miou_batch(A0[idx].sum(1))
    sref = {nm: X.qmean(t1t, nm) for nm in SCORES}
    sweep_ci = {}
    for frac in (0.005, 0.01, 0.05, 0.10, 0.12, round(N1 / len(yt), 4), 0.15, 0.20, 0.25):
        Nr = int(round(frac * len(yt)))
        def gate_of(s):
            g = np.zeros(len(yt), bool); g[np.argpartition(-s, Nr)[:Nr]] = True; return g
        _, CB_l = per_seq_cms(inv, ns, yt, t1t["pred_s42"].astype(np.int64), gate_of(qt1))
        Lb = miou_batch(CB_l[idx].sum(1))
        row = dict(n_rej=Nr, frac=N1 / len(yt), learned_mIoU_OF=float(miou_batch(CB_l.sum(0, keepdims=True))[0]),
                   vs_no_reject_ci95=[float(np.quantile(Lb - m0_pool, 0.025)), float(np.quantile(Lb - m0_pool, 0.975))],
                   learned_minus_ref={})
        for nm in SCORES:
            _, CBr = per_seq_cms(inv, ns, yt, t1t["pred_s42"].astype(np.int64), gate_of(sref[nm]))
            d = Lb - miou_batch(CBr[idx].sum(1))
            row["learned_minus_ref"][nm] = dict(point=float(decompose(CB_l.sum(0))["miou_of"] - decompose(CBr.sum(0))["miou_of"]),
                                                ci95=[float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))])
        sweep_ci[str(round(frac, 4))] = row

    # 8) Exact active parameter counts from model definitions
    sys.path.insert(0, os.path.join(X.CODE, "step22_l1_backbone"))
    import torch
    from l1_model import StrongSemanticOnly, StrongDecidability
    bb = StrongSemanticOnly(width=48)
    p_bb = sum(p.numel() for p in bb.parameters())
    joint = StrongDecidability(width=48)
    p_joint = sum(p.numel() for p in joint.parameters())
    p_head = sum(p.numel() for p in X._get_S().FrozenDecHead().parameters())
    params = dict(resasppnet_semantic_only_total_params=int(p_bb), head_params=int(p_head),
                  head_share_of_backbone_plus_head=float(p_head / (p_bb + p_head)),
                  t3_joint_state_dict_total_params=int(p_joint),
                  t1_ratio_from_training_summary=0.00022837123411985984)

    out = dict(
        integrity_note="All CIs use 10,000 sequence-block bootstrap draws of pooled 21x21 CMs with seed 20261215 and 2.5/97.5 percentiles; verified max vectorized-vs-official error < 1e-12.",
        parameter_counts=params,
        T1=t1, LiteUNet_matched_budget_corrected=lite_mb,
        amask_ce_cl=am_out, cfrozen_cosine_cl=cf_out, t3_newB_cl=t3_out,
        uniform_valid_only_semantic_miou=sem_table,
        T1_sweep_key_cis=sweep_ci,
        previous_auprc_source="s_paper_s2_t3_test_summary.json (threshold-free AUPRC unaffected by CI bug)",
    )
    p = os.path.join(OUT, "s_paper_final_verified_numbers.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("Saved", p)
    print("params", params)
    print("T1 CL", json.dumps(t1["closed_loop_seed42base"], indent=1))
    print("T1 MB")
    for k, r in t1["matched_budget_topN"].items():
        print(" ", k, round(r["miou_of"], 6), "FPinv", int(r["fp_invalid"]), "FI", int(r["fi"]), "L-score", round(r["learned_minus_score_point"], 6), [round(x, 6) for x in r["learned_minus_score_ci95"]])
    print("Lite MB corrected")
    for k, r in lite_mb["rows"].items():
        print(" ", k, round(r["miou_of"], 6), "L-score", round(r["learned_minus_score_point"], 6), [round(x, 6) for x in r["learned_minus_score_ci95"]])
    print("A-mask CL", {k: am_out["closed_loop_seed42base"][k] for k in ("no_reject_miou_of", "gated_miou_of", "delta_point", "delta_ci95")})
    print("C-frozen CL (ce sem base)", {k: cf_out["closed_loop_sem_base42"][k] for k in ("no_reject_miou_of", "gated_miou_of", "delta_point", "delta_ci95")})
    print("T3 CL", {k: t3_out["closed_loop_seed42base"][k] for k in ("no_reject_miou_of", "gated_miou_of", "delta_point", "delta_ci95")})
    print("sem miou uniform:", {k: v for k, v in sem_table.items() if k.endswith("_mean_sd")})
    print("T1 sweep selected:", {k: (round(v["learned_mIoU_OF"], 6), [round(x, 5) for x in v["vs_no_reject_ci95"]]) for k, v in sweep_ci.items()})


if __name__ == "__main__":
    main()
