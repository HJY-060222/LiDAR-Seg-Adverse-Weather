# -*- coding: utf-8 -*-
"""S 级补充前向评估与 T1 论文汇总（不训练、不改阈值、不覆盖既有产物）。

1) 对已完成训练的 S2-1 A-mask CE 与 S2-2 C-frozen cosine checkpoint 各做一次 val/test 纯前向：
   tau 只在各自 val 上按预注册规则(mIoU_OF 最大, 并列取大 tau)冻结，再应用到 test。
2) 对既有 T3(new_B, ResASPPNet 联合头) checkpoint 做一次前向汇总（标注其选轮沿用旧 softmax 修正前 val AUPRC）。
3) 汇总 T1 闭环、同预算 matched-budget、预算扫描、温度缩放校准与逐序列森林图，全部写入新文件名。
"""
import os, sys, json, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score
import s26_common as X

HERE = X.HERE
sys.path.insert(0, os.path.join(X.CODE, "legacy_03_code"))
sys.path.insert(0, os.path.join(X.CODE, "step11_p0_repair"))
sys.path.insert(0, os.path.join(X.CODE, "step12_p1"))
from s55_ab_mask import ABDataset, geo_of, DEV as S55_DEV  # noqa: E402
from s2_2_cfrozen_cosine import _load_backbone, _geo as geo_cfrozen  # noqa: E402
import p1_common as P1  # noqa: E402
from s1_1_matched_budget import per_seq_cms, miou_batch, decompose, SCORES  # noqa: E402

S = X._get_S()
SEEDS = [42, 123, 2024]
OUT = X.OUT
TAU_GRID = list(X.TAU_GRID)


def valid_sem_miou(pred, y):
    ious = []
    vp = (y >= 1) & (y <= 19)
    for c in range(1, 20):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & vp & (y != c)).sum())
        fn = int(((y == c) & vp & (pred != c)).sum())
        den = tp + fp + fn
        ious.append(tp / den if den > 0 else 0.0)
    return float(np.mean(ious))


def closed_loop_stats(y, base, q, tau, seed_arr=None, n_boot=10000):
    y = np.asarray(y, np.int64); base = np.asarray(base, np.int64); q = np.asarray(q, float)
    cc = X.C()
    no = X.cm_metrics(y, base, q, 2.0)
    g = X.cm_metrics(y, base, q, tau)
    C0 = cc.miou_of_cm(y, base)
    C1 = cc.miou_of_cm(y, np.where(q >= tau, 20, base))
    # sequence-block paired bootstrap (pooled within resample)
    if seed_arr is not None:
        useqs, inv = np.unique(seed_arr, return_inverse=True)
        A0, A1 = per_seq_cms(inv, len(useqs), y, base, q >= tau)
        rng = np.random.default_rng(X.BOOT_SEED)
        idx = rng.integers(0, len(useqs), size=(n_boot, len(useqs)))
        d = miou_batch(A1[idx].sum(1)) - miou_batch(A0[idx].sum(1))
        ci = X.seq_boot_paired(d)
        mean_b = float(d.mean())
    else:
        ci, mean_b = None, None
    n_inv = int((y == 20).sum()); n_val = int(((y >= 1) & (y <= 19)).sum())
    return dict(
        no_reject_miou_of=no["miou_of"], gated_miou_of=g["miou_of"],
        delta_point=g["miou_of"] - no["miou_of"], delta_boot_mean=mean_b, delta_ci95=ci,
        fp_invalid_before=int((y == 20).sum()), fp_invalid_after=g["fp_invalid"],
        hallucinations_removed=int(n_inv - g["fp_invalid"]),
        hallucination_suppression=1.0 - g["fp_invalid"] / n_inv if n_inv else None,
        fi=g["fi"], rejected=g["rejected"],
        valid_retention=1.0 - g["fi"] / n_val if n_val else None,
        val_frozen_tau=float(tau),
    )


def freeze_on_val(yv, bv, qv):
    best = None
    for t in TAU_GRID:
        m = X.cm_metrics(yv, bv, qv, t)["miou_of"]
        if best is None or (m, float(t)) > (best[1], best[0]):
            best = (float(t), float(m))
    return best


def auprc_summary(y, qs):
    aps = [float(average_precision_score(y == 20, qs[s])) for s in SEEDS]
    ens = float(average_precision_score(y == 20, np.mean([qs[s] for s in SEEDS], axis=0)))
    return dict(per_seed={str(s): aps[i] for i, s in enumerate(SEEDS)},
                mean=float(np.mean(aps)), sd=float(np.std(aps, ddof=1)), ensemble=ens)


def loader_for(frames):
    return DataLoader(ABDataset(frames), batch_size=4, shuffle=False, num_workers=0)


def keep_mask_for(frames):
    ys = []
    for f in frames:
        z = np.load(os.path.join(X.RV, "snow", f + ".npz"))
        m = z["mask"].astype(bool); yb = z["label"].astype(np.int64)
        M = m & ((yb >= 1) & (yb <= 19) | (yb == 20))
        ys.append(np.where(yb[M] == 20, 20, yb[M]).astype(np.int64))
    return np.concatenate(ys)


def eval_s2():
    t0 = time.time()
    fr_v, fr_t = X.get_split("val"), X.get_split("test")
    ce_v = dict(np.load(P1.cache_path("val")))
    ce_t = dict(np.load(P1.cache_path("test")))
    yv, yt = keep_mask_for(fr_v), keep_mask_for(fr_t)
    assert np.array_equal(yv, ce_v["y"]) and np.array_equal(yt, ce_t["y"]), "点序与既有 CE 缓存不一致"
    seq_t = ce_t["seq"].astype(np.int64)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # A-mask CE
    qA_v, qA_t, pA_v, pA_t = {}, {}, {}, {}
    for s in SEEDS:
        m = S.DecidabilityNetCE().to(dev)
        p = os.path.join(X.RUNS, "amask_ce", "A_s%d" % s, "best.pth")
        m.load_state_dict(torch.load(p, map_location=dev, weights_only=True)); m.eval()
        for split, loader, qd, pd in (("val", loader_for(fr_v), qA_v, pA_v), ("test", loader_for(fr_t), qA_t, pA_t)):
            qs, ps = [], []
            with torch.no_grad():
                for x5, seg_t, inv, mm, val in loader:
                    x5 = x5.to(dev)
                    seg, dec = m(x5, geo_of(x5))
                    q = torch.softmax(dec.float(), 1)[:, 1]
                    pred = seg.float()[:, 1:20].argmax(1) + 1
                    qs.append(q.cpu().numpy()); ps.append(pred.cpu().numpy())
            # reconstruct flat masks cleanly
            qs_flat = np.concatenate(qs, axis=0); ps_flat = np.concatenate(ps, axis=0)
            # get flattened keep boolean in frame-major order using dataset files
            flist = fr_v if split == "val" else fr_t
            km = []
            for f in flist:
                z = np.load(os.path.join(X.RV, "snow", f + ".npz"))
                mb = z["mask"].astype(bool); yb = z["label"].astype(np.int64)
                km.append((mb & ((yb >= 1) & (yb <= 19) | (yb == 20))).reshape(-1))
            km = np.concatenate(km)
            qd[s] = qs_flat.reshape(-1)[km]; pd[s] = ps_flat.reshape(-1)[km]
            assert len(qd[s]) == (len(yv) if split == "val" else len(yt))
        print("A-mask forward seed", s, "done %.0fs" % (time.time() - t0), flush=True)

    # C-frozen cosine
    qC_v, qC_t, sem_v, sem_t, logit_md = {}, {}, {}, {}, {}
    from d3e_s1_semantic_only import SemanticOnly
    for s in SEEDS:
        bb = _load_backbone(s, dev)
        ref = SemanticOnly().to(dev)
        ref.load_state_dict(torch.load(os.path.join(S.RUNS_SEM, "s%d" % s, "best.pth"), map_location=dev, weights_only=True))
        ref.eval()
        hd = S.FrozenDecHead().to(dev)
        hd.load_state_dict(torch.load(os.path.join(X.RUNS, "cfrozen_cosine", "s%d" % s, "head.pth"), map_location=dev, weights_only=True)); hd.eval()
        logit_md[s] = 0.0
        for split, loader, qd, sd in (("val", loader_for(fr_v), qC_v, sem_v), ("test", loader_for(fr_t), qC_t, sem_t)):
            qs, ss = [], []
            flist = fr_v if split == "val" else fr_t
            km = []
            for f in flist:
                z = np.load(os.path.join(X.RV, "snow", f + ".npz"))
                mb = z["mask"].astype(bool); yb = z["label"].astype(np.int64)
                km.append((mb & ((yb >= 1) & (yb <= 19) | (yb == 20))).reshape(-1))
            km = np.concatenate(km)
            with torch.no_grad():
                for x5, seg_t, inv, mm, val in loader:
                    x5 = x5.to(dev)
                    sg, _ = bb.seg(x5); rg, _ = ref.seg(x5)
                    logit_md[s] = max(logit_md[s], float((sg.float() - rg.float()).abs().max()))
                    q = torch.softmax(hd(sg.float(), geo_cfrozen(x5)).float(), 1)[:, 1]
                    sp = sg.float()[:, 1:20].argmax(1) + 1
                    qs.append(q.cpu().numpy().reshape(-1)); ss.append(sp.cpu().numpy().reshape(-1))
            qd[s] = np.concatenate(qs)[km]; sd[s] = np.concatenate(ss)[km]
        print("C-frozen cosine forward seed", s, "done %.0fs" % (time.time() - t0), flush=True)

    # T3 new_B ResASPPNet joint (StrongDecidability width=48, L1Dataset order = same mask order)
    from l1_model import StrongDecidability
    from l1_data import L1Dataset
    sys.path.insert(0, os.path.join(X.CODE, "step22_l1_backbone"))
    import l1_common as L
    from s3_3_t2t3_export import geometric
    qT3_v, qT3_t, pT3_v, pT3_t = {}, {}, {}, {}
    for s in SEEDS:
        m = StrongDecidability(width=48).to(dev)
        bp = os.path.join(X.L1_RUNS, "B_s%d" % s, "best.pth")
        m.load_state_dict(torch.load(bp, map_location=dev, weights_only=True)); m.eval()
        for split, flist, qd, pd in (("val", fr_v, qT3_v, pT3_v), ("test", fr_t, qT3_t, pT3_t)):
            l1loader = DataLoader(L1Dataset(flist), shuffle=False, **L.loader_kwargs(dev, 4, workers=0))
            qs, ps = [], []
            fi = 0
            with torch.no_grad():
                for x5, seg_t, inv, mm, val in l1loader:
                    x5 = x5.to(dev)
                    x5c = L.to_channels_last(x5, dev)
                    seg3, dec3 = m(x5c, geometric(x5))
                    q = torch.softmax(dec3.float(), 1)[:, 1]
                    pred = seg3.float()[:, 1:20].argmax(1) + 1
                    for j in range(x5.shape[0]):
                        z = np.load(os.path.join(X.RV, "snow", flist[fi + j] + ".npz"))
                        mb = z["mask"].astype(bool); yb = z["label"].astype(np.int64)
                        keep = (mb & ((yb >= 1) & (yb <= 19) | (yb == 20))).reshape(-1)
                        qs.append(q[j].cpu().numpy().reshape(-1)[keep]); ps.append(pred[j].cpu().numpy().reshape(-1)[keep])
                    fi += x5.shape[0]
            qd[s] = np.concatenate(qs); pd[s] = np.concatenate(ps)
        assert len(qT3_v[s]) == len(yv) and len(qT3_t[s]) == len(yt), "T3 点数不一致"
        print("T3 forward seed", s, "done %.0fs" % (time.time() - t0), flush=True)

    out = {}
    # A-mask summary
    tvA, vmA = freeze_on_val(yv, pA_v[42], np.mean([qA_v[s] for s in SEEDS], 0))
    am = auprc_summary(yt, qA_t)
    am.update(val_auprc_per_seed={str(s): float(average_precision_score(yv == 20, qA_v[s])) for s in SEEDS},
              val_frozen_tau=tvA, val_mIoU_OF_at_tau=vmA,
              sem_miou_per_seed={str(s): valid_sem_miou(pA_t[s], yt) for s in SEEDS},
              closed_loop_seed42base=closed_loop_stats(yt, pA_t[42], np.mean([qA_t[s] for s in SEEDS], 0), tvA, seq_t))
    out["amask_ce"] = am
    # save A q cache for paired use
    np.savez_compressed(os.path.join(OUT, "s2_amask_test_scores.npz"), y=yt, seq=seq_t,
                        **{("q_s%d" % s): qA_t[s] for s in SEEDS}, **{("pred_s%d" % s): pA_t[s] for s in SEEDS})

    # C-frozen cosine summary vs semantic-only base (ce sem_pred and own sem_t must match!)
    sem_pred_match = {str(s): bool(np.array_equal(sem_t[s], ce_t["sem_pred_s%d" % s])) for s in SEEDS}
    tvC, vmC = freeze_on_val(yv, sem_v[42], np.mean([qC_v[s] for s in SEEDS], 0))
    cm = auprc_summary(yt, qC_t)
    cm.update(semantic_logits_max_diff=logit_md, semantic_argmax_matches_semantic_only_all_points=sem_pred_match,
              val_frozen_tau=tvC, val_mIoU_OF_at_tau=vmC,
              no_reject_sem_miou_per_seed={str(s): valid_sem_miou(sem_t[s], yt) for s in SEEDS},
              closed_loop_sem_base42=closed_loop_stats(yt, sem_t[42], np.mean([qC_t[s] for s in SEEDS], 0), tvC, seq_t),
              closed_loop_per_base_seed={str(s): closed_loop_stats(yt, sem_t[s], np.mean([qC_t[s] for s in SEEDS], 0), tvC, seq_t) for s in SEEDS})
    out["cfrozen_cosine"] = cm
    np.savez_compressed(os.path.join(OUT, "s2_cfrozen_cosine_test_scores.npz"), y=yt, seq=seq_t,
                        **{("qC_s%d" % s): qC_t[s] for s in SEEDS})

    # T3 summary (checkpoint selected under pre-correction val AUPRC -> disclose)
    tvT, vmT = freeze_on_val(yv, pT3_v[42], np.mean([qT3_v[s] for s in SEEDS], 0))
    t3 = auprc_summary(yt, qT3_t)
    t3.update(selection_caveat="checkpoints inherited from new_B, epoch selected under pre-correction spatial-axis softmax AUPRC; inference scores use corrected class-axis softmax",
              val_frozen_tau=tvT, val_mIoU_OF_at_tau=vmT,
              sem_miou_per_seed={str(s): valid_sem_miou(pT3_t[s], yt) for s in SEEDS},
              closed_loop_seed42base=closed_loop_stats(yt, pT3_t[42], np.mean([qT3_t[s] for s in SEEDS], 0), tvT, seq_t),
              closed_loop_per_base_seed={str(s): closed_loop_stats(yt, pT3_t[s], np.mean([qT3_t[s] for s in SEEDS], 0), tvT, seq_t) for s in SEEDS})
    out["t3_newB_joint"] = t3
    np.savez_compressed(os.path.join(OUT, "t3_points_test_summary.npz"), y=yt, seq=seq_t,
                        **{("q_s%d" % s): qT3_t[s] for s in SEEDS}, **{("pred_s%d" % s): pT3_t[s] for s in SEEDS})

    X.jdump("s_paper_s2_t3_test_summary.json", out)
    print("Saved s_paper_s2_t3_test_summary.json", flush=True)
    return out


def frames_idx(lst, i):
    return lst[i]


def eval_t1_package():
    from s1_3_calibration_diag import fit_T, sigmoid, logit, bce, ece_reliability, brier
    va = dict(np.load(os.path.join(OUT, "T1_points_val.npz")))
    te = dict(np.load(os.path.join(OUT, "T1_points_test.npz")))
    yv, yt = va["y"].astype(np.int64), te["y"].astype(np.int64)
    bv, bt = va["pred_s42"].astype(np.int64), te["pred_s42"].astype(np.int64)
    qv, qt = X.qmean(va, "q"), X.qmean(te, "q")
    seq = te["seq"].astype(np.int64)
    tau, val_m = freeze_on_val(yv, bv, qv)
    cl = closed_loop_stats(yt, bt, qt, tau, seq)
    cl["per_base_seed"] = {str(s): closed_loop_stats(yt, te["pred_s%d" % s], qt, tau, seq) for s in SEEDS}
    cl["semantic_base_valid_miou_seed42"] = valid_sem_miou(bt, yt)
    cl["semantic_base_valid_miou_per_seed"] = {str(s): valid_sem_miou(te["pred_s%d" % s], yt) for s in SEEDS}
    cl["auprc"] = auprc_summary(yt, {s: te["q_s%d" % s] for s in SEEDS})
    cl["val_auprc"] = auprc_summary(yv, {s: va["q_s%d" % s] for s in SEEDS})
    cl["val_grid_miou_of"] = {str(t): X.cm_metrics(yv, bv, qv, t)["miou_of"] for t in TAU_GRID}
    cl["ref_auprc_from_T1_logits"] = {nm: float(average_precision_score(yt == 20, X.qmean(te, nm))) for nm in ("msp", "entropy", "maxlogit", "energy", "density")}

    # matched budget at N_rej from val-frozen tau on test
    N = cl["rejected"]
    useqs, inv = np.unique(seq, return_inverse=True); ns = len(useqs)
    C0, CL = per_seq_cms(inv, ns, yt, bt, qt >= tau)
    rng = np.random.default_rng(X.BOOT_SEED)
    idx = rng.integers(0, ns, size=(10000, ns))
    L_pool = miou_batch(CL[idx].sum(1))
    mb_rows = {}
    for nm, s in [("Learned q", qt)] + [(nm, X.qmean(te, nm)) for nm in SCORES]:
        if nm == "Learned q":
            CB = CL
        else:
            gate = np.zeros(len(yt), bool)
            gate[np.argpartition(-s, N)[:N]] = True
            _, CB = per_seq_cms(inv, ns, yt, bt, gate)
        r = decompose(CB.sum(0, keepdims=True)[0])
        diff = L_pool - miou_batch(CB[idx].sum(1))
        r.update(rejected=N, budget_frac=N / len(yt), delta_vs_no_reject=r["miou_of"] - cl["no_reject_miou_of"],
                 learned_minus_score_mean=float(diff.mean()), learned_minus_score_ci95=X.seq_boot_paired(diff))
        mb_rows[nm] = r
    mb = dict(tau_frozen_on_val=tau, n_rej=N, budget_frac=N / len(yt), no_reject_miou_of=cl["no_reject_miou_of"],
              rows=mb_rows, note="post-hoc top-N diagnostic on fixed test population; learned gate uses val-frozen tau")

    # budget sweep 0.5%-25% (30 points, all reported)
    from s1_2_budget_sweep import BUDGET_FRACS
    grid = []
    for frac in BUDGET_FRACS:
        Nr = int(round(frac * len(yt)))
        row = dict(budget_frac=float(frac), n_rej=Nr)
        for nm in ["Learned q"] + list(SCORES):
            s = qt if nm == "Learned q" else X.qmean(te, nm)
            gate = np.zeros(len(yt), bool)
            gate[np.argpartition(-s, Nr)[:Nr]] = True
            _, CB = per_seq_cms(inv, ns, yt, bt, gate)
            row[nm] = decompose(CB.sum(0, keepdims=True)[0])["miou_of"]
        grid.append(row)
    strongest = max(SCORES, key=lambda nm: max(r[nm] for r in grid))
    adv = [r["budget_frac"] for r in grid if r["Learned q"] > r[strongest]]
    sweep = dict(no_reject_miou_of=cl["no_reject_miou_of"], grid=grid, strongest_baseline=strongest,
                 advantage_range=[min(adv), max(adv)] if adv else None,
                 all_30_fracs_advantageous=(len(adv) == len(grid)),
                 learned_exceeds_no_reject_fracs=[r["budget_frac"] for r in grid if r["Learned q"] > cl["no_reject_miou_of"]],
                 note="post-hoc matched-budget sweep on fixed test population")

    # calibration T fitted on val ONLY
    T_val, _ = fit_T((yv == 20).astype(int), qv)
    qtc = sigmoid(logit(qt) / T_val)
    qvc = sigmoid(logit(qv) / T_val)
    cal = dict(T_fitted_on_val=T_val,
               val=dict(ece_before=ece_reliability((yv == 20).astype(int), qv)[0],
                        ece_after=ece_reliability((yv == 20).astype(int), qvc)[0],
                        brier_before=brier((yv == 20).astype(int), qv),
                        brier_after=brier((yv == 20).astype(int), qvc)),
               test=dict(ece_before=ece_reliability((yt == 20).astype(int), qt)[0],
                         ece_after=ece_reliability((yt == 20).astype(int), qtc)[0],
                         brier_before=brier((yt == 20).astype(int), qt),
                         brier_after=brier((yt == 20).astype(int), qtc)),
               reliability_test_before=ece_reliability((yt == 20).astype(int), qt)[1],
               reliability_test_after=ece_reliability((yt == 20).astype(int), qtc)[1],
               note="temperature scaling diagnostic only; monotonic transform leaves ranking unchanged")

    # per-sequence deltas at val-frozen tau
    C0s, CLs = per_seq_cms(inv, ns, yt, bt, qt >= tau)
    m0s, mLs = miou_batch(C0s), miou_batch(CLs)
    dseq = mLs - m0s
    has_inv = np.array([bool((yt[inv == i] == 20).any()) for i in range(ns)])
    forest = dict(n_seq_total=ns, n_seq_with_invalid=int(has_inv.sum()), n_positive_all=int((dseq > 0).sum()),
                  n_positive_with_invalid=int((dseq[has_inv] > 0).sum()),
                  mean_delta_all=float(dseq.mean()), ci95_mean_delta_all=X.seq_boot_paired(dseq),
                  mean_delta_evaluable=float(dseq[has_inv].mean()),
                  per_seq=[dict(seq=int(useqs[i]), delta=float(dseq[i]), has_invalid=bool(has_inv[i])) for i in np.argsort(dseq)])

    pkg = dict(model="T1 = ResASPPNet (new_Spre, KITTI pretrain + snow finetune, frozen) + 1602-param decoupled head",
               closed_loop=cl, matched_budget=mb, budget_sweep=sweep, calibration=cal, per_sequence=forest)
    X.jdump("s_paper_T1_complete_summary.json", pkg)

    # plot T1 budget sweep and T1 forest plot with new filenames (never overwrite LiteUNet S1-2/S4-2)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    plt.rcParams["svg.fonttype"] = "path"
    plt.rcParams["font.family"] = "Arial" if any("Arial" in f.name for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(13.8 / 2.54, 8.2 / 2.54))
    xs = [r["budget_frac"] * 100 for r in grid]
    cols = {"Learned q": "#D55E00", "msp": "#0072B2", "entropy": "#009E73", "maxlogit": "#CC79A7", "energy": "#56B4E9", "density": "#E69F00"}
    for nm in ["Learned q"] + list(SCORES):
        ax.plot(xs, [r[nm] for r in grid], color=cols[nm], lw=2.0 if nm == "Learned q" else 1.2, label=nm)
    ax.axhline(cl["no_reject_miou_of"], color="#444444", ls="--", lw=0.9, label="No rejection (T1/T2 base)")
    ax.set_xlabel("Rejected fraction of evaluated points (%)")
    ax.set_ylabel("mIoU (OF)")
    ax.legend(fontsize=6.5, frameon=False, ncol=2)
    ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    for ext in ("pdf", "svg"):
        fig.savefig(os.path.join(OUT, "T1_budget_sweep.%s" % ext), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "T1_budget_sweep_600dpi.png"), dpi=600, bbox_inches="tight")
    plt.close(fig)

    order = np.argsort(dseq)
    fig, ax = plt.subplots(figsize=(13.8 / 2.54, 11.0 / 2.54))
    ax.scatter(dseq[order], np.arange(ns), s=10, color="#0072B2", zorder=3)
    ax.axvline(0.0, color="#999999", ls="--", lw=0.8)
    ax.set_xlabel("Per-sequence change in mIoU (OF), gated minus no rejection")
    ax.set_ylabel("Acquisition sequence (ranked by effect)")
    ax.grid(axis="x", alpha=0.25, lw=0.5)
    fig.tight_layout()
    for ext in ("pdf", "svg"):
        fig.savefig(os.path.join(OUT, "T1_sequence_forest.%s" % ext), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "T1_sequence_forest_600dpi.png"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("Saved T1 complete summary and T1 plots", flush=True)
    return pkg


if __name__ == "__main__":
    s2 = eval_s2()
    t1 = eval_t1_package()
    print("=== S2 A-mask CE ===", json.dumps(s2["amask_ce"], indent=1)[:2000])
    print("=== S2 C-frozen cosine ===", json.dumps(s2["cfrozen_cosine"], indent=1)[:2500])
    print("=== T3 new_B joint ===", json.dumps(s2["t3_newB_joint"], indent=1)[:2000])
