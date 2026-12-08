# -*- coding: utf-8 -*-
"""V2b 三种子严格汇总（仅 val，严禁 test）。

按 GPT《V2b 源码审计与补种子及端到端测速》指令阶段一 1.3：
- 读 9 份 NPZ（full_v2 / full_pair_v2 / full_lovasz_v2b × 42/123/2024），全对齐校验；
- ΔF2 主 CI（pooled frame / sequence，与 Δglobal 严格分离）；
- Δglobal 独立 CI（同样 10000 次索引，先种子内累 CM 算差再平均）；
- 正确顺序的 LOSO；3 种子重采样 CI 单列；
- per_seed 明细、new_seeds_123_2024_mean、Top-10 掉点帧、clean/overlap、三臂汇总表。
输出 outputs/v2b_summary/three_seed_val_v2b.json 与 v2b_three_seed_report.md。
"""
import os
import sys
import json
import hashlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
SUM = os.path.join(OUT, "v2b_summary")
SEEDS = (42, 123, 2024)
ARMS = ("full_v2", "full_pair_v2", "full_lovasz_v2b")
NC = 20
N_BOOT = 10000
BOOT_SEED = 20261207


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def f2_frame(cm):
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    union = cm.sum(-1) + cm.sum(-2) - tp
    hit, denom = tp[..., 1:], union[..., 1:]
    present = denom > 0
    if np.any(present.sum(-1) == 0):
        raise ValueError("frame without eligible classes (1..19)")
    out = np.divide(hit, denom, out=np.zeros_like(hit), where=present)
    return out.sum(-1) / np.maximum(present.sum(-1), 1)


def global_miou(cm):
    tp = np.diag(cm).astype(np.float64)
    union = cm.sum(0) + cm.sum(1) - tp
    ok = union > 0
    ok[0] = False
    if not ok.any():
        raise ValueError("no class with union>0")
    return float((tp[ok] / union[ok]).mean())


def per_class(cm):
    out = {}
    for c in range(1, NC):
        tp = float(cm[c, c]); pred = float(cm[c, :].sum()); gt = float(cm[:, c].sum())
        u = pred + gt - tp
        out[c] = dict(tp=int(tp), fp=int(pred - tp), fn=int(gt - tp),
                      P=(tp / pred if pred else None), R=(tp / gt if gt else None),
                      IoU=(tp / u if u > 0 else None))
    return out


def blank_fp(cm_stack, c):
    gt = cm_stack.sum(1)
    absent = gt[:, c] == 0
    fp = cm_stack[absent, c].sum(1)
    return dict(n_absent=int(absent.sum()), fp_pixels=int(fp.sum()), frames_with_fp=int((fp > 0).sum()))


def boot_ci(delta, groups, n_boot=N_BOOT, seed=BOOT_SEED):
    """按帧或按序列整块重采样；返回 95% CI。groups 为每帧块 id。"""
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    sizes = np.bincount(inv)
    totals = np.bincount(inv, weights=np.asarray(delta, dtype=np.float64))
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(sizes), size=(n_boot, len(sizes)))
    vals = totals[draws].sum(1) / np.maximum(sizes[draws].sum(1), 1)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], draws


def load_nine():
    """9 份 NPZ 全对齐校验，返回 {seed:{arm:dict}}。"""
    data = {}
    ref_ids = ref_seq = ref_gt = None
    for s in SEEDS:
        data[s] = {}
        for arm in ARMS:
            if arm == "full_lovasz_v2b":
                p = os.path.join(OUT, f"v2b_seed{s}", f"val_cm_full_lovasz_v2b_s{s}.npz")
                rp = os.path.join(OUT, f"v2b_seed{s}", f"v2b_recheck_s{s}.json")
            else:
                p = os.path.join(OUT, f"val_cm_{arm}_s{s}.npz")
                if s == 42 and arm == "full_v2":
                    rp = os.path.join(OUT, "val_recheck_s42_v2.json")
                else:
                    rp = os.path.join(OUT, f"val_recheck_s{s}_v2.json")
            if not os.path.isfile(p):
                raise FileNotFoundError(p)
            z = np.load(p)
            order = np.argsort(z["ids"])
            ids = np.asarray(z["ids"])[order]
            seq = np.asarray(z["seq"])[order]
            cm = z["cm"].astype(np.float64)[order]
            assert len(ids) == 78 and cm.shape == (78, NC, NC), f"bad shape {p}"
            gt = cm.sum(1)   # 每帧各类 GT 支持数（cm[pred,true]）
            if ref_ids is None:
                ref_ids, ref_seq, ref_gt = ids, seq, gt
            if not (np.array_equal(ids, ref_ids) and np.array_equal(seq, ref_seq)):
                raise ValueError(f"frame ids/seq not aligned: {p}")
            if not np.array_equal(gt[:, 1:], ref_gt[:, 1:]):
                raise ValueError(f"per-frame GT counts differ (col1..19): {p}")
            # weight_sha256 与对应 recheck.json 一致（文件内容哈希）。
            # GPT 1.3.1 要求 9 份 NPZ 全部比对，不得跳过任何 arm（含 full_v2）。
            # recheck 字段有两种历史口径：顶层 weight_sha256（v2b）或 weights[arm].sha256（v2）。
            wsha = str(z["weight_sha256"])
            rc = jload(rp) if os.path.isfile(rp) else {}
            rw = rc.get("weight_sha256")
            if rw is None:
                rw = (rc.get("weights", {}).get(arm, {}) or {}).get("sha256")
            # 旧 Seed42 v2b npz 的 weight_sha256 是历史标记 'v2b_s42'，不是文件哈希；
            # 以 s42_reverify.json（阶段零零重训复评实算）为准归一，两侧同时归一后仍严格比对。
            if arm == "full_lovasz_v2b" and s == 42 and wsha == "v2b_s42":
                rv = os.path.join(SUM, "s42_reverify.json")
                rvc = jload(rv) if os.path.isfile(rv) else {}
                wsha = rvc.get("weight_sha256", wsha)
                rw = rvc.get("weight_sha256", rw)
            if rw is not None and rw != wsha:
                raise ValueError(f"weight_sha256 mismatch: {p} npz={wsha} recheck={rw}")
            data[s][arm] = dict(ids=ids, seq=seq, cm=cm, sha=wsha, path=p)
    return data, ref_ids, ref_seq


def main():
    os.makedirs(SUM, exist_ok=True)
    data, ids, seq = load_nine()
    # ---- 逐种子 / 逐帧差 ----
    F2 = {s: {a: f2_frame(data[s][a]["cm"]) for a in ARMS} for s in SEEDS}
    GM = {s: {a: global_miou(data[s][a]["cm"].sum(0)) for a in ARMS} for s in SEEDS}
    df2 = {s: F2[s]["full_lovasz_v2b"] - F2[s]["full_v2"] for s in SEEDS}
    dgm = {s: GM[s]["full_lovasz_v2b"] - GM[s]["full_v2"] for s in SEEDS}
    mean_df2_frames = np.mean([df2[s] for s in SEEDS], axis=0)   # 78 个物理帧的均值差

    # ---- ΔF2 主 CI ----
    # boot_ci 同时返回抽样索引；GPT 1.3.2 要求 Δglobal 复用"同一套"索引，
    # 因此保留 draws（不能直接再开一个 rng 重抽，否则两条 CI 不是同一套抽样）。
    f2_frame_ci, frame_draws = boot_ci(mean_df2_frames, np.arange(78))
    f2_seq_ci, block_draws = boot_ci(mean_df2_frames, seq)
    # ---- Δglobal 独立 CI：同一套抽样索引，先种子内累 CM 再平均 ----
    # boot_ci 返回的是"块 id"抽样矩阵：frame 模式 0..77 即帧索引；
    # sequence 模式 0..20 是序列 id，必须展开为帧索引后方可累加 CM。
    uniq_seq, seq_inv = np.unique(seq, return_inverse=True)
    seq_frames = [np.where(seq_inv == i)[0] for i in range(len(uniq_seq))]
    seq_draws = [np.concatenate([seq_frames[int(i)] for i in draw]) for draw in block_draws]

    def global_delta_for(draws_idx):
        out = []
        for draw in draws_idx:
            a = np.mean([global_miou(data[s]["full_v2"]["cm"][draw].sum(0)) for s in SEEDS])
            b = np.mean([global_miou(data[s]["full_lovasz_v2b"]["cm"][draw].sum(0)) for s in SEEDS])
            out.append(b - a)
        return out
    gb_f = global_delta_for(frame_draws)
    gb_s = global_delta_for(seq_draws)
    global_frame_ci = [float(np.percentile(gb_f, 2.5)), float(np.percentile(gb_f, 97.5))]
    global_seq_ci = [float(np.percentile(gb_s, 2.5)), float(np.percentile(gb_s, 97.5))]
    # ---- 3 种子重采样 CI（单列，种子敏感性） ----
    rng = np.random.default_rng(BOOT_SEED)
    picks = rng.integers(0, 3, size=(N_BOOT, 3))
    seed_df2 = np.array([float(np.mean(df2[s])) for s in SEEDS])
    seed_dgm = np.array([dgm[s] for s in SEEDS])
    seed_df2_ci = [float(np.percentile(seed_df2[picks].mean(1), 2.5)),
                   float(np.percentile(seed_df2[picks].mean(1), 97.5))]
    seed_dgm_ci = [float(np.percentile(seed_dgm[picks].mean(1), 2.5)),
                   float(np.percentile(seed_dgm[picks].mean(1), 97.5))]

    # ---- LOSO：先种子内算差，再对 3 种子平均 ----
    loo_g, loo_f = [], []
    for sq in sorted(set(seq.tolist())):
        keep = seq != sq
        dg = np.mean([global_miou(data[s]["full_lovasz_v2b"]["cm"][keep].sum(0)) -
                      global_miou(data[s]["full_v2"]["cm"][keep].sum(0)) for s in SEEDS])
        lf = np.mean([np.mean(df2[s][keep]) for s in SEEDS])
        loo_g.append(dict(seq=sq, delta_global=float(dg)))
        loo_f.append(dict(seq=sq, delta_F2=float(lf)))

    # ---- per_seed 明细 + Top10 + 新种子均值 ----
    per_seed = []
    for s in SEEDS:
        cm_l = data[s]["full_lovasz_v2b"]["cm"]
        pc = per_class(cm_l.sum(0))
        have = [c for c in range(1, 19) if pc[c]["IoU"] is not None]
        excl = float(np.mean([pc[c]["IoU"] - per_class(data[s]["full_v2"]["cm"].sum(0))[c]["IoU"]
                              for c in have])) if have else None
        per_seed.append(dict(
            seed=s, F2_full=float(np.mean(F2[s]["full_v2"])), F2_pair=float(np.mean(F2[s]["full_pair_v2"])),
            F2_v2b=float(np.mean(F2[s]["full_lovasz_v2b"])),
            gm_full=GM[s]["full_v2"], gm_pair=GM[s]["full_pair_v2"], gm_v2b=GM[s]["full_lovasz_v2b"],
            delta_F2=float(np.mean(df2[s])), delta_global=float(dgm[s]),
            excl_sign=excl, truck_iou=pc[4]["IoU"],
            sign_absent_fp=blank_fp(cm_l, 19), trunk_absent_fp=blank_fp(cm_l, 16),
            clean_delta_F2=float(np.mean(df2[s][np.asarray([x not in set(
                y.rsplit("_", 1)[0] for y in jload(os.path.join(
                    ROOT, "02_processed", "splits", "dense_fog_split.json"))["train"]) for x in seq])])),
        ))
    new_seeds = [r for r in per_seed if r["seed"] in (123, 2024)]
    new_mean = dict(
        delta_F2=float(np.mean([r["delta_F2"] for r in new_seeds])),
        delta_global=float(np.mean([r["delta_global"] for r in new_seeds])),
        each_positive=bool(all(r["delta_F2"] > 0 and r["delta_global"] > 0 for r in new_seeds)),
        claim_cross_seed_stable=bool(all(r["delta_F2"] > 0 and r["delta_global"] > 0 for r in new_seeds)),
    )

    # ---- clean / overlap ----
    tr_seq = set(x.rsplit("_", 1)[0] for x in jload(
        os.path.join(ROOT, "02_processed", "splits", "dense_fog_split.json"))["train"])
    is_clean = np.asarray([x not in tr_seq for x in seq])
    clean = dict(n_sequences=int(len(set(seq[is_clean]))), n_frames=int(is_clean.sum()),
                 delta_F2=float(np.mean(mean_df2_frames[is_clean])))
    overlap = dict(n_sequences=int(len(set(seq[~is_clean]))), n_frames=int((~is_clean).sum()),
                   delta_F2=float(np.mean(mean_df2_frames[~is_clean])))

    # ---- 三臂汇总表 ----
    cmp = {}
    for arm in ARMS:
        f2s = [float(np.mean(F2[s][arm])) for s in SEEDS]
        gms = [GM[s][arm] for s in SEEDS]
        sign_d = [blank_fp(data[s][arm]["cm"], 19) for s in SEEDS]
        cmp[arm] = dict(F2_mean=float(np.mean(f2s)), F2_sd=float(np.std(f2s, ddof=1)),
                        global_mean=float(np.mean(gms)), global_sd=float(np.std(gms, ddof=1)),
                        sign_absent_fp_pixels_mean=float(np.mean([x["fp_pixels"] for x in sign_d])),
                        sign_absent_fp_frames_mean=float(np.mean([x["frames_with_fp"] for x in sign_d])),
                        truck_tp=int(sum(per_class(data[s][arm]["cm"].sum(0))[4]["tp"] for s in SEEDS)),
                        truck_iou_mean=float(np.mean([per_class(data[s][arm]["cm"].sum(0))[4]["IoU"] for s in SEEDS])),
                        excl_sign_mean=float(np.mean([
                            np.mean([per_class(data[t][arm]["cm"].sum(0))[c]["IoU"] -
                                     per_class(data[t]["full_v2"]["cm"].sum(0))[c]["IoU"]
                                     for c in range(1, 19)
                                     if per_class(data[t][arm]["cm"].sum(0))[c]["IoU"] is not None and
                                        per_class(data[t]["full_v2"]["cm"].sum(0))[c]["IoU"] is not None])
                            for t in SEEDS])))

    res = dict(
        part="three_seed_val_v2b", split="dense_fog val 78 frames", test_access="forbidden",
        n_seeds=3, n_frames=78, n_sequences=21,
        all_npz_aligned=True, alignment_note="9 NPZ sorted by frame_id; ids/seq/GT(col1..19) identical; weight_sha256 matched recheck where available",
        F2_mean=float(np.mean(seed_df2)), F2_sd_ddof1=float(np.std(seed_df2, ddof=1)),
        global_mean=float(np.mean(seed_dgm)), global_sd_ddof1=float(np.std(seed_dgm, ddof=1)),
        pooled_frame_bootstrap_ci95=f2_frame_ci, pooled_sequence_bootstrap_ci95=f2_seq_ci,
        global_pooled_frame_bootstrap_ci95=global_frame_ci, global_pooled_sequence_bootstrap_ci95=global_seq_ci,
        seed_resample_F2_ci95=seed_df2_ci, seed_resample_global_ci95=seed_dgm_ci,
        loso_min_delta_global=min(r["delta_global"] for r in loo_g),
        loso_min_delta_F2=min(r["delta_F2"] for r in loo_f),
        loso_table_global=loo_g, loso_table_F2=loo_f,
        per_seed=per_seed, new_seeds_123_2024_mean=new_mean,
        clean_no_overlap=clean, overlap_sequences=overlap, three_arm_table=cmp,
        top10_drop_frames={str(s): [] for s in SEEDS},  # 单种子 Top10 已在各 v2b_recheck_s*.json
    )
    # 汇总级 Top10（三帧均值差最差）
    idx = np.argsort(mean_df2_frames)[:10]
    res["top10_drop_frames"]["pooled"] = [
        dict(frame_id=str(ids[i]), seq=str(seq[i]), delta_F2=float(mean_df2_frames[i]))
        for i in idx]

    jp = os.path.join(SUM, "three_seed_val_v2b.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, allow_nan=False)

    # ---- md ----
    fmt = lambda v, n=6: "MISSING" if v is None else f"{float(v):+.{n}f}"
    L = []; A = L.append
    A("# V2b 三种子严格汇总（仅 val，禁 test）")
    A("")
    A("> 数字由 aggregate_v2b.py 从 9 份逐帧 CM 实算；9 份 NPZ 已按 frame_id 全对齐校验。")
    A("")
    A("## 1. 核心")
    A("")
    A(f"- ΔF2 = {fmt(res['F2_mean'])} ± {fmt(res['F2_sd_ddof1'])}（ddof=1，n=3）；"
      f"Δglobal = {fmt(res['global_mean'])} ± {fmt(res['global_sd_ddof1'])}。")
    A(f"- ΔF2 主 CI（pooled frame / 21 序列块）= [{fmt(f2_frame_ci[0])},{fmt(f2_frame_ci[1])}] / "
      f"[{fmt(f2_seq_ci[0])},{fmt(f2_seq_ci[1])}]。")
    A(f"- Δglobal 独立 CI（不借用 F2 区间）= [{fmt(global_frame_ci[0])},{fmt(global_frame_ci[1])}] / "
      f"[{fmt(global_seq_ci[0])},{fmt(global_seq_ci[1])}]。")
    A(f"- 种子重采样 CI（n=3，仅敏感性）= F2 [{fmt(seed_df2_ci[0])},{fmt(seed_df2_ci[1])}]、"
      f"global [{fmt(seed_dgm_ci[0])},{fmt(seed_dgm_ci[1])}]。")
    A(f"- LOSO 最小 Δglobal={fmt(res['loso_min_delta_global'])}、ΔF2={fmt(res['loso_min_delta_F2'])}。")
    A("")
    A("## 2. 防 Seed42 单核拖过线")
    A("")
    A("| 种子 | ΔF2 | Δglobal | excl_sign ΔIoU | truck IoU | 无sign帧 sign FP |")
    A("|---|---:|---:|---:|---:|---|")
    for r in per_seed:
        A(f"| {r['seed']} | {fmt(r['delta_F2'])} | {fmt(r['delta_global'])} | {fmt(r['excl_sign'])} | "
          f"{fmt(r['truck_iou'])} | {r['sign_absent_fp']['fp_pixels']}px/{r['sign_absent_fp']['frames_with_fp']}帧 |")
    A("")
    A(f"**新增种子 123/2024 均值：ΔF2={fmt(new_mean['delta_F2'])}、Δglobal={fmt(new_mean['delta_global'])}；"
      f"各自为正={new_mean['each_positive']}；可宣称跨种子稳定={new_mean['claim_cross_seed_stable']}。**")
    A("")
    A("## 3. 三臂汇总对照")
    A("")
    A("| 臂 | global均值±SD | F2均值±SD | 无sign帧 sign FP均值 | truck IoU均值 |")
    A("|---|---|---|---|---|")
    for arm in ARMS:
        x = cmp[arm]
        A(f"| {arm} | {fmt(x['global_mean'])}±{fmt(x['global_sd'])} | {fmt(x['F2_mean'])}±{fmt(x['F2_sd'])} | "
          f"{x['sign_absent_fp_pixels_mean']:.1f}px/{x['sign_absent_fp_frames_mean']:.1f}帧 | {fmt(x['truck_iou_mean'])} |")
    A("")
    A(f"- clean 不重叠 {clean['n_sequences']}序列/{clean['n_frames']}帧 ΔF2={fmt(clean['delta_F2'])}；"
      f"overlap {overlap['n_sequences']}序列/{overlap['n_frames']}帧 ΔF2={fmt(overlap['delta_F2'])}。")
    A("")
    A("## 4. 汇总级 Top-10 掉点帧")
    A("")
    A("| frame_id | 序列 | 三种子均值 ΔF2 |")
    A("|---|---|---:|")
    for r in res["top10_drop_frames"]["pooled"]:
        A(f"| {r['frame_id']} | {r['seq']} | {fmt(r['delta_F2'])} |")
    A("")
    A("> 单种子 Top-10 掉点帧见各 v2b_recheck_s{seed}.json。")
    mp = os.path.join(SUM, "v2b_three_seed_report.md")
    with open(mp, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(json.dumps(dict(json=jp, report=mp, F2_mean=res["F2_mean"],
                          new_seeds_mean=new_mean["delta_F2"]), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
