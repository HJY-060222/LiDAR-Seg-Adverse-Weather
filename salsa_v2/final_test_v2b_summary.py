# -*- coding: utf-8 -*-
"""V2b 一次性四天气 test 离线统计（只读 24 份 test_cm_*.npz，禁任何前向）。

按 GPT《V2b冻结后一次性四天气test确认》第四节：
- 4.1 同天气 2 arms × 3 seeds 六份 NPZ 全对齐（ids/seq/valid GT/weight_sha256）；
- 4.2 逐种子 + 3 种子 mean±SD(ddof=1)；ΔF2 主 frame CI（BOOT_SEED）与 sequence CI（BOOT_SEED+1）；
      Δglobal 与 ΔF2 在各自 mode 内共用抽样索引，先种子内累 CM 算差再对种子平均；
      空白帧误报、19 类 TP/FP/FN/P/R/IoU/ΔIoU、excl_sign、train∩test 拆分；
- 4.3 三项判据 → PASS_BEYOND_SALSA_V2B / FAIL。
"""
import os
import sys
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
AUD = os.path.join(OUT, "v2b_final_test")
LOCK = os.path.join(AUD, "test_inference_done.json")
WEATHERS = ("dense_fog", "light_fog", "rain", "snow")
SEEDS = (42, 123, 2024)
ARMS = ("full_v2", "full_lovasz_v2b")
NC = 20
BOOT_SEED = 20261207
N_BOOT = 10000
HIST = dict(dense_fog=(0.21087, 0.00594), light_fog=(0.19104, 0.00408),
            rain=(0.22165, 0.00280), snow=(0.19184, 0.00157))
HIST_MEAN_4W = 0.20385
CLASS_NAMES = {
    1: "car", 2: "bicycle", 3: "motorcycle", 4: "truck", 5: "other-vehicle",
    6: "person", 7: "bicyclist", 8: "motorcyclist", 9: "road", 10: "parking",
    11: "sidewalk", 12: "other-ground", 13: "building", 14: "fence",
    15: "vegetation", 16: "trunk", 17: "terrain", 18: "pole", 19: "traffic-sign",
}


def f2_frame(cm):
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    union = cm.sum(-1) + cm.sum(-2) - tp
    hit, denom = tp[..., 1:], union[..., 1:]
    present = denom > 0
    out = np.divide(hit, denom, out=np.zeros_like(hit, dtype=np.float64), where=present)
    per = out.sum(-1) / np.maximum(present.sum(-1), 1)
    return np.where(present.sum(-1) > 0, per, np.nan)


def global_miou(cm_sum):
    cm = np.asarray(cm_sum, dtype=np.float64)
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    ok = union > 0
    ok[0] = False
    return float(np.mean(tp[ok] / union[ok])) if ok.any() else float("nan")


def valid_cm(raw):
    v = np.asarray(raw, dtype=np.float64).copy()
    v[:, :, 0] = 0.0
    return v


def boot_draws(groups, seed):
    """按组确定性抽样，返回 (块抽样矩阵, 块大小) —— ΔF2 与 Δglobal 共用同一 draws。"""
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    sizes = np.bincount(inv)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(sizes), size=(N_BOOT, len(sizes)))
    return draws, inv, sizes


def block_ci_from_totals(totals, sizes, draws):
    vals = totals[draws].sum(1) / np.maximum(sizes[draws].sum(1), 1)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def per_class(cm_sum):
    out = {}
    for c in range(1, NC):
        tp = float(cm_sum[c, c]); pred = float(cm_sum[c, :].sum()); gt = float(cm_sum[:, c].sum())
        fp, fn = pred - tp, gt - tp
        union = tp + fp + fn
        out[c] = dict(id=c, name=CLASS_NAMES[c], tp=int(tp), fp=int(fp), fn=int(fn),
                      P=(tp / pred if pred > 0 else None),
                      R=(tp / gt if gt > 0 else None),
                      IoU=(tp / union if union > 0 else None))
    return out


def absent_fp(cm_stack, c):
    """GT 无该类帧上的误报像素数与受影响帧数（valid_cm 第 0 列已清零）。"""
    gt = cm_stack.sum(1)[:, c]
    absent = gt == 0
    fp = cm_stack[absent, c, :].sum(1) - cm_stack[absent, c, c]
    return dict(frames_without_class=int(absent.sum()),
                fp_pixels=int(fp.sum()), frames_with_fp=int((fp > 0).sum()))


def load(tag):
    p = os.path.join(AUD, f"test_cm_{tag}.npz")
    if not os.path.isfile(p):
        raise FileNotFoundError(p)
    with np.load(p) as z:
        return dict(ids=z["ids"], seq=z["seq"], cm=z["cm"].astype(np.float64),
                    sha=str(z["weight_sha256"]), arm=str(z["arm"]),
                    seed=int(z["seed"]), weather=str(z["weather"]))


def main():
    lock = os.path.join(AUD, "test_inference_done.json")  # 从 AUD 动态推导，便于隔离测试
    if not os.path.isfile(lock):
        raise RuntimeError("test inference lock missing; refusing to summarize")
    mpath = os.path.join(AUD, "v2b_final_test_manifest.json")
    with open(mpath, encoding="utf-8") as _f:
        mf = json.load(_f)
    summary = dict(
        part="V2b 冻结后一次性四天气 test 终考统计",
        test_executed=True,
        note="24 份逐帧 raw_cm 离线统计；未做任何前向；F2 = s08 y>0 同口径；ddof=1 为种子间标准差",
        boot_seed=BOOT_SEED, boot_seed_sequence=BOOT_SEED + 1, n_boot=N_BOOT)
    per_weather = {}
    eq_parts = {a: {s: {} for s in SEEDS} for a in ARMS}
    for w in WEATHERS:
        data = {}
        for arm in ARMS:
            for seed in SEEDS:
                data[(arm, seed)] = load(f"{arm}_s{seed}_{w}")
        # ---- 4.1 全对齐 ----
        ref = data[("full_v2", 42)]
        ids0 = ref["ids"]; seq0 = ref["seq"]
        for key, d in data.items():
            if not (np.array_equal(ids0, d["ids"]) and np.array_equal(seq0, d["seq"])):
                raise ValueError(f"alignment fail ids/seq {w} {key}")
            if not np.array_equal(valid_cm(ref["cm"]).sum(1)[:, 1:],
                                  valid_cm(d["cm"]).sum(1)[:, 1:]):
                raise ValueError(f"alignment fail GT {w} {key}")
            exp_sha = mf["frozen_weights"][f"{d['arm']}_s{d['seed']}"]["sha256"]
            if d["sha"] != exp_sha:
                raise ValueError(f"alignment fail sha {w} {key}: {d['sha']} != {exp_sha}")
        n, nseq = len(ids0), len(set(seq0.tolist()))
        # train∩test 重叠（按序列前缀）
        ov = mf["overlap"][w]["train_test_seq"]
        is_ov = np.asarray([x.rsplit("_", 1)[0] in set(ov) for x in ids0])
        wrow = dict(n_frames=n, n_sequences=nseq, aligned=True,
                    historical=dict(mean=HIST[w][0], sd=HIST[w][1]),
                    train_test_overlap_sequences=ov,
                    train_test_overlap_frames=int(is_ov.sum()))
        # ---- 4.2 逐种子 / 三臂均值±SD ----
        frame_scores = {}
        seed_rows = {}
        for seed in SEEDS:
            row = {}
            for arm in ARMS:
                cm = valid_cm(data[(arm, seed)]["cm"])
                frame_scores[(arm, seed)] = f2_frame(cm)
                gm = global_miou(cm.sum(0))
                f2m = float(np.nanmean(frame_scores[(arm, seed)]))
                row[f"{arm}_F2"] = f2m
                row[f"{arm}_global"] = gm
                eq_parts[arm][seed][w] = dict(F2=f2m, global_miou=gm)
            row["delta_F2"] = row["full_lovasz_v2b_F2"] - row["full_v2_F2"]
            row["delta_global"] = row["full_lovasz_v2b_global"] - row["full_v2_global"]
            seed_rows[f"s{seed}"] = row
        wrow["per_seed"] = seed_rows
        arm_mean = {}
        for arm in ARMS:
            f2s = np.array([seed_rows[f"s{s}"][f"{arm}_F2"] for s in SEEDS])
            gms = np.array([seed_rows[f"s{s}"][f"{arm}_global"] for s in SEEDS])
            arm_mean[arm] = dict(F2_mean=float(f2s.mean()), F2_sd_ddof1=float(f2s.std(ddof=1)),
                                 global_mean=float(gms.mean()), global_sd_ddof1=float(gms.std(ddof=1)))
        wrow["arm_mean"] = arm_mean
        wrow["delta_F2_mean"] = float(np.mean([seed_rows[f"s{s}"]["delta_F2"] for s in SEEDS]))
        wrow["delta_global_mean"] = float(np.mean([seed_rows[f"s{s}"]["delta_global"] for s in SEEDS]))
        # ---- ΔF2 主 CI：先按物理帧平均 3 种子差；frame 用 BOOT_SEED，sequence 用 +1 ----
        delta_frames = np.nanmean(np.stack([frame_scores[("full_lovasz_v2b", s)] -
                                            frame_scores[("full_v2", s)] for s in SEEDS]), axis=0)
        wrow["wins"] = int((delta_frames > 0).sum())
        wrow["ties"] = int((delta_frames == 0).sum())
        wrow["losses"] = int((delta_frames < 0).sum())
        wrow["v2b_minus_historical"] = float(arm_mean["full_lovasz_v2b"]["F2_mean"] - HIST[w][0])
        # frame mode：块 id 即帧索引
        fr_draws, fr_inv, fr_sizes = boot_draws(np.arange(n), BOOT_SEED)
        totals = np.bincount(fr_inv, weights=delta_frames)
        wrow["delta_F2_frame_ci95"] = block_ci_from_totals(totals, fr_sizes, fr_draws)
        # Δglobal frame 与 ΔF2 同套 draws：种子内累抽中帧 CM
        gvals = []
        for draw in fr_draws:
            a = np.mean([global_miou(valid_cm(data[("full_v2", s)]["cm"][draw]).sum(0)) for s in SEEDS])
            b = np.mean([global_miou(valid_cm(data[("full_lovasz_v2b", s)]["cm"][draw]).sum(0)) for s in SEEDS])
            gvals.append(b - a)
        wrow["delta_global_frame_ci95"] = [float(np.percentile(gvals, 2.5)), float(np.percentile(gvals, 97.5))]
        # sequence 模式：BOOT_SEED+1，块 id → 帧索引
        sq_draws, sq_inv, sq_sizes = boot_draws(seq0, BOOT_SEED + 1)
        seq_frames = [np.where(sq_inv == i)[0] for i in range(len(sq_sizes))]
        totals_s = np.bincount(sq_inv, weights=delta_frames)
        wrow["delta_F2_sequence_ci95"] = block_ci_from_totals(totals_s, sq_sizes, sq_draws)
        gvals_s = []
        for draw in sq_draws:
            idx = np.concatenate([seq_frames[int(i)] for i in draw])
            a = np.mean([global_miou(valid_cm(data[("full_v2", s)]["cm"][idx]).sum(0)) for s in SEEDS])
            b = np.mean([global_miou(valid_cm(data[("full_lovasz_v2b", s)]["cm"][idx]).sum(0)) for s in SEEDS])
            gvals_s.append(b - a)
        wrow["delta_global_sequence_ci95"] = [float(np.percentile(gvals_s, 2.5)), float(np.percentile(gvals_s, 97.5))]
        # ---- 空白帧误报 ----
        blanks = {}
        for c in (5, 6, 16, 19):
            row = {}
            for seed in SEEDS:
                row[f"s{seed}"] = dict(
                    full_v2=absent_fp(valid_cm(data[("full_v2", seed)]["cm"]), c),
                    full_lovasz_v2b=absent_fp(valid_cm(data[("full_lovasz_v2b", seed)]["cm"]), c))
            row["mean_full_v2_fp_pixels"] = float(np.mean([row[f"s{s}"]["full_v2"]["fp_pixels"] for s in SEEDS]))
            row["mean_v2b_fp_pixels"] = float(np.mean([row[f"s{s}"]["full_lovasz_v2b"]["fp_pixels"] for s in SEEDS]))
            row["mean_full_v2_frames_with_fp"] = float(np.mean([row[f"s{s}"]["full_v2"]["frames_with_fp"] for s in SEEDS]))
            row["mean_v2b_frames_with_fp"] = float(np.mean([row[f"s{s}"]["full_lovasz_v2b"]["frames_with_fp"] for s in SEEDS]))
            blanks[CLASS_NAMES[c]] = row
        wrow["absent_class_fp"] = blanks
        # ---- 19 类（三种子累 CM）----
        fsum = sum(valid_cm(data[("full_v2", s)]["cm"]).sum(0) for s in SEEDS)
        psum = sum(valid_cm(data[("full_lovasz_v2b", s)]["cm"]).sum(0) for s in SEEDS)
        pc_f, pc_p = per_class(fsum), per_class(psum)
        for c in range(1, NC):
            pc_f[c]["v2b_IoU"] = pc_p[c]["IoU"]
            pc_f[c]["v2b_tp"] = pc_p[c]["tp"]
            pc_f[c]["delta_IoU"] = (pc_p[c]["IoU"] - pc_f[c]["IoU"]
                                    if pc_p[c]["IoU"] is not None and pc_f[c]["IoU"] is not None else None)
        have = [c for c in range(1, NC) if c != 19 and pc_f[c]["IoU"] is not None and pc_p[c]["IoU"] is not None]
        wrow["per_class"] = pc_f
        wrow["excl_sign_mean_delta_IoU"] = float(np.mean([pc_f[c]["delta_IoU"] for c in have])) if have else None
        # ---- clean / overlap ----
        if is_ov.any() and (~is_ov).any():
            wrow["clean_no_overlap"] = dict(n_frames=int((~is_ov).sum()),
                                            delta_F2=float(np.nanmean(delta_frames[~is_ov])))
            wrow["overlap"] = dict(n_frames=int(is_ov.sum()),
                                   delta_F2=float(np.nanmean(delta_frames[is_ov])))
        per_weather[w] = wrow
    # ---- 四天气等权总账 ----
    eq_full = {s: dict(F2=float(np.mean([eq_parts["full_v2"][s][w]["F2"] for w in WEATHERS])),
                       global_miou=float(np.mean([eq_parts["full_v2"][s][w]["global_miou"] for w in WEATHERS])))
               for s in SEEDS}
    eq_v2b = {s: dict(F2=float(np.mean([eq_parts["full_lovasz_v2b"][s][w]["F2"] for w in WEATHERS])),
                      global_miou=float(np.mean([eq_parts["full_lovasz_v2b"][s][w]["global_miou"] for w in WEATHERS])))
              for s in SEEDS}
    eq = dict(
        full_v2_F2_mean=float(np.mean([per_weather[w]["arm_mean"]["full_v2"]["F2_mean"] for w in WEATHERS])),
        v2b_F2_mean=float(np.mean([per_weather[w]["arm_mean"]["full_lovasz_v2b"]["F2_mean"] for w in WEATHERS])),
        full_v2_global_mean=float(np.mean([per_weather[w]["arm_mean"]["full_v2"]["global_mean"] for w in WEATHERS])),
        v2b_global_mean=float(np.mean([per_weather[w]["arm_mean"]["full_lovasz_v2b"]["global_mean"] for w in WEATHERS])),
        mean_delta_F2=float(np.mean([per_weather[w]["delta_F2_mean"] for w in WEATHERS])),
        mean_delta_global=float(np.mean([per_weather[w]["delta_global_mean"] for w in WEATHERS])),
        historical_mean=HIST_MEAN_4W,
        v2b_minus_historical=float(np.mean([per_weather[w]["v2b_minus_historical"] for w in WEATHERS])),
        per_weather_delta_F2=[float(per_weather[w]["delta_F2_mean"]) for w in WEATHERS],
        per_seed_full_v2=eq_full, per_seed_v2b=eq_v2b)
    summary["per_weather"] = per_weather
    summary["four_weather_equal_weight"] = eq
    # ---- 4.3 三项判据 ----
    df = per_weather["dense_fog"]
    c1 = bool(df["arm_mean"]["full_lovasz_v2b"]["F2_mean"] >= 0.22087)
    c2 = bool(df["delta_F2_mean"] > 0 and df["delta_F2_frame_ci95"][0] > 0)
    c3 = bool(eq["mean_delta_F2"] >= 0)
    summary["verdict"] = dict(
        cond1_dense_fog_f2_abs=dict(value=df["arm_mean"]["full_lovasz_v2b"]["F2_mean"],
                                    threshold=0.22087, passed=c1),
        cond2_dense_fog_paired_ci_pos=dict(delta=df["delta_F2_mean"],
                                           frame_ci95=df["delta_F2_frame_ci95"],
                                           sequence_ci95=df["delta_F2_sequence_ci95"], passed=c2),
        cond3_four_weather_mean_nonneg=dict(mean_delta=eq["mean_delta_F2"],
                                            v2b_minus_historical=eq["v2b_minus_historical"],
                                            per_weather_delta_F2=eq["per_weather_delta_F2"], passed=c3),
        all_passed=bool(c1 and c2 and c3),
        decision=("PASS_BEYOND_SALSA_V2B" if (c1 and c2 and c3) else "FAIL_V2B_FINAL_TEST"))
    jp = os.path.join(AUD, "v2b_final_test_summary.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, allow_nan=False)
    # ---- 报告 ----
    L = []; A = L.append
    v = summary["verdict"]
    A("# V2b 冻结后一次性四天气 test 终考报告\n")
    A(f"> 结论：**{v['decision']}**（三项判据全过={v['all_passed']}）。"
      "冻结 V2b 六份权重后在既有测试划分上一次性确认；24 组仅前向一次，指标全部由逐帧 CM 离线统计。\n")
    A("## 1. 四天气主表（F2 = s08 y>0 同口径，3 种子 mean±SD ddof=1）\n")
    A("| 天气 | 历史SALSA | full_v2 F2 | v2b F2 | ΔF2 | frame CI95 | seq CI95 | Δglobal | v2b−历史 |")
    A("|---|---|---|---|---|---|---|---|---|")
    for w in WEATHERS:
        r = per_weather[w]; am = r["arm_mean"]
        A(f"| {w} | {HIST[w][0]:.5f} | {am['full_v2']['F2_mean']:.5f}±{am['full_v2']['F2_sd_ddof1']:.5f} | "
          f"{am['full_lovasz_v2b']['F2_mean']:.5f}±{am['full_lovasz_v2b']['F2_sd_ddof1']:.5f} | "
          f"{r['delta_F2_mean']:+.5f} | [{r['delta_F2_frame_ci95'][0]:+.5f},{r['delta_F2_frame_ci95'][1]:+.5f}] | "
          f"[{r['delta_F2_sequence_ci95'][0]:+.5f},{r['delta_F2_sequence_ci95'][1]:+.5f}] | "
          f"{r['delta_global_mean']:+.5f} | {r['v2b_minus_historical']:+.5f} |")
    A("")
    A(f"四天气等权：full_v2 F2={eq['full_v2_F2_mean']:.5f}，v2b F2={eq['v2b_F2_mean']:.5f}，"
      f"ΔF2={eq['mean_delta_F2']:+.5f}，Δglobal={eq['mean_delta_global']:+.5f}，"
      f"v2b−历史SALSA({HIST_MEAN_4W:.5f})={eq['v2b_minus_historical']:+.5f}。\n")
    A("## 2. 逐种子表\n")
    for w in WEATHERS:
        A(f"### {w}")
        A("| seed | full_v2 F2 | v2b F2 | ΔF2 | full_v2 global | v2b global | Δglobal |")
        A("|---|---:|---:|---:|---:|---:|---:|")
        for s in SEEDS:
            r = per_weather[w]["per_seed"][f"s{s}"]
            A(f"| {s} | {r['full_v2_F2']:.5f} | {r['full_lovasz_v2b_F2']:.5f} | {r['delta_F2']:+.5f} | "
              f"{r['full_v2_global']:.5f} | {r['full_lovasz_v2b_global']:.5f} | {r['delta_global']:+.5f} |")
        A("")
    A("## 3. 终考判据\n")
    A(f"1. cond1_dense_fog_f2_abs：v2b F2={v['cond1_dense_fog_f2_abs']['value']:.5f} "
      f"≥ {v['cond1_dense_fog_f2_abs']['threshold']:.5f} → **{v['cond1_dense_fog_f2_abs']['passed']}**")
    A(f"2. cond2_dense_fog_paired_ci_pos：ΔF2={v['cond2_dense_fog_paired_ci_pos']['delta']:+.5f}，"
      f"frame CI=[{v['cond2_dense_fog_paired_ci_pos']['frame_ci95'][0]:+.5f},"
      f"{v['cond2_dense_fog_paired_ci_pos']['frame_ci95'][1]:+.5f}]，"
      f"seq CI=[{v['cond2_dense_fog_paired_ci_pos']['sequence_ci95'][0]:+.5f},"
      f"{v['cond2_dense_fog_paired_ci_pos']['sequence_ci95'][1]:+.5f}] → "
      f"**{v['cond2_dense_fog_paired_ci_pos']['passed']}**")
    A(f"3. cond3_four_weather_mean_nonneg：等权 ΔF2={v['cond3_four_weather_mean_nonneg']['mean_delta']:+.5f}，"
      f"v2b−历史={v['cond3_four_weather_mean_nonneg']['v2b_minus_historical']:+.5f} → "
      f"**{v['cond3_four_weather_mean_nonneg']['passed']}**\n")
    A("## 4. 空白帧误报（无该类真值帧；3 种子均值）\n")
    for w in WEATHERS:
        A(f"### {w}")
        for cls, row in per_weather[w]["absent_class_fp"].items():
            A(f"- {cls}：full_v2 {row['mean_full_v2_fp_pixels']:.0f}px/{row['mean_full_v2_frames_with_fp']:.1f}帧 → "
              f"v2b {row['mean_v2b_fp_pixels']:.0f}px/{row['mean_v2b_frames_with_fp']:.1f}帧")
        A("")
    A("## 5. excl_sign 与序列重叠\n")
    for w in WEATHERS:
        r = per_weather[w]
        A(f"- {w}：excl_sign 平均 ΔIoU={r['excl_sign_mean_delta_IoU']}; "
          f"train∩test 重叠={len(r['train_test_overlap_sequences'])}序列/{r['train_test_overlap_frames']}帧"
          + (f"；clean ΔF2={r['clean_no_overlap']['delta_F2']:+.5f}、overlap ΔF2={r['overlap']['delta_F2']:+.5f}"
             if "clean_no_overlap" in r else ""))
    A("")
    A("> 严禁再调参重跑 test；本结论仅为冻结权重后一次性确认。")
    mp = os.path.join(AUD, "v2b_final_test_report.md")
    with open(mp, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(json.dumps(dict(json=jp, report=mp, decision=v["decision"],
                          cond=[v["cond1_dense_fog_f2_abs"]["passed"],
                                v["cond2_dense_fog_paired_ci_pos"]["passed"],
                                v["cond3_four_weather_mean_nonneg"]["passed"]]),
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
