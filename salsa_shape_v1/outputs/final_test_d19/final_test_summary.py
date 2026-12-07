# -*- coding: utf-8 -*-
"""方向十九终考统计：只读 test_cm_*.npz，禁止任何前向，输出 summary + report。

前置：final_test_eval.py infer 已完成且 test_inference_done.json 存在。
"""
import os
import json
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
OUT = os.environ.get("SHAPE_OUT", os.path.dirname(HERE))
AUD = os.path.join(OUT, "final_test_d19")
LOCK = os.path.join(AUD, "test_inference_done.json")
WEATHERS = ("dense_fog", "light_fog", "rain", "snow")
SEEDS = (42, 123, 2024)
MODELS = ("full", "full_pair")
NC = 20
BOOT_SEED = 20261207
N_BOOT = 10000
HIST = dict(dense_fog=(0.21087, 0.00594), light_fog=(0.19104, 0.00408),
            rain=(0.22165, 0.00280), snow=(0.19184, 0.00157))
CLASS_NAMES = {
    1: "car", 2: "bicycle", 3: "motorcycle", 4: "truck", 5: "other-vehicle",
    6: "person", 7: "bicyclist", 8: "motorcyclist", 9: "road", 10: "parking",
    11: "sidewalk", 12: "other-ground", 13: "building", 14: "fence",
    15: "vegetation", 16: "trunk", 17: "terrain", 18: "pole", 19: "traffic-sign",
}


def f2_frame(cm):
    """逐帧 F2，与 final_test_eval 的 valid_cm 口径一致（第 0 列已清零）。"""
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


def load(tag):
    p = os.path.join(AUD, f"test_cm_{tag}.npz")
    with np.load(p) as z:
        return dict(ids=z["ids"], seq=z["seq"], cm=z["cm"].astype(np.float64))


def boot_ci(delta, groups, n=N_BOOT, seed=BOOT_SEED):
    """按组有放回重采样；groups 相同值的帧保持同进同出。"""
    delta = np.asarray(delta, dtype=np.float64)
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    sizes = np.bincount(inv)
    totals = np.bincount(inv, weights=delta)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(sizes), size=(n, len(sizes)))
    vals = totals[draws].sum(1) / np.maximum(sizes[draws].sum(1), 1)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def per_class(cm_sum):
    out = {}
    for c in range(1, NC):
        tp = float(cm_sum[c, c])
        pred = float(cm_sum[c, :].sum())
        gt = float(cm_sum[:, c].sum())
        fp, fn = pred - tp, gt - tp
        union = tp + fp + fn
        out[c] = dict(id=c, name=CLASS_NAMES[c], tp=int(tp), fp=int(fp), fn=int(fn),
                      P=(tp / pred if pred > 0 else None),
                      R=(tp / gt if gt > 0 else None),
                      IoU=(tp / union if union > 0 else None))
    return out


def absent_fp(cm_stack, class_id):
    """在 GT 无该类的帧上统计误报（valid_cm 第 0 列已清零）。"""
    gt = cm_stack.sum(1)[:, class_id]
    absent = gt == 0
    fp = cm_stack[absent, class_id, :].sum(1) - cm_stack[absent, class_id, class_id]
    return dict(frames_without_class=int(absent.sum()),
                fp_pixels=int(fp.sum()), frames_with_fp=int((fp > 0).sum()))


def main():
    if not os.path.isfile(LOCK):
        raise RuntimeError("test inference lock missing; refusing to summarize")
    summary = dict(part="方向十九终考四天气 test 确认", test_executed=True,
                   note="指标全部从已保存的逐帧混淆矩阵离线统计，未做任何前向；口径统一为 y>0 的 F2")
    per_weather = {}
    all_delta_frame = []
    paired_seed_diff = []
    for w in WEATHERS:
        data = {}
        for seed in SEEDS:
            for model in MODELS:
                data[(seed, model)] = load(f"{model}_s{seed}_{w}")
        ids0 = data[(42, "full")]["ids"]
        for seed in SEEDS:
            for model in MODELS:
                if not np.array_equal(ids0, data[(seed, model)]["ids"]):
                    raise ValueError(f"frame id mismatch {w} s{seed} {model}")
        n, nseq = len(ids0), len(set(data[(42, "full")]["seq"]))
        wrow = dict(n_frames=n, n_sequences=nseq, historical=dict(mean=HIST[w][0], sd=HIST[w][1]))
        frame_scores = {}
        for seed in SEEDS:
            for model in MODELS:
                cm = data[(seed, model)]["cm"].copy()
                cm[:, :, 0] = 0.0
                frame_scores[(seed, model)] = f2_frame(cm)
            gm_f = global_miou(data[(seed, "full")]["cm"].sum(0))
            gm_p = global_miou(data[(seed, "full_pair")]["cm"].sum(0))
            wrow[f"s{seed}"] = dict(
                full_f2_mean=float(np.nanmean(frame_scores[(seed, "full")])),
                pair_f2_mean=float(np.nanmean(frame_scores[(seed, "full_pair")])),
                full_global=gm_f, pair_global=gm_p, delta_global=gm_p - gm_f)
        fs_f = np.stack([frame_scores[(s, "full")] for s in SEEDS])
        fs_p = np.stack([frame_scores[(s, "full_pair")] for s in SEEDS])
        mean_f = np.nanmean(fs_f, axis=0)
        mean_p = np.nanmean(fs_p, axis=0)
        paired_seed_diff.append(np.nanmean(fs_p, axis=1) - np.nanmean(fs_f, axis=1))
        delta = mean_p - mean_f
        all_delta_frame.append(delta)
        n_gt = int((delta > 0).sum()); n_eq = int((delta == 0).sum()); n_lt = int((delta < 0).sum())
        wrow.update(dict(
            full_mean=float(np.nanmean(fs_f)), full_sd=float(np.nanstd(fs_f, axis=0).mean()),
            pair_mean=float(np.nanmean(fs_p)), pair_sd=float(np.nanstd(fs_p, axis=0).mean()),
            delta_f2=float(np.nanmean(delta)),
            frame_ci95=boot_ci(delta, ids0),
            sequence_ci95=boot_ci(delta, data[(42, "full")]["seq"]),
            wins=n_gt, ties=n_eq, losses=n_lt,
            pair_minus_historical=float(np.nanmean(fs_p) - HIST[w][0])))
        # 空白帧误报（4 个目标类）
        blanks = {}
        for c in (5, 6, 16, 19):
            row = {}
            for seed in SEEDS:
                cm_f = data[(seed, "full")]["cm"].copy(); cm_f[:, :, 0] = 0.0
                cm_p = data[(seed, "full_pair")]["cm"].copy(); cm_p[:, :, 0] = 0.0
                row[f"s{seed}"] = dict(full=absent_fp(cm_f, c), full_pair=absent_fp(cm_p, c))
            blanks[CLASS_NAMES[c]] = row
        wrow["absent_class_fp"] = blanks
        # 19 类聚合（三种子 sum）
        fsum = sum(data[(s, "full")]["cm"].sum(0) for s in SEEDS)
        psum = sum(data[(s, "full_pair")]["cm"].sum(0) for s in SEEDS)
        fsum[:, 0] = 0.0; psum[:, 0] = 0.0
        pc_f, pc_p = per_class(fsum), per_class(psum)
        for c in range(1, NC):
            pc_f[c]["pair_IoU"] = pc_p[c]["IoU"]
            pc_f[c]["delta_IoU"] = (pc_p[c]["IoU"] - pc_f[c]["IoU"]
                                    if pc_p[c]["IoU"] is not None and pc_f[c]["IoU"] is not None else None)
        have = [c for c in range(1, NC) if c != 19 and pc_f[c]["IoU"] is not None and pc_p[c]["IoU"] is not None]
        wrow["per_class"] = pc_f
        wrow["mean_delta_IoU_excluding_sign"] = float(np.mean([pc_f[c]["delta_IoU"] for c in have])) if have else None
        per_weather[w] = wrow
    # 四天气等权平均
    eq = dict(
        full_mean_f2=float(np.mean([per_weather[w]["full_mean"] for w in WEATHERS])),
        pair_mean_f2=float(np.mean([per_weather[w]["pair_mean"] for w in WEATHERS])),
        mean_delta_f2=float(np.mean([per_weather[w]["delta_f2"] for w in WEATHERS])),
        historical_mean=float(np.mean([HIST[w][0] for w in WEATHERS])),
        pair_minus_historical=float(np.mean([per_weather[w]["pair_minus_historical"] for w in WEATHERS])),
        per_weather_delta_f2=[float(per_weather[w]["delta_f2"]) for w in WEATHERS],
        per_seed_delta_f2=[float(x) for x in np.nanmean(np.stack(paired_seed_diff), axis=0)],
    )
    summary["per_weather"] = per_weather
    summary["four_weather_equal_weight"] = eq
    # 终考三判据
    df = per_weather["dense_fog"]
    cond1 = bool(df["pair_mean"] >= 0.22087)
    cond2 = bool(df["delta_f2"] > 0 and df["frame_ci95"][0] > 0)
    cond3 = bool(eq["mean_delta_f2"] >= 0)
    summary["verdict"] = dict(
        rule_1_dense_fog_pair_f2_ge_022087=dict(value=df["pair_mean"], threshold=0.22087, passed=cond1),
        rule_2_dense_fog_paired_ci_lower_gt0=dict(delta=df["delta_f2"], frame_ci95=df["frame_ci95"],
                                                   delta_ge_0010=bool(df["delta_f2"] >= 0.010),
                                                   sequence_ci95=df["sequence_ci95"], passed=cond2),
        rule_3_four_weather_no_regression=dict(mean_delta=eq["mean_delta_f2"], passed=cond3),
        all_passed=bool(cond1 and cond2 and cond3),
        decision=("PASS_FULL_PAIR" if (cond1 and cond2 and cond3) else "FAIL_FULL_PAIR"))
    summary_path = os.path.join(AUD, "final_test_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, allow_nan=False)
    # 报告
    L = []
    A = L.append
    A("# 方向十九 full_pair 一次性四天气 test 终考报告\n")
    v = summary["verdict"]
    A(f"> 结论：**{v['decision']}**（三判据全过={v['all_passed']}）。"
      "test 每组仅推理一次；指标全部从逐帧混淆矩阵离线统计，未访问 test 标签以外的训练/调参路径。\n")
    A("## 1. 主指标表（统一 F2 = s08_valid 口径）\n")
    A("| 天气 | 历史SALSA±SD | full(3seed) | full_pair(3seed) | Δ(pair−full) | frame CI95 | seq CI95 | 胜/平/负 | Δvs历史 |")
    A("|---|---|---|---|---|---|---|---|---|")
    for w in WEATHERS:
        r = per_weather[w]
        A(f"| {w} | {r['historical']['mean']:.5f}±{r['historical']['sd']:.5f} | "
          f"{r['full_mean']:.5f} | {r['pair_mean']:.5f} | {r['delta_f2']:+.5f} | "
          f"[{r['frame_ci95'][0]:+.5f},{r['frame_ci95'][1]:+.5f}] | "
          f"[{r['sequence_ci95'][0]:+.5f},{r['sequence_ci95'][1]:+.5f}] | "
          f"{r['wins']}/{r['ties']}/{r['losses']} | {r['pair_minus_historical']:+.5f} |")
    A("")
    A(f"四天气等权：full={eq['full_mean_f2']:.5f}，full_pair={eq['pair_mean_f2']:.5f}，"
      f"Δ={eq['mean_delta_f2']:+.5f}，历史均值={eq['historical_mean']:.5f}，"
      f"full_pair−历史={eq['pair_minus_historical']:+.5f}。\n")
    A("## 2. 终考判据\n")
    A(f"1. 浓雾绝对过线（pair F2 ≥ 0.22087）：{v['rule_1_dense_fog_pair_f2_ge_022087']['value']:.5f} → "
      f"**{v['rule_1_dense_fog_pair_f2_ge_022087']['passed']}**")
    A(f"2. 浓雾配对显著（Δ>0 且 frame CI 下界>0）：Δ={v['rule_2_dense_fog_paired_ci_lower_gt0']['delta']:+.5f}，"
      f"CI=[{v['rule_2_dense_fog_paired_ci_lower_gt0']['frame_ci95'][0]:+.5f},"
      f"{v['rule_2_dense_fog_paired_ci_lower_gt0']['frame_ci95'][1]:+.5f}]，"
      f"≥+0.010={v['rule_2_dense_fog_paired_ci_lower_gt0']['delta_ge_0010']} → "
      f"**{v['rule_2_dense_fog_paired_ci_lower_gt0']['passed']}**")
    A(f"3. 四天气无退化（等权 Δ≥0）：{eq['mean_delta_f2']:+.5f} → "
      f"**{v['rule_3_four_weather_no_regression']['passed']}**\n")
    A("## 3. 空白帧误报（无该类真值帧上的误报像素 / 帧数）\n")
    for w in WEATHERS:
        r = per_weather[w]
        A(f"### {w}")
        for cls, rows in r["absent_class_fp"].items():
            f_tot = sum(rows[f"s{s}"]["full"]["fp_pixels"] for s in SEEDS)
            p_tot = sum(rows[f"s{s}"]["full_pair"]["fp_pixels"] for s in SEEDS)
            A(f"- {cls}：full {f_tot} px → full_pair {p_tot} px")
        A("")
    A("## 4. 逐类与 sign 排除\n")
    A("| 天气 | 排除 sign 后平均 ΔIoU | sign 类 full→pair IoU |")
    A("|---|---|---|")
    for w in WEATHERS:
        r = per_weather[w]; pc = r["per_class"][19]
        A(f"| {w} | {r['mean_delta_IoU_excluding_sign']:+.5f} | "
          f"{(pc['IoU'] if pc['IoU'] is not None else float('nan')):.5f} → "
          f"{(pc['pair_IoU'] if pc['pair_IoU'] is not None else float('nan')):.5f} |")
    A("")
    A("## 5. dense_fog test 序列重叠披露\n")
    sp = os.path.join(ROOT, "02_processed", "splits", "dense_fog_split.json")
    sd = json.load(open(sp, encoding="utf-8"))
    seqof = lambda s: s.rsplit("_", 1)[0]
    tr_seq = set(map(seqof, sd["train"]))
    te_seq = set(map(seqof, sd["test"]))
    ov = sorted(tr_seq & te_seq)
    ov_frames = [f for f in sd["test"] if seqof(f) in tr_seq]
    cl_frames = [f for f in sd["test"] if seqof(f) not in tr_seq]
    A(f"- dense_fog test 共 {len(set(sd['test']))} 帧 / {len(te_seq)} 序列；"
      f"与 train 序列前缀重叠 {len(ov)} 条（{', '.join(ov)}），涉及 {len(ov_frames)} 帧；"
      f"干净未重叠 {len(cl_frames)} 帧。")
    # 重叠 vs 干净序列上的成对 F2 差
    for label, fl in (("overlap", ov_frames), ("clean", cl_frames)):
        if not fl:
            continue
        want = set(fl)
        deltas = []
        for w in ("dense_fog",):
            d0 = load(f"full_s42_{w}")
            idx = [i for i, f in enumerate(d0["ids"]) if f in want]
            scores = {}
            for seed in SEEDS:
                for model in MODELS:
                    d = load(f"{model}_s{seed}_{w}")
                    cm = d["cm"][idx].copy()
                    cm[:, :, 0] = 0.0
                    scores[(seed, model)] = f2_frame(cm)
            delta = np.nanmean(np.stack([scores[(s, "full_pair")] for s in SEEDS]), axis=0) - \
                    np.nanmean(np.stack([scores[(s, "full")] for s in SEEDS]), axis=0)
            deltas.append(float(np.nanmean(delta)))
        A(f"- {label} 序列（{len(fl)} 帧）配对 F2 差 Δ={deltas[0]:+.5f}")
    A("")
    A("## 6. 局限与背景\n")
    A("- 此前 dense_fog val 有 16/21 序列与 train 序列前缀重叠；上方披露的是 test 的重叠情况。")
    A("- F2 历史 0.21087 口径经用户确认已与 salsa_shape_v1 的 y>0 口径统一，未另造含 y==0 的第二套指标。")
    A("")
    rp = os.path.join(AUD, "final_test_report.md")
    with open(rp, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(json.dumps(dict(decision=v["decision"], summary=summary_path, report=rp),
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
