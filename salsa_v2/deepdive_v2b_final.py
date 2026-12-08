# -*- coding: utf-8 -*-
"""V2b 终考后离线深挖：只读 dense_fog 的 6 份 test CM + 已有汇总 JSON。

三块输出：
1) 副作用归因：dense_fog 上 sign/trunk 空白帧误报的逐帧/逐序列定位（三种子均值）；
2) 三方向统一对比表：方向十九(V1 test FAIL) / 方向二十(V2 val) / 方向二十一(V2b test PASS)；
3) 失败案例：dense_fog ΔF2 最差 Top-10 帧，归因主要丢失类与误报类。

红线：零前向、零重训、只读 test_cm_*.npz 与已有 JSON。
注意：本脚本会重写自己的两份深挖产物（v2b_final_test_deepdive.json/.md），不触碰终考 summary/manifest/CM。
"""
import os
import json
import hashlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
AUD = os.path.join(OUT, "v2b_final_test")
D19 = os.path.join(ROOT, "03_code（2）", "salsa_shape_v1", "outputs", "final_test_d19")
SEEDS = (42, 123, 2024)
ARMS = ("full_v2", "full_lovasz_v2b")
NC = 20
CLASS_NAMES = {
    1: "car", 2: "bicycle", 3: "motorcycle", 4: "truck", 5: "other-vehicle",
    6: "person", 7: "bicyclist", 8: "motorcyclist", 9: "road", 10: "parking",
    11: "sidewalk", 12: "other-ground", 13: "building", 14: "fence",
    15: "vegetation", 16: "trunk", 17: "terrain", 18: "pole", 19: "traffic-sign",
}
WEATHERS = ("dense_fog", "light_fog", "rain", "snow")


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load(arm, seed, weather):
    p = os.path.join(AUD, f"test_cm_{arm}_s{seed}_{weather}.npz")
    with np.load(p) as z:
        return dict(ids=z["ids"], seq=z["seq"], cm=z["cm"].astype(np.float64))


def valid(cm):
    v = np.asarray(cm, dtype=np.float64).copy()
    v[..., 0] = 0.0
    return v


def assert_aligned(data):
    """与终考汇总同口径：6 份 NPZ 的 ids/seq/GT(类1..19) 必须逐帧逐元素一致，
    否则用 seed42 的 ids/seq 拼接其他种子会 silent 错配。"""
    ref = data[("full_v2", 42)]
    ids0, seq0 = ref["ids"], ref["seq"]
    gt0 = valid(ref["cm"]).sum(1)[:, 1:]
    for key, d in data.items():
        if not (np.array_equal(ids0, d["ids"]) and np.array_equal(seq0, d["seq"])):
            raise ValueError(f"deepdive alignment fail ids/seq: {key}")
        if not np.array_equal(gt0, valid(d["cm"]).sum(1)[:, 1:]):
            raise ValueError(f"deepdive alignment fail GT: {key}")
    return ids0, seq0


def f2_frame(cm):
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    union = cm.sum(-1) + cm.sum(-2) - tp
    hit, den = tp[..., 1:], union[..., 1:]
    present = den > 0
    out = np.divide(hit, den, out=np.zeros_like(hit), where=present)
    return np.where(present.sum(-1) > 0, out.sum(-1) / np.maximum(present.sum(-1), 1), np.nan)


def absent_fp_detail(cm_stack, c):
    """返回每帧该类空白帧误报像素；GT 有该类的帧返回 None。"""
    gt = cm_stack.sum(1)[:, c]
    absent = gt == 0
    fp = cm_stack[absent, c, :].sum(1) - cm_stack[absent, c, c]
    out = np.full(len(cm_stack), np.nan)
    out[absent] = fp
    return out


def side_effect_attribution():
    """dense_fog 上 sign(19)/trunk(16) 空白帧误报的逐帧定位（三种子均值）。"""
    data = {(a, s): load(a, s, "dense_fog") for a in ARMS for s in SEEDS}
    ids, seq = assert_aligned(data)
    result = {}
    for c in (19, 16):
        name = CLASS_NAMES[c]
        per_seed = {}
        for s in SEEDS:
            f = absent_fp_detail(valid(data[("full_v2", s)]["cm"]), c)
            v = absent_fp_detail(valid(data[("full_lovasz_v2b", s)]["cm"]), c)
            per_seed[f"s{s}"] = dict(full_v2=f, v2b=v)
        # 三种子均值（只在两类都空白的帧上平均）
        f_stack = np.stack([per_seed[f"s{s}"]["full_v2"] for s in SEEDS])
        v_stack = np.stack([per_seed[f"s{s}"]["v2b"] for s in SEEDS])
        with np.errstate(invalid="ignore"):
            f_mean = np.nanmean(f_stack, axis=0)
            v_mean = np.nanmean(v_stack, axis=0)
        delta = v_mean - f_mean
        valid_frames = ~np.isnan(delta)
        order = np.argsort(np.where(valid_frames, delta, -np.inf))[::-1]
        top = []
        for i in order[:15]:
            if not valid_frames[i] or delta[i] <= 0:
                continue
            top.append(dict(frame_id=str(ids[i]), seq=str(seq[i]),
                            full_v2_fp=float(f_mean[i]), v2b_fp=float(v_mean[i]),
                            delta_fp=float(delta[i])))
        # 汇总
        n_blank = int(np.sum(~np.isnan(f_mean)))
        result[name] = dict(
            class_id=c, n_blank_frames_mean=n_blank,
            mean_fp_full_v2=float(np.nanmean(f_mean)),
            mean_fp_v2b=float(np.nanmean(v_mean)),
            total_fp_full_v2=float(np.nansum(f_mean)),
            total_fp_v2b=float(np.nansum(v_mean)),
            frames_with_fp_full_v2=int(np.sum(f_mean > 0)),
            frames_with_fp_v2b=int(np.sum(v_mean > 0)),
            top15_worst_frames=top)
    return result


def three_direction_comparison():
    """三方向统一对比表（各自口径标注清楚，不混用 test/val）。"""
    d19 = jload(os.path.join(D19, "final_test_summary.json"))
    v2 = jload(os.path.join(OUT, "three_seed_val_v2.json"))
    v2b = jload(os.path.join(AUD, "v2b_final_test_summary.json"))
    return dict(
        note="口径：方向十九=V1 test（full vs full_pair），方向二十=V2 val（full_v2 vs full_pair_v2），方向二十一=V2b test（full_v2 vs full_lovasz_v2b）。不同划分不可直接比较绝对值，仅比较相对增益与结论。",
        direction_19=dict(
            name="双圈形状 shape / full_pair",
            split="四天气 test（V1 一次性）",
            verdict=d19["verdict"]["decision"],
            dense_fog_test=dict(
                full_F2=d19["per_weather"]["dense_fog"]["full_mean"],
                pair_F2=d19["per_weather"]["dense_fog"]["pair_mean"],
                delta_F2=d19["per_weather"]["dense_fog"]["delta_f2"]),
            four_weather_delta_F2=d19["four_weather_equal_weight"]["mean_delta_f2"],
            conclusion="形状无独立增益；full_pair 终考未过绝对线，封存"),
        direction_20=dict(
            name="几何支持区排序监督 full_pair（V2 修复协议）",
            split="dense_fog val（78 帧 × 3 种子）",
            verdict="VAL_GAIN_WITH_SIDE_EFFECTS",
            dense_fog_val=dict(
                full_v2_F2=v2["full_F2_mean"], pair_v2_F2=v2["pair_F2_mean"],
                delta_F2=v2["F2_mean"], delta_global=v2["global_mean"],
                delta_F2_sd_ddof1=v2["F2_seed_mean_sd_ddof1"],
                delta_global_sd_ddof1=v2["global_seed_mean_sd_ddof1"],
                loso_min_delta_global=v2["loso_min_delta_global"],
                clean_delta_F2=v2["clean_sequences"]["delta_F2"]),
            conclusion="global 增益跨种子稳健，但 ΔF2 分化、clean 组为负，未宣称逐帧稳定"),
        direction_21=dict(
            name="逐帧 Lovász 区域重叠监督 V2b",
            split="四天气 test（冻结后一次性确认）",
            verdict=v2b["verdict"]["decision"],
            dense_fog_test=dict(
                full_v2_F2=v2b["per_weather"]["dense_fog"]["arm_mean"]["full_v2"]["F2_mean"],
                v2b_F2=v2b["per_weather"]["dense_fog"]["arm_mean"]["full_lovasz_v2b"]["F2_mean"],
                delta_F2=v2b["per_weather"]["dense_fog"]["delta_F2_mean"],
                frame_ci95=v2b["per_weather"]["dense_fog"]["delta_F2_frame_ci95"],
                delta_global=v2b["per_weather"]["dense_fog"]["delta_global_mean"]),
            four_weather_delta_F2=v2b["four_weather_equal_weight"]["mean_delta_F2"],
            four_weather_vs_historical=v2b["four_weather_equal_weight"]["v2b_minus_historical"],
            conclusion="三项判据全过，PASS_BEYOND_SALSA_V2B；副作用为空白帧误报上升"))


def failure_cases():
    """dense_fog 上 ΔF2 最差 Top-10 帧（三种子均值差），归因主丢失类与误报类。"""
    data = {(a, s): load(a, s, "dense_fog") for a in ARMS for s in SEEDS}
    ids, seq = assert_aligned(data)
    f2s = {}
    for a in ARMS:
        for s in SEEDS:
            f2s[(a, s)] = f2_frame(valid(data[(a, s)]["cm"]))
    mean_f = np.nanmean(np.stack([f2s[("full_v2", s)] for s in SEEDS]), axis=0)
    mean_v = np.nanmean(np.stack([f2s[("full_lovasz_v2b", s)] for s in SEEDS]), axis=0)
    delta = mean_v - mean_f
    order = np.argsort(np.where(np.isnan(delta), np.inf, delta))[:10]
    rows = []
    for i in order:
        # 三类种子均值 CM 的单帧差：主丢失类 = IoU 下降最大；主误报类 = FP 增加最大
        d_iou, d_fp = {}, {}
        for c in range(1, NC):
            ious, fps = [], []
            for s in SEEDS:
                a = valid(data[("full_v2", s)]["cm"])[i]
                b = valid(data[("full_lovasz_v2b", s)]["cm"])[i]
                ua = a[c, :].sum() + a[:, c].sum() - a[c, c]
                ub = b[c, :].sum() + b[:, c].sum() - b[c, c]
                if ua > 0 and ub > 0:
                    ious.append(b[c, c] / ub - a[c, c] / ua)
                fps.append((b[c, :].sum() - b[c, c]) - (a[c, :].sum() - a[c, c]))
            if ious:
                d_iou[c] = float(np.mean(ious))
            d_fp[c] = float(np.mean(fps))
        worst_iou = min(d_iou, key=d_iou.get) if d_iou else None
        worst_fp = max(d_fp, key=d_fp.get) if d_fp else None
        gt = valid(data[("full_v2", 42)]["cm"])[i].sum(1)
        rows.append(dict(
            frame_id=str(ids[i]), seq=str(seq[i]), delta_F2=float(delta[i]),
            full_v2_F2=float(mean_f[i]), v2b_F2=float(mean_v[i]),
            has_sign=bool(gt[19] > 0), has_trunk=bool(gt[16] > 0),
            worst_iou_class=(CLASS_NAMES.get(worst_iou, str(worst_iou)) if worst_iou else None),
            worst_iou_delta=(float(d_iou[worst_iou]) if worst_iou else None),
            worst_fp_class=(CLASS_NAMES.get(worst_fp, str(worst_fp)) if worst_fp else None),
            worst_fp_delta_pixels=(float(d_fp[worst_fp]) if worst_fp else None)))
    return rows


def main():
    res = dict(
        part="V2b 终考后离线深挖",
        note="只读 dense_fog 6 份 test_cm_*.npz 与已有汇总 JSON；零前向、零重训；6 份已做 ids/seq/GT 全对齐校验",
        side_effect_attribution=side_effect_attribution(),
        three_direction_comparison=three_direction_comparison(),
        failure_cases_top10=failure_cases())
    jp = os.path.join(AUD, "v2b_final_test_deepdive.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, allow_nan=False)

    # 报告
    L = []; A = L.append
    A("# V2b 终考后离线深挖报告\n")
    A("> 只读 dense_fog 6 份逐帧 CM 与已有汇总 JSON；零前向、零重训；副作用/失败案例仅针对 dense_fog。\n")
    A("## 1. 副作用归因：dense_fog 空白帧误报集中在哪些帧\n")
    se = res["side_effect_attribution"]
    for name, r in se.items():
        A(f"### {name}（class {r['class_id']}）")
        A(f"- 空白帧 {r['n_blank_frames_mean']} 帧；full_v2 总误报 {r['total_fp_full_v2']:.0f}px（{r['frames_with_fp_full_v2']} 帧）→ "
          f"v2b 总误报 {r['total_fp_v2b']:.0f}px（{r['frames_with_fp_v2b']} 帧）")
        A(f"- 单帧均值 {r['mean_fp_full_v2']:.1f}px → {r['mean_fp_v2b']:.1f}px")
        A("")
        A("| frame_id | 序列 | full_v2 FP | v2b FP | ΔFP |")
        A("|---|---|---:|---:|---:|")
        for t in r["top15_worst_frames"][:10]:
            A(f"| {t['frame_id']} | {t['seq']} | {t['full_v2_fp']:.0f} | {t['v2b_fp']:.0f} | +{t['delta_fp']:.0f} |")
        A("")
    A("## 2. 三方向统一对比表\n")
    tc = res["three_direction_comparison"]
    A(tc["note"] + "\n")
    A("| 方向 | 划分 | 裁决 | 主臂 F2 | 对比臂 F2 | ΔF2 | 四天气等权 ΔF2 |")
    A("|---|---|---|---:|---:|---:|---:|")
    d19, d20, d21 = tc["direction_19"], tc["direction_20"], tc["direction_21"]
    A(f"| 十九/二十(V1) | {d19['split']} | {d19['verdict']} | {d19['dense_fog_test']['full_F2']:.5f} | "
      f"{d19['dense_fog_test']['pair_F2']:.5f} | {d19['dense_fog_test']['delta_F2']:+.5f} | {d19['four_weather_delta_F2']:+.5f} |")
    A(f"| 二十(V2) | {d20['split']} | {d20['verdict']} | {d20['dense_fog_val']['full_v2_F2']:.5f} | "
      f"{d20['dense_fog_val']['pair_v2_F2']:.5f} | {d20['dense_fog_val']['delta_F2']:+.5f} | — |")
    A(f"| 二十一(V2b) | {d21['split']} | {d21['verdict']} | {d21['dense_fog_test']['full_v2_F2']:.5f} | "
      f"{d21['dense_fog_test']['v2b_F2']:.5f} | {d21['dense_fog_test']['delta_F2']:+.5f} | {d21['four_weather_delta_F2']:+.5f} |")
    A("")
    for d in (d19, d20, d21):
        A(f"- **{d['name']}**：{d['conclusion']}")
    A("")
    A("## 3. 失败案例：dense_fog ΔF2 最差 Top-10 帧\n")
    A("| frame_id | 序列 | ΔF2 | v2b F2 | 有sign | 有trunk | 主丢失类(ΔIoU) | 主误报类(ΔFP) |")
    A("|---|---|---:|---:|---|---|---|---|")
    for r in res["failure_cases_top10"]:
        A(f"| {r['frame_id']} | {r['seq']} | {r['delta_F2']:+.4f} | {r['v2b_F2']:.4f} | "
          f"{r['has_sign']} | {r['has_trunk']} | "
          f"{r['worst_iou_class']}({r['worst_iou_delta']:+.3f}) | "
          f"{r['worst_fp_class']}(+{r['worst_fp_delta_pixels']:.0f}) |")
    A("")
    A("> 全部指标由既有 CM 离线统计，未访问新的 test 帧。")
    mp = os.path.join(AUD, "v2b_final_test_deepdive_report.md")
    with open(mp, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(json.dumps(dict(json=jp, report=mp,
                          sign_top=len(se["traffic-sign"]["top15_worst_frames"]),
                          trunk_top=len(se["trunk"]["top15_worst_frames"]),
                          failures=len(res["failure_cases_top10"])),
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
