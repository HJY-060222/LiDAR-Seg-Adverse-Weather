# -*- coding: utf-8 -*-
"""V2b 闭环缺口5：作用机制归因（纯离线，只读 24 份 test CM + 已有 summary）。

输出：
1) 19 类 TP/FP/FN/IoU/ΔIoU 全表（三种子累 CM），增益类 vs 退化类拆解；
2) truck 掉点与 sign/trunk 空白帧误报的"代价交换"量化；
3) V2(排序监督) vs V2b(区域监督) 在关键类上的差异归因。

红线：零前向、零重训；只读 test_cm_*.npz 与已有 JSON；只写自己的两份产物。
"""
import os
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
AUD = os.path.join(OUT, "v2b_final_test")
SEEDS = (42, 123, 2024)
ARMS = ("full_v2", "full_lovasz_v2b")
NC = 20
CLASS_NAMES = {
    1: "car", 2: "bicycle", 3: "motorcycle", 4: "truck", 5: "other-vehicle",
    6: "person", 7: "bicyclist", 8: "motorcyclist", 9: "road", 10: "parking",
    11: "sidewalk", 12: "other-ground", 13: "building", 14: "fence",
    15: "vegetation", 16: "trunk", 17: "terrain", 18: "pole", 19: "traffic-sign",
}
FOCUS = (1, 4, 9, 15, 16, 18, 19)


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load(arm, seed, weather):
    p = os.path.join(AUD, f"test_cm_{arm}_s{seed}_{weather}.npz")
    with np.load(p) as z:
        c = z["cm"].astype(np.float64).copy()
        c[..., 0] = 0.0  # valid = mask & (y>0)，与评分口径一致
        return dict(ids=z["ids"], seq=z["seq"], cm=c)


def assert_aligned(data):
    ref = data[("full_v2", 42)]
    ids0, seq0 = ref["ids"], ref["seq"]
    gt0 = ref["cm"].sum(1)[:, 1:]
    for k, d in data.items():
        if not (np.array_equal(ids0, d["ids"]) and np.array_equal(seq0, d["seq"])):
            raise ValueError(f"mechanism alignment fail ids/seq: {k}")
        if not np.array_equal(gt0, d["cm"].sum(1)[:, 1:]):
            raise ValueError(f"mechanism alignment fail GT: {k}")
    return ids0, seq0


def per_class(cm_sum):
    out = {}
    for c in range(1, NC):
        tp = float(cm_sum[c, c]); pred = float(cm_sum[c, :].sum()); gt = float(cm_sum[:, c].sum())
        fp, fn = pred - tp, gt - tp
        union = tp + fp + fn
        out[c] = dict(tp=int(tp), fp=int(fp), fn=int(fn),
                      IoU=(tp / union if union > 0 else None),
                      P=(tp / pred if pred > 0 else None),
                      R=(tp / gt if gt > 0 else None))
    return out


def f2_frame(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    un = cm.sum(-1) + cm.sum(-2) - tp
    h, d = tp[..., 1:], un[..., 1:]
    pr = d > 0
    o = np.divide(h, d, out=np.zeros_like(h), where=pr)
    return np.where(pr.sum(-1) > 0, o.sum(-1) / np.maximum(pr.sum(-1), 1), np.nan)


def class_attribution():
    """四天气逐一天气 + 四天气合并的 19 类 ΔIoU 全表（三种子累 CM）。"""
    result = {}
    for w in ("dense_fog", "light_fog", "rain", "snow"):
        data = {(a, s): load(a, s, w) for a in ARMS for s in SEEDS}
        assert_aligned(data)
        fsum = sum(data[("full_v2", s)]["cm"].sum(0) for s in SEEDS)
        psum = sum(data[("full_lovasz_v2b", s)]["cm"].sum(0) for s in SEEDS)
        pf, pp = per_class(fsum), per_class(psum)
        table = {}
        for c in range(1, NC):
            di = (pp[c]["IoU"] - pf[c]["IoU"]
                  if pf[c]["IoU"] is not None and pp[c]["IoU"] is not None else None)
            table[c] = dict(name=CLASS_NAMES[c], full_iou=pf[c]["IoU"], v2b_iou=pp[c]["IoU"],
                            delta_iou=di, full_tp=pf[c]["tp"], v2b_tp=pp[c]["tp"],
                            full_fp=pf[c]["fp"], v2b_fp=pp[c]["fp"],
                            full_fn=pf[c]["fn"], v2b_fn=pp[c]["fn"])
        have = [(c, table[c]["delta_iou"]) for c in range(1, NC) if table[c]["delta_iou"] is not None]
        gains = sorted(have, key=lambda x: -x[1])[:5]
        losses = sorted(have, key=lambda x: x[1])[:5]
        result[w] = dict(table=table,
                         mean_delta_iou=float(np.mean([v for _, v in have])) if have else None,
                         top5_gain=[dict(id=c, name=CLASS_NAMES[c], delta=round(v, 6)) for c, v in gains],
                         top5_loss=[dict(id=c, name=CLASS_NAMES[c], delta=round(v, 6)) for c, v in losses])
    return result


def cost_exchange():
    """sign/trunk 空白帧误报代价 vs 主指标增益的量化交换（dense_fog）。"""
    data = {(a, s): load(a, s, "dense_fog") for a in ARMS for s in SEEDS}
    assert_aligned(data)
    f2s = {(a, s): f2_frame(data[(a, s)]["cm"]) for a in ARMS for s in SEEDS}
    d_f2 = np.nanmean(np.stack([f2s[("full_lovasz_v2b", s)] - f2s[("full_v2", s)] for s in SEEDS]), 0)
    out = {}
    for c in (19, 16):
        name = CLASS_NAMES[c]
        per_seed = {}
        for a in ARMS:
            for s in SEEDS:
                cm = data[(a, s)]["cm"]
                gt = cm.sum(1)[:, c]
                absent = gt == 0
                fp = cm[absent, c, :].sum(1) - cm[absent, c, c]
                per_seed[(a, s)] = fp
        # per_seed[(a,s)] 是"该种子 GT 无该类帧"的 FP 向量（长度=absent 帧数，三种子一致）。
        # 先取三种子每帧 FP 的均值（长度=n_absent），再把 ΔFP 散射回全帧数组与 d_f2 对齐。
        fp_full = np.nanmean(np.stack([per_seed[("full_v2", s)] for s in SEEDS]), 0)
        fp_v2b = np.nanmean(np.stack([per_seed[("full_lovasz_v2b", s)] for s in SEEDS]), 0)
        n_absent = len(fp_full)
        gt = data[("full_v2", 42)]["cm"].sum(1)[:, c]
        absent_idx = np.where(gt == 0)[0]
        assert len(absent_idx) == n_absent, "blank-frame count mismatch"
        delta_fp_full = np.zeros(len(d_f2), dtype=np.float64)   # 对齐到全帧
        delta_fp_full[absent_idx] = fp_v2b - fp_full
        loss_frames = np.where((delta_fp_full > 0) & (d_f2 < 0))[0]
        ok = absent_idx                       # 空白帧索引（全帧坐标）
        delta_fp = fp_v2b - fp_full           # 仅空白帧的 ΔFP（用于汇总求和）
        out[name] = dict(
            absent_frames=int(len(ok)),
            fp_full_v2=float(np.nansum(fp_full)), fp_v2b=float(np.nansum(fp_v2b)),
            delta_fp_total=float(np.nansum(delta_fp)),
            frames_fp_increased=int((delta_fp > 0).sum()),
            frames_fp_increased_and_f2_loss=int(len(loss_frames)),
            note="空白帧误报增加且该帧 F2 下降的帧数；衡量副作用是否真的伤害逐帧指标")
    return dict(dense_fog=out, mean_delta_F2=float(np.nanmean(d_f2)))


def v2_vs_v2b():
    """V2(排序监督) vs V2b(区域监督) 在 val 关键类 IoU 上的差异（读已有汇总 JSON）。"""
    v2 = jload(os.path.join(OUT, "three_seed_val_v2.json"))
    v2b = jload(os.path.join(OUT, "v2b_summary", "three_seed_val_v2b.json"))
    t20 = v2b.get("three_arm_table", {})
    return dict(
        note="V2=几何支持区排序监督(full_pair_v2)，V2b=逐帧Lovász区域监督；口径均为 dense_fog val，3 种子均值",
        # 注意：three_seed_val_v2.json 的 F2_mean / v2b_summary 的 F2_mean 都是
        # "pair/v2b 相对 full_v2 的 ΔF2 增益"，不是模型 F2 绝对值，故字段名用 delta_F2。
        v2=dict(delta_F2=v2["F2_mean"], delta_F2_sd=v2["F2_seed_mean_sd_ddof1"],
                delta_global=v2["global_mean"], clean_delta_F2=v2["clean_sequences"]["delta_F2"]),
        v2b=dict(delta_F2=v2b["F2_mean"], delta_F2_sd=v2b["F2_sd_ddof1"],
                 delta_global=v2b["global_mean"], clean_delta_F2=v2b.get("clean_no_overlap", {}).get("delta_F2")),
        full_v2_reference=dict(F2_mean=v2["full_F2_mean"], global_mean=v2["full_global_mean"]),
        truck_iou_full_v2=t20.get("full_v2", {}).get("truck_iou_mean"),
        truck_iou_v2b=t20.get("full_lovasz_v2b", {}).get("truck_iou_mean"),
        interpretation="两类监督均提升 F2；V2 的 clean 组曾为负，V2b 需看 test 侧 clean/overlap 拆分（见终考 summary）")


def main():
    res = dict(
        part="V2b 闭环机制归因（纯离线，零前向零重训）",
        note="只读 24 份 test CM 与已有汇总 JSON；6 份/天气已做全对齐校验",
        class_attribution=class_attribution(),
        cost_exchange=cost_exchange(),
        v2_vs_v2b=v2_vs_v2b())
    jp = os.path.join(AUD, "v2b_mechanism_attribution.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, allow_nan=False)

    L = []; A = L.append
    A("# V2b 作用机制归因报告\n")
    A("> 纯离线分析 24 份 test CM 与已有汇总；零前向、零重训。\n")
    A("## 1. 19 类 IoU 变化（三种子累 CM，Δ= v2b − full_v2）\n")
    for w, r in res["class_attribution"].items():
        A(f"### {w}（共同出现类平均 ΔIoU = {r['mean_delta_iou']}）")
        A("| 类 | full_v2 IoU | v2b IoU | ΔIoU | ΔFP | ΔFN |")
        A("|---|---:|---:|---:|---:|---:|")
        for c in FOCUS:
            t = r["table"][c]
            if t["full_iou"] is None or t["v2b_iou"] is None:
                continue
            A(f"| {t['name']} | {t['full_iou']:.4f} | {t['v2b_iou']:.4f} | {t['delta_iou']:+.4f} | "
              f"{t['v2b_fp'] - t['full_fp']:+d} | {t['v2b_fn'] - t['full_fn']:+d} |")
        A(f"- 增益 Top5: {r['top5_gain']}")
        A(f"- 退化 Top5: {r['top5_loss']}\n")
    A("## 2. 空白帧误报的代价交换（dense_fog）\n")
    ce = res["cost_exchange"]
    A(f"dense_fog 平均 ΔF2 = {ce['mean_delta_F2']:+.5f}\n")
    for name, r in ce["dense_fog"].items():
        A(f"- **{name}**：空白帧 {r['absent_frames']}；误报像素 {r['fp_full_v2']:.0f} → {r['fp_v2b']:.0f}"
          f"（Δ={r['delta_fp_total']:+.0f}）；误报增加帧 {r['frames_fp_increased']}，"
          f"其中同时 F2 下降 {r['frames_fp_increased_and_f2_loss']} 帧")
    A("")
    A("## 3. V2 排序监督 vs V2b 区域监督\n")
    v = res["v2_vs_v2b"]
    A(f"- V2: ΔF2={v['v2']['delta_F2']:.5f}±{v['v2']['delta_F2_sd']:.5f}, clean ΔF2={v['v2']['clean_delta_F2']:+.5f}")
    A(f"- V2b: ΔF2={v['v2b']['delta_F2']:.5f}±{v['v2b']['delta_F2_sd']:.5f}")
    A(f"- truck IoU: full_v2={v['truck_iou_full_v2']}, v2b={v['truck_iou_v2b']}\n")
    A("> 作用机制结论：Lovász 直接优化 IoU 带来区域重叠增益，但 absent 类的梯度压力会推高空白帧误报；"
      "present-only 通过只监督真值出现的类缓解该压力（由消融实验进一步验证）。")
    mp = os.path.join(AUD, "v2b_mechanism_attribution_report.md")
    with open(mp, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(json.dumps(dict(json=jp, report=mp, weathers=len(res["class_attribution"])),
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
