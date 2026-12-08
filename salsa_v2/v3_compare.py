# -*- coding: utf-8 -*-
"""V3 任务3：Seed42 四臂同台独立复评（仅 dense_fog val 78 帧）。

四臂：full_v2 / full_pair_v2 / full_lovasz_v2b / full_lovasz_all_s42。
指标：frame-wise mIoU(F2, Δ vs full_v2 & vs V2b, 帧/序列 CI, clean 11 帧, K/H/S)、
global mIoU、excl_sign(16类)、truck(4) IoU&TP、traffic-sign(19) IoU/正帧召回/精度、
空白帧误报(无sign 32帧/无trunk 26帧)、pred==0 漏检监控。
输出 v3_pilot_s42/v3_pilot_s42_compare.json + 报告。只读 val，不碰 test。
"""
import os
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
V3 = os.path.join(OUT, "v3_pilot_s42")
NC = 20
BOOT_SEED = 20261207
N_BOOT = 10000
ARMS = ("full_v2", "full_pair_v2", "full_lovasz_v2b", "full_lovasz_all_s42")


def cm_path(arm):
    if arm == "full_lovasz_v2b":
        return os.path.join(OUT, "v2b_seed42", "val_cm_full_lovasz_v2b_s42.npz")
    if arm == "full_lovasz_all_s42":
        return os.path.join(V3, "val_cm_full_lovasz_all_s42.npz")
    return os.path.join(OUT, f"val_cm_{arm}_s42.npz")


def load(arm):
    p = cm_path(arm)
    if not os.path.isfile(p):
        raise FileNotFoundError(p)
    with np.load(p) as z:
        cm = z["cm"].astype(np.float64).copy(); cm[..., 0] = 0.0
        d = dict(ids=z["ids"], seq=z["seq"], cm=cm)
        # pred==0 漏检监控：仅 lovasz_all 新 NPZ 含逐像素统计；历史三臂 CM 无此字段。
        if "pred0_valid" in z.files and "valid_total" in z.files:
            vt = int(z["valid_total"])
            d["pred0_frac"] = (int(z["pred0_valid"]) / vt) if vt > 0 else None
            d["pred0_valid"] = int(z["pred0_valid"]); d["valid_total"] = vt
        else:
            d["pred0_frac"] = None
        return d


def boot_ci(delta, groups, seed):
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    sizes = np.bincount(inv); totals = np.bincount(inv, weights=np.asarray(delta, float))
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(sizes), size=(N_BOOT, len(sizes)))
    vals = totals[draws].sum(1) / np.maximum(sizes[draws].sum(1), 1)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def f2_frame(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    un = cm.sum(-1) + cm.sum(-2) - tp
    h, d = tp[..., 1:], un[..., 1:]
    pr = d > 0
    o = np.divide(h, d, out=np.zeros_like(h), where=pr)
    return np.where(pr.sum(-1) > 0, o.sum(-1) / np.maximum(pr.sum(-1), 1), np.nan)


def frame_khs(cm):
    tp = np.diag(cm); un = cm.sum(0) + cm.sum(1) - tp; gt = cm.sum(0)
    K = [c for c in range(1, NC) if gt[c] > 0 and un[c] > 0]
    H = [c for c in range(1, NC) if gt[c] == 0 and un[c] > 0]
    S = sum(tp[c] / un[c] for c in K) if K else 0.0
    return dict(K=len(K), H=len(H), S=float(S), F=float(S / (len(K) + len(H))) if (K or H) else float("nan"))


def blank_fp(cm_stack, c):
    gt = cm_stack.sum(1)[:, c]
    absent = gt == 0
    fp = cm_stack[absent, c, :].sum(1) - cm_stack[absent, c, c]
    return dict(n_absent=int(absent.sum()), fp_pixels=int(fp.sum()), frames_with_fp=int((fp > 0).sum()))


def class_stats(cms, c):
    cs = cms.sum(0)
    tp = float(cs[c, c]); pred = float(cs[c, :].sum()); gt = float(cs[:, c].sum())
    un = pred + gt - tp
    gt_frame = cms.sum(1)[:, c]
    pos = gt_frame > 0
    recall = float(cms[pos, c, c].sum() / gt_frame[pos].sum()) if pos.any() and gt_frame[pos].sum() > 0 else None
    precision = float(cms[pos, c, c].sum() / cms[pos, c, :].sum()) if pos.any() and cms[pos, c, :].sum() > 0 else None
    return dict(iou=float(tp / un) if un > 0 else None, tp=int(tp),
                recall_pos=recall, precision_pos=precision)


def main():
    os.makedirs(V3, exist_ok=True)
    data = {a: load(a) for a in ARMS}
    ref = data["full_v2"]
    ids0, seq0 = ref["ids"], ref["seq"]
    gt0 = ref["cm"].sum(1)[:, 1:]
    for a, d in data.items():
        if not (np.array_equal(ids0, d["ids"]) and np.array_equal(seq0, d["seq"])):
            raise ValueError(f"V3 compare alignment fail ids/seq {a}")
        if not np.array_equal(gt0, d["cm"].sum(1)[:, 1:]):
            raise ValueError(f"V3 compare alignment fail GT {a}")

    # clean / overlap（val∩train 序列）
    with open(os.path.join(ROOT, "02_processed", "splits", "dense_fog_split.json"), encoding="utf-8") as f:
        split = json.load(f)
    tr_seq = set(x.rsplit("_", 1)[0] for x in split["train"])
    is_ov = np.asarray([x.rsplit("_", 1)[0] in tr_seq for x in ids0])
    clean_mask = ~is_ov

    per_arm = {}
    F = {}
    for a in ARMS:
        cm = data[a]["cm"]
        F[a] = f2_frame(cm)
        cs = cm.sum(0)
        gm = float(np.mean([np.diag(cs)[c] / (cs.sum(0)[c] + cs.sum(1)[c] - np.diag(cs)[c])
                            for c in range(1, NC) if (cs.sum(0)[c] + cs.sum(1)[c] - np.diag(cs)[c]) > 0]))
        ex = [c for c in range(1, NC) if c != 19 and (cs.sum(0)[c] + cs.sum(1)[c] - np.diag(cs)[c]) > 0]
        excl = float(np.mean([np.diag(cs)[c] / (cs.sum(0)[c] + cs.sum(1)[c] - np.diag(cs)[c]) for c in ex]))
        khs = frame_khs(cm[0])  # 以帧0为例，报告用均值
        khs_mean = dict(
            mean_K=float(np.mean([frame_khs(x)["K"] for x in cm])),
            mean_H=float(np.mean([frame_khs(x)["H"] for x in cm])),
            mean_S=float(np.mean([frame_khs(x)["S"] for x in cm])))
        per_arm[a] = dict(
            F2_mean=float(np.nanmean(F[a])), global_miou=gm, excl_sign=excl,
            truck=class_stats(cm, 4), sign=class_stats(cm, 19),
            sign_absent=blank_fp(cm, 19), trunk_absent=blank_fp(cm, 16),
            khs=khs_mean,
            clean_F2=float(np.nanmean(F[a][clean_mask])), overlap_F2=float(np.nanmean(F[a][is_ov])),
            pred0_frac=data[a]["pred0_frac"])  # 仅 lovasz_all 新 NPZ 含真值，历史三臂为 None

    # Δ vs full_v2 / vs V2b + CI（帧/序列）+ clean
    delta = {}
    for a in ARMS[1:]:
        d = F[a] - F["full_v2"]
        delta[a] = dict(
            delta_F2=float(np.nanmean(d)),
            frame_ci=boot_ci(d, np.arange(len(ids0)), BOOT_SEED),
            seq_ci=boot_ci(d, seq0, BOOT_SEED + 1),
            clean_delta_F2=float(np.nanmean(d[clean_mask])),
            delta_vs_v2b=float(np.nanmean(F[a] - F["full_lovasz_v2b"])))

    res = dict(
        part="V3 任务3：Seed42 四臂同台独立复评（dense_fog val 78 帧）",
        note="仅 val；FP32/batch1；frame-wise mIoU=s08 y>0 口径；pred0_frac 对 lovasz_all 由前向逐像素统计给出，历史三臂 CM 不含该字段记为 null",
        per_arm=per_arm, delta=delta,
        pred0_note="pred==0 漏检监控：v3_eval_lovasz_all 已落盘 pred0_valid/valid_total；历史三臂 val CM 无逐像素信息故为 null")
    jp = os.path.join(V3, "v3_pilot_s42_compare.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, allow_nan=False)

    L = []; A = L.append
    A("# V3 Seed42 四臂同台复评报告（dense_fog val）\n")
    A("| 臂 | frame F2 | global | excl_sign | truck IoU | sign IoU | sign召回 | sign FP(无牌32帧) | trunk FP(无干26帧) | clean F2 |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in ARMS:
        r = per_arm[a]
        srec = r['sign']['recall_pos'] if r['sign']['recall_pos'] is not None else float('nan')
        A(f"| {a} | {r['F2_mean']:.5f} | {r['global_miou']:.5f} | {r['excl_sign']:.5f} | "
          f"{(r['truck']['iou'] or 0):.5f} | {(r['sign']['iou'] or 0):.5f} | {srec:.4f} | "
          f"{r['sign_absent']['fp_pixels']:.0f} | {r['trunk_absent']['fp_pixels']:.0f} | {r['clean_F2']:.5f} |")
    A("\n## Δ vs full_v2（帧/序列 CI）\n")
    for a, d in delta.items():
        A(f"- **{a}**: ΔF2={d['delta_F2']:+.5f}, frame CI=[{d['frame_ci'][0]:+.5f},{d['frame_ci'][1]:+.5f}], "
          f"seq CI=[{d['seq_ci'][0]:+.5f},{d['seq_ci'][1]:+.5f}], clean ΔF2={d['clean_delta_F2']:+.5f}, "
          f"vs V2b={d['delta_vs_v2b']:+.5f}")
    A("\n> pred==0 漏检监控：lovasz_all 由 eval 前向逐像素统计直接给出；历史三臂 val CM 不含逐像素信息，记为 null（非 0、非缺失）。")
    mp = os.path.join(V3, "v3_pilot_s42_compare_report.md")
    with open(mp, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(json.dumps(dict(json=jp, report=mp, arms=len(ARMS)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
