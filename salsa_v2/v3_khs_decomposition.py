# -*- coding: utf-8 -*-
"""V3 任务1（0 GPU，纯离线）：逐帧 F = S/(K+H) 恒等式拆解。

读 dense_fog val 的 9 份逐帧 CM（full_v2 / full_pair_v2 / full_lovasz_v2b × 42/123/2024），
逐帧验证：对 valid_cm（清零第0列），
  K = 该帧真值出现的有效类数（1..19 中 GT>0，即 cm[:,c].sum()>0）
  H = 该帧真值缺席(GT==0)但预测出现(union>0)的类数
  S = K 个存在类的 IoU 之和
  F_frame = union>0 全类 mIoU = S/(K+H)（严格恒等式，误差<=1e-12）
  Δ_denom = S*H/(K*(K+H))（只对 K 个存在类平均 vs 实际评估的差）

输出 outputs/v3_pilot_s42/khs_decomposition_val.json + 报告。只读 val CM，不碰 test。
"""
import os
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
V3 = os.path.join(OUT, "v3_pilot_s42")
SEEDS = (42, 123, 2024)
ARMS = ("full_v2", "full_pair_v2", "full_lovasz_v2b")
NC = 20
CLASS_NAMES = {
    5: "other-vehicle", 6: "person", 9: "road", 15: "vegetation",
    16: "trunk", 18: "pole", 19: "traffic-sign",
}


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def cm_path(arm, seed):
    if arm == "full_lovasz_v2b":
        return os.path.join(OUT, f"v2b_seed{seed}", f"val_cm_full_lovasz_v2b_s{seed}.npz")
    return os.path.join(OUT, f"val_cm_{arm}_s{seed}.npz")


def load(arm, seed):
    p = cm_path(arm, seed)
    if not os.path.isfile(p):
        raise FileNotFoundError(p)
    with np.load(p) as z:
        cm = z["cm"].astype(np.float64).copy()
        cm[..., 0] = 0.0
        return dict(ids=z["ids"], seq=z["seq"], cm=cm)


def frame_khs(cm):
    """单帧 K/H/S/F/Δ_denom。cm 已清零第0列 (20,20)。"""
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    gt = cm.sum(0)  # 列和 = GT support（清零第0列后类1..19）
    # K：真值出现类（GT>0）且 union>0（有监督）
    K_cls = [c for c in range(1, NC) if gt[c] > 0 and union[c] > 0]
    K = len(K_cls)
    # H：真值缺席（GT==0）但预测出现（union>0）
    H_cls = [c for c in range(1, NC) if gt[c] == 0 and union[c] > 0]
    H = len(H_cls)
    S = float(sum(tp[c] / union[c] for c in K_cls)) if K_cls else 0.0
    # F_frame = union>0 类 mIoU（评估器口径，类0 排除）
    present = [c for c in range(1, NC) if union[c] > 0]
    F = float(np.mean([tp[c] / union[c] for c in present])) if present else float("nan")
    denom = float(S / (K + H)) if (K + H) > 0 else float("nan")
    d_denom = float(S * H / (K * (K + H))) if K > 0 and (K + H) > 0 else 0.0
    return dict(K=K, H=H, S=S, F=F, denom=denom, abs_err=abs(F - denom),
                d_denom=d_denom, H_cls=H_cls, K_cls=K_cls)


def absent_abs_classes(cm, c):
    """该帧 GT 无类 c 但预测出现类 c 的像素数（valid 后 cm[c,:] 行和即 FP）。"""
    gt = cm.sum(0)[c]
    if gt > 0:
        return None
    return float(cm[c, :].sum() - cm[c, c])


def main():
    os.makedirs(V3, exist_ok=True)
    data = {}
    for arm in ARMS:
        for s in SEEDS:
            data[(arm, s)] = load(arm, s)
    # 对齐校验：9 份 ids/seq/GT 必须逐帧一致
    ref = data[("full_v2", 42)]
    ids0, seq0 = ref["ids"], ref["seq"]
    # cm 形状 (N, pred, true)；逐帧 GT support = cm.sum(axis=1) → (N,20)
    gt0 = ref["cm"].sum(1)[:, 1:]
    for k, d in data.items():
        if not (np.array_equal(ids0, d["ids"]) and np.array_equal(seq0, d["seq"])):
            raise ValueError(f"KHS alignment fail ids/seq {k}")
        if not np.array_equal(gt0, d["cm"].sum(1)[:, 1:]):
            raise ValueError(f"KHS alignment fail GT {k}")

    per_arm_seed = {}
    max_abs_err = 0.0
    for arm in ARMS:
        for s in SEEDS:
            frames = [frame_khs(cm) for cm in data[(arm, s)]["cm"]]
            err = max(f["abs_err"] for f in frames)
            max_abs_err = max(max_abs_err, err)
            per_arm_seed[f"{arm}_s{s}"] = dict(
                mean_K=float(np.mean([f["K"] for f in frames])),
                mean_H=float(np.mean([f["H"] for f in frames])),
                mean_S_over_K=float(np.mean([f["S"] / f["K"] if f["K"] else 0 for f in frames])),
                mean_d_denom=float(np.mean([f["d_denom"] for f in frames])),
                mean_F=float(np.nanmean([f["F"] for f in frames])),
                max_abs_err=float(err),
                frames=frames)

    if max_abs_err > 1e-12:
        raise RuntimeError(f"[ABORT] K/H/S identity violated: max_abs_err={max_abs_err}")

    # 三臂 3 种子均值 + 按 K 分层
    arm_summary = {}
    for arm in ARMS:
        rows = [per_arm_seed[f"{arm}_s{s}"] for s in SEEDS]
        arm_summary[arm] = dict(
            mean_K=float(np.mean([r["mean_K"] for r in rows])),
            mean_H=float(np.mean([r["mean_H"] for r in rows])),
            mean_S_over_K=float(np.mean([r["mean_S_over_K"] for r in rows])),
            mean_d_denom=float(np.mean([r["mean_d_denom"] for r in rows])),
            mean_F=float(np.mean([r["mean_F"] for r in rows])))

    # 按 K 分层（用 full_v2 s42 的 K 作为分层基准，三种子 K 应一致因 GT 相同）
    K_base = np.array([f["K"] for f in per_arm_seed["full_v2_s42"]["frames"]])
    layers = [("K<=7", K_base <= 7), ("8<=K<=10", (K_base >= 8) & (K_base <= 10)), ("K>=11", K_base >= 11)]
    by_layer = {}
    for name, mask in layers:
        n = int(mask.sum())
        if n == 0:
            by_layer[name] = dict(n_frames=0)
            continue
        row = dict(n_frames=n)
        for arm in ARMS:
            fs = [per_arm_seed[f"{arm}_s{s}"]["frames"] for s in SEEDS]
            dF = float(np.mean([np.mean([fsi[i]["F"] for i in range(len(K_base)) if mask[i]])
                                for fsi in fs]))
            dH = float(np.mean([np.mean([fsi[i]["H"] for i in range(len(K_base)) if mask[i]])
                                for fsi in fs]))
            row[arm] = dict(mean_F=dF, mean_H=dH)
        # 缺席类 H+1 事件（相对 full_v2）：各类从 gt==0&union==0 变 gt==0&union>0 的次数
        triggers = {}
        for c in (19, 16, 5, 6):
            cnt = 0
            pix = 0.0
            for i in range(len(K_base)):
                if not mask[i]:
                    continue
                base = data[("full_v2", 42)]["cm"][i]
                v2b = data[("full_lovasz_v2b", 42)]["cm"][i]
                if base.sum(0)[c] == 0 and absent_abs_classes(base, c) == 0:
                    fp = absent_abs_classes(v2b, c)
                    if fp is not None and fp > 0:
                        cnt += 1
                        pix += fp
            triggers[CLASS_NAMES.get(c, str(c))] = dict(h_plus_1_events=cnt, fp_pixels=float(pix))
        row["absent_class_triggers_full_v2_to_v2b"] = triggers
        by_layer[name] = row

    res = dict(
        part="V3 任务1：K/H/S 恒等式拆解（dense_fog val, 纯离线）",
        note="只读 9 份 val CM；F_frame = S/(K+H) 逐帧严格验证；Δ_denom 为分母拖累",
        identity="F_frame = S/(K+H)", max_abs_err=float(max_abs_err), tol=1e-12,
        per_arm_seed=per_arm_seed, arm_summary=arm_summary, by_K_layer=by_layer)
    jp = os.path.join(V3, "khs_decomposition_val.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, allow_nan=False)

    L = []; A = L.append
    A("# V3 任务1：K/H/S 恒等式拆解报告（dense_fog val）\n")
    A(f"> 恒等式 F_frame = S/(K+H) 逐帧验证：max_abs_err = **{max_abs_err:.2e}**（阈值 1e-12，通过）。\n")
    A("## 三臂 3 种子均值\n")
    A("| 臂 | 平均 K | 平均 H | 平均 S/K | 平均 Δ_denom | 平均 F_frame |")
    A("|---|---:|---:|---:|---:|---:|")
    for arm in ARMS:
        r = arm_summary[arm]
        A(f"| {arm} | {r['mean_K']:.3f} | {r['mean_H']:.3f} | {r['mean_S_over_K']:.5f} | "
          f"{r['mean_d_denom']:.5f} | {r['mean_F']:.5f} |")
    A("\n## 按 K 分层（full_v2→v2b）\n")
    for name, row in by_layer.items():
        if row.get("n_frames", 0) == 0:
            continue
        A(f"### {name}（{row['n_frames']} 帧）")
        A("| 臂 | 平均 F | 平均 H |")
        A("|---|---:|---:|")
        for arm in ARMS:
            A(f"| {arm} | {row[arm]['mean_F']:.5f} | {row[arm]['mean_H']:.3f} |")
        A("- 缺席类 H+1 事件（full_v2→v2b）: " +
          ", ".join(f"{k}:{v['h_plus_1_events']}次/{v['fp_pixels']:.0f}px"
                    for k, v in row["absent_class_triggers_full_v2_to_v2b"].items()))
        A("")
    mp = os.path.join(V3, "khs_decomposition_report.md")
    with open(mp, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(json.dumps(dict(json=jp, report=mp, max_abs_err=max_abs_err, tol=1e-12),
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
