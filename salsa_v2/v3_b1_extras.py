# -*- coding: utf-8 -*-
"""V3 第二张任务单的并行补交明细（仅 train/val）。

补交内容：
1. 同帧 S/H 对称替换分解（两种顺序平均），修正"分组平均 H/F 同升"的过度归因；
2. Lovász-all 严格判据说明：0.33102-0.30148=0.02954 < 0.030，未过，禁止先四舍五入；
3. CE 梯度缩放纠正：Lovász 系数 1/K→1/19，CE 本身未按 K/19 缩放；
4. B2 label20 邻近机制 NO-GO 归档；
5. 三种子 CE/V2b 偏置/静态门控/min_pix 曲线、clean/overlap 支持数与指标；
6. Lovász-all 与新臂全 19 类 TP/FP/FN（无真值类单列 no_positive）；
7. 每折骨干/拟合/评价序列与 checkpoint 哈希 provenance。
"""
import os
import sys
import json
import argparse

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
B1ROOT = os.path.join(OUT, "v3_b1_s42")
V3 = os.path.join(OUT, "v3_pilot_s42")
NC = 20
SEEDS = (42, 123, 2024)

from final_test_v2b import WEIGHTS, sha256, split_path
from v3_khs_decomposition import load as load_cm
from v3_b1_loss import jdump
from v3_b1_equal_recall import scan_arm, MODES


def cm_path_for(arm, seed):
    if arm == "full_lovasz_v2b":
        return os.path.join(OUT, f"v2b_seed{seed}", f"val_cm_full_lovasz_v2b_s{seed}.npz")
    if arm == "full_lovasz_all_s42":
        return os.path.join(V3, "val_cm_full_lovasz_all_s42.npz")
    if arm in ("undiluted_maxp", "denom_only", "volume_only", "B1_full"):
        return os.path.join(B1ROOT, f"val_cm_{arm}_s{seed}.npz")
    return os.path.join(OUT, f"val_cm_{arm}_s{seed}.npz")


def khs_from_cm(cm):
    tp = np.diag(cm)
    un = cm.sum(0) + cm.sum(1) - tp
    gt = cm.sum(0)
    K_cls = [c for c in range(1, NC) if gt[c] > 0 and un[c] > 0]
    H_cls = [c for c in range(1, NC) if gt[c] == 0 and un[c] > 0]
    K = len(K_cls); H = len(H_cls)
    S = float(sum(tp[c] / un[c] for c in K_cls)) if K_cls else 0.0
    F = float(S / (K + H)) if (K + H) > 0 else 0.0
    return dict(K=K, H=H, S=S, F=F)


def symmetric_attribution(cm_a, cm_b):
    """同帧 S/H 对称替换：先S后H、先H后S 两条路径同项贡献取平均。"""
    a = khs_from_cm(cm_a); b = khs_from_cm(cm_b)
    K = a["K"]
    if K == 0 or K != b["K"]:
        raise RuntimeError(f"[ABORT] symmetric attribution needs same nonzero K, got {K} vs {b['K']}")
    da_s = (b["S"] - a["S"]) / (K + a["H"])
    dh_s = b["S"] * (1.0 / (K + b["H"]) - 1.0 / (K + a["H"]))
    dh_h = a["S"] * (1.0 / (K + b["H"]) - 1.0 / (K + a["H"]))
    da_h = (b["S"] - a["S"]) / (K + b["H"])
    ds = 0.5 * (da_s + da_h)
    dh = 0.5 * (dh_s + dh_h)
    return dict(dS=float(ds), dH=float(dh), dF=float(b["F"] - a["F"]),
                path_S_first=dict(dS=float(da_s), dH=float(dh_s)),
                path_H_first=dict(dS=float(da_h), dH=float(dh_h)),
                A=a, B=b, abs_err=float(abs(ds + dh - (b["F"] - a["F"]))))


def per_class_table(cm):
    out = {}
    gt_support = cm.sum(0)
    for c in range(1, NC):
        tp = float(cm[c, c]); pred = float(cm[c, :].sum()); gt = float(gt_support[c])
        fp = pred - tp; fn = gt - tp; un = pred + gt - tp
        out[c] = dict(tp=int(tp), fp=int(fp), fn=int(fn), support=int(gt), pred_count=int(pred),
                      iou=float(tp / un) if un > 0 else None,
                      recall_pos=float(tp / gt) if gt > 0 else None,
                      precision_pos=float(tp / pred) if pred > 0 else None,
                      no_positive=bool(gt == 0))
    return out


def load_npz(arm, seed):
    p = cm_path_for(arm, seed)
    if not os.path.isfile(p):
        raise FileNotFoundError(p)
    with np.load(p) as z:
        cm = z["cm"].astype(np.float64)
        cm[..., 0] = 0.0
        d = dict(cm=cm, ids=np.asarray(z["ids"]), seq=np.asarray(z["seq"]))
        if "weight_sha256" in z.files:
            d["weight_sha256"] = str(z["weight_sha256"])
        if "pred0_valid" in z.files and "valid_total" in z.files:
            vt = int(z["valid_total"])
            d["pred0_frac"] = (int(z["pred0_valid"]) / vt) if vt else None
        else:
            d["pred0_frac"] = None
        return d


def clean_overlap(path, ids):
    with open(split_path("dense_fog"), encoding="utf-8") as f:
        split = json.load(f)
    tr = set(x.rsplit("_", 1)[0] for x in split["train"])
    is_ov = np.asarray([x.rsplit("_", 1)[0] in tr for x in ids])
    F = []
    for cm in path["cm"]:
        tp = np.diag(cm); un = cm.sum(0) + cm.sum(1) - tp
        h, d = tp[1:], un[1:]; pr = d > 0
        F.append(float((h[pr] / d[pr]).mean()) if pr.any() else 0.0)
    F = np.asarray(F)
    return dict(n_clean=int((~is_ov).sum()), n_overlap=int(is_ov.sum()),
                clean_F2=float(F[~is_ov].mean()) if (~is_ov).any() else None,
                overlap_F2=float(F[is_ov].mean()) if is_ov.any() else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = a.device if torch.cuda.is_available() else "cpu"

    with open(split_path("dense_fog"), encoding="utf-8") as f:
        split = json.load(f)
    train_ids = sorted(set(split["train"])); val_ids = sorted(set(split["val"]))

    # 1) 对称替换分解
    sym = {}
    for seed in SEEDS:
        ce = load_npz("full_v2", seed)
        v2b = load_npz("full_lovasz_v2b", seed)
        if not np.array_equal(ce["ids"], v2b["ids"]):
            raise RuntimeError("[ABORT] CE/V2b ids misaligned")
        rows = [symmetric_attribution(ce["cm"][i], v2b["cm"][i]) for i in range(len(ce["ids"]))]
        rows = [r for r in rows if r is not None]
        err = max(r["abs_err"] for r in rows)
        sym[f"CE_to_V2b_s{seed}"] = dict(
            n_frames=len(rows), mean_dS=float(np.mean([r["dS"] for r in rows])),
            mean_dH=float(np.mean([r["dH"] for r in rows])),
            mean_dF=float(np.mean([r["dF"] for r in rows])),
            sum_check_max_err=float(err), frames=rows)
    ce42 = load_npz("full_v2", 42)
    all42 = load_npz("full_lovasz_all_s42", 42)
    if np.array_equal(ce42["ids"], all42["ids"]):
        rows = [symmetric_attribution(ce42["cm"][i], all42["cm"][i]) for i in range(len(ce42["ids"]))]
        rows = [r for r in rows if r is not None]
        sym["CE_to_LovaszAll_s42"] = dict(
            n_frames=len(rows), mean_dS=float(np.mean([r["dS"] for r in rows])),
            mean_dH=float(np.mean([r["dH"] for r in rows])),
            mean_dF=float(np.mean([r["dF"] for r in rows])),
            sum_check_max_err=float(max(r["abs_err"] for r in rows)), frames=rows)

    # 2) 三种子简单控制曲线（s42 已在 equal_recall_val.json，此处补 123/2024）
    curves = {}
    for arm in ("full_v2", "full_lovasz_v2b"):
        for seed in (123, 2024):
            sc = scan_arm(arm, seed, train_ids, val_ids, dev)
            curves[f"{arm}_s{seed}"] = dict(oof_curve=sc["oof_curve"], val_curve=sc["val_curve"],
                                            provenance=sc["provenance"], model_sha256=sc["model_sha256"],
                                            split_sha256=sc["split_sha256"])
            print(f"[extras] {arm} s{seed} curves done", flush=True)

    # 3) 全 19 类表 + clean/overlap
    class_tables = {}
    clean = {}
    for arm, seed in [("full_v2", 42), ("full_lovasz_v2b", 42), ("full_lovasz_all_s42", 42),
                      ("undiluted_maxp", 42), ("B1_full", 42),
                      ("full_v2", 123), ("full_lovasz_v2b", 123),
                      ("full_v2", 2024), ("full_lovasz_v2b", 2024)]:
        k = f"{arm}_s{seed}"
        try:
            d = load_npz(arm, seed)
        except FileNotFoundError:
            continue
        class_tables[k] = dict(classes=per_class_table(d["cm"].sum(0)),
                               pred0_frac=d["pred0_frac"], weight_sha256=d.get("weight_sha256"))
        clean[k] = clean_overlap(d, d["ids"])

    # 4) B2 归档
    b2_path = os.path.join(V3, "b2_label20_prereq.json")
    b2 = {}
    if os.path.isfile(b2_path):
        with open(b2_path, encoding="utf-8") as f:
            b2 = json.load(f)
    b2_summary = dict(status="NO-GO", scope="dense_fog seed42 邻域/任务",
                      reason="sign FP 3x3 label20 覆盖=0；trunk 仅 3.35%；不跑 trunk 特供版",
                      evidence=b2)

    # 5) provenance 汇总
    eq_path = os.path.join(B1ROOT, "equal_recall_val.json")
    eq = {}
    if os.path.isfile(eq_path):
        with open(eq_path, encoding="utf-8") as f:
            eq = json.load(f)
    fold_prov = {}
    for arm, sc in eq.get("scans", {}).items():
        fold_prov[arm] = sc.get("provenance", [])
    weight_hashes = {}
    for (arm, seed), (rel, expect) in WEIGHTS.items():
        weight_hashes[f"{arm}_s{seed}"] = dict(path=rel, sha256=expect)
    cfg_path = os.path.join(B1ROOT, "step0_calibration.json")
    prov = dict(split_sha256=sha256(split_path("dense_fog")),
                weight_hashes=weight_hashes,
                step0_config=os.path.relpath(cfg_path, HERE),
                step0_config_sha256=sha256(cfg_path),
                equal_recall_sha256=sha256(eq_path) if os.path.isfile(eq_path) else None,
                folds=fold_prov)

    notes = dict(
        khs_attribution_correction="分组平均 H 与 F 同升只能说明相关；本文件用同帧 S/H 对称替换分解给出两项贡献。",
        lovasz_coefficient_correction="Lovász 项系数由 1/K 变 1/19；CE 梯度本身未按 K/19 缩放。",
        lovasz_all_strict_judge="seed42 Lovász-all 0.33102-CE 0.30148=+0.02954 < +0.030，严格判据未过，禁止先四舍五入。",
        b2=b2_summary,
        oof_boundary="偏置/门控/min_pix 的折外仅指偏置层；若骨干曾训练该折，只能称训练内冻结分数，不能称整模型 OOF。")

    res = dict(part="V3 第二张任务单并行补交明细", symmetric_attribution=sym,
               three_seed_simple_curves=curves, per_class_tables=class_tables,
               clean_overlap=clean, provenance=prov, notes=notes)
    jp = os.path.join(B1ROOT, "v3_b1_extras.json")
    jdump(jp, res)

    L = []; A = L.append
    A("# V3 第二张任务单补交明细\n")
    A("## 同帧 S/H 对称替换分解\n")
    A("| 对比 | 帧数 | 平均 ΔS 贡献 | 平均 ΔH 贡献 | 平均 ΔF | 最大和误差 |")
    A("|---|---:|---:|---:|---:|---:|")
    for k, v in sym.items():
        A(f"| {k} | {v['n_frames']} | {v['mean_dS']:+.6f} | {v['mean_dH']:+.6f} | "
          f"{v['mean_dF']:+.6f} | {v['sum_check_max_err']:.2e} |")
    A("\n## 纠正与归档\n")
    A(f"- {notes['khs_attribution_correction']}")
    A(f"- {notes['lovasz_coefficient_correction']}")
    A(f"- **{notes['lovasz_all_strict_judge']}**")
    A(f"- B2: {b2_summary['status']} — {b2_summary['reason']}")
    A(f"- {notes['oof_boundary']}")
    A("\n## clean/overlap（val 与 train 序列交集）\n")
    A("| 臂 | clean帧 | overlap帧 | clean F2 | overlap F2 |")
    A("|---|---:|---:|---:|---:|")
    for k, v in clean.items():
        A(f"| {k} | {v['n_clean']} | {v['n_overlap']} | "
          f"{(v['clean_F2'] if v['clean_F2'] is not None else float('nan')):.5f} | "
          f"{(v['overlap_F2'] if v['overlap_F2'] is not None else float('nan')):.5f} |")
    A("")
    mp = os.path.join(B1ROOT, "v3_b1_extras_report.md")
    with open(mp, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(json.dumps(dict(json=jp, report=mp, symmetric_pairs=len(sym),
                          three_seed_curves=len(curves)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
