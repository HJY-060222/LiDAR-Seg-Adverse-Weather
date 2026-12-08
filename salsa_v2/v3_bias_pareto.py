# -*- coding: utf-8 -*-
"""V3 任务2：训练序列折外 logit 偏置拟合 + 等路牌召回 Pareto 曲线。

红线：严禁用 val 直接调偏置。必须在 dense_fog train(403) 内部按序列前缀
GroupKFold 5 折拟合后，再把冻结的偏置迁移到 val(78) 评估。只读冻结权重，
不改权重、不重训、不碰 test。

内存策略：逐折前向该折 OOF 帧（~80帧），保留完整 float32 logits（<1GB），
对 b 网格重算 argmax 与指标；5 折 OOF 帧互不重叠，总前向=403 帧/模型。
另外单独前向 val(78) 一次，用于冻结 b* 后的迁移评估。

输出 outputs/v3_pilot_s42/equal_recall_pareto_val.json + pareto_report.md。
"""
import os
import json
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
if HERE not in sys.path:
    sys.path.insert(0, HERE)
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
V3 = os.path.join(OUT, "v3_pilot_s42")
RAW = os.environ.get("STF_RAW_ROOT", os.path.join(ROOT, "01_data", "SemanticSTF"))
NC = 20

from models.salsa_full import SalsaNextLite
from data import ShapeRangeViewDataset, collate_shape
from final_test_v2b import WEIGHTS, sha256, rig_precision  # 复用冻结权重表与 SHA 工具

SEEDS = (42, 123, 2024)
ARMS = ("full_v2", "full_lovasz_v2b")
B19_GRID = np.round(np.arange(-4.0, 2.0 + 1e-9, 0.1), 2)


def load_frozen(arm, seed, dev):
    rel, expect = WEIGHTS[(arm, seed)]
    p = os.path.join(ROOT, "03_code（2）", "salsa_v2", rel)
    if sha256(p) != expect:
        raise RuntimeError(f"weight sha mismatch {p}")
    sd = torch.load(p, map_location="cpu", weights_only=True)
    if isinstance(sd, dict):
        for k in ("model", "state_dict", "model_state_dict"):
            if k in sd and isinstance(sd[k], dict):
                sd = sd[k]; break
    m = SalsaNextLite(); m.load_state_dict(sd, strict=True)
    return m.eval().to(dev)


def forward_frames(model, ids, dev, weather="dense_fog"):
    """对给定 frame ids 逐帧前向，返回 logits(帧,20,H,W), y, mask。FP32/TF32off/eval/no_grad。"""
    all_logits, all_y, all_m, out_ids = [], [], [], []
    with torch.no_grad():
        for fid in ids:
            p = os.path.join(ROOT, "02_processed", "rangeview", weather, fid + ".npz")
            with np.load(p) as z:
                r = np.asarray(z["range"], dtype=np.float32)
                it = np.asarray(z["intensity"], dtype=np.float32)
                y = np.asarray(z["label"], dtype=np.int64).copy()
                m = np.asarray(z["mask"], dtype=bool)
            y[y == 20] = 0; y = np.clip(y, 0, NC - 1)
            x = np.stack([r, it]).astype(np.float32)[None, ...]
            lg, _ = model(torch.from_numpy(x).to(dev))
            all_logits.append(lg.cpu().numpy()[0].astype(np.float32))
            all_y.append(y); all_m.append(m); out_ids.append(fid)
    return np.stack(all_logits), np.stack(all_y), np.stack(all_m), out_ids


def cm_metrics(logits, y, mask, b_vec=None):
    """对 logits 施加类偏置 b_vec 后算逐帧/全局指标。b_vec: dict{class:b}。"""
    lg = logits.copy()
    if b_vec:
        for c, b in b_vec.items():
            lg[:, c, :, :] += b
    pred = lg.argmax(1)
    cms = []
    for i in range(len(pred)):
        pv = pred[i].reshape(-1); tv = y[i].reshape(-1); mv = mask[i].reshape(-1) & (tv > 0) & (tv < NC)
        cms.append(np.bincount(pv[mv] * NC + tv[mv], minlength=NC * NC).reshape(NC, NC).astype(np.float64))
    cms = np.stack(cms)
    # 逐帧 F（union>0 mIoU）
    tp = np.diagonal(cms, axis1=-2, axis2=-1)
    un = cms.sum(-1) + cms.sum(-2) - tp
    h, d = tp[..., 1:], un[..., 1:]
    pr = d > 0
    o = np.divide(h, d, out=np.zeros_like(h), where=pr)
    F = np.where(pr.sum(-1) > 0, o.sum(-1) / np.maximum(pr.sum(-1), 1), np.nan)
    # global
    csum = cms.sum(0); gtp = np.diag(csum); gun = csum.sum(0) + csum.sum(1) - gtp
    ok = gun > 0; ok[0] = False
    gm = float(np.mean(gtp[ok] / gun[ok])) if ok.any() else 0.0
    # sign 正帧召回/FP：无正帧时记 0.0（保证 allow_nan=False 的 OOF JSON 可写）；
    # 本次 dense_fog train/val 每折均含 sign 正帧，不触发该兜底。
    gt19 = cms.sum(1)[:, 19]   # (N,) 每帧 GT19 support
    pos = gt19 > 0
    rec19 = float(cms[pos, 19, 19].sum() / gt19[pos].sum()) if pos.any() and gt19[pos].sum() > 0 else 0.0
    absent = ~pos
    fp19 = float((cms[absent, 19].sum(1) - cms[absent, 19, 19]).sum())
    fp19_frames = int(((cms[absent, 19].sum(1) - cms[absent, 19, 19]) > 0).sum())
    # excl_sign（排除19的 IoU 均值）
    ex = [c for c in range(1, NC) if c != 19 and gun[c] > 0]
    excl = float(np.mean([gtp[c] / gun[c] for c in ex])) if ex else 0.0
    # pred==0 漏检（有效点）
    p0 = int((pred == 0).sum())
    F_mean = float(np.nanmean(F)) if np.isfinite(F).any() else 0.0
    return dict(F_frame=F_mean, global_miou=gm, excl_sign=excl,
                sign_recall_pos=rec19, sign_fp_px=fp19, sign_fp_frames=fp19_frames,
                pred0=p0, cms=cms, F_arr=F)


def group_kfold(ids, n_splits=5):
    """按序列前缀分组的 5 折，返回 [(train_idx, oof_idx)]。不依赖 sklearn。"""
    seq = np.array([x.rsplit("_", 1)[0] for x in ids])
    uniq = np.unique(seq)
    # 按序列帧数排序后轮转分配，尽量均衡
    rng = np.random.default_rng(20261208)
    order = rng.permutation(len(uniq))
    groups = [[] for _ in range(n_splits)]
    for j, k in enumerate(order):
        groups[j % n_splits].append(uniq[k])
    idx_all = np.arange(len(ids))
    folds = []
    for k in range(n_splits):
        te_mask = np.isin(seq, groups[k])
        folds.append((idx_all[~te_mask], idx_all[te_mask]))
    return folds


B16_GRID = (-2.0, -1.0, 0.0)
B19_MULTI = (-3.0, -2.0, -1.0, 0.0)


def _avg_oof(rows):
    """帧数加权平均多个折的指标字典。"""
    w = np.array([len(r["F_arr"]) for r in rows], dtype=float); w /= w.sum()
    keys = ("F_frame", "global_miou", "excl_sign", "sign_recall_pos", "sign_fp_px", "sign_fp_frames")
    return {k: float(np.average([r[k] for r in rows], weights=w)) for k in keys}


def scan_b19_oof(ids, model, dev):
    """逐折前向 OOF 帧（每帧仅前向一次），扫描：
    1) 单类 b19 曲线；2) 多类联合 (b16,b19) 网格（GPT 任务2.2 强简单基线）。
    返回 (oof_single, oof_multi)。
    """
    folds = group_kfold(ids, 5)
    acc = {b: [] for b in B19_GRID}
    acc_multi = {(b16, b19): [] for b16 in B16_GRID for b19 in B19_MULTI}
    for fi, (tr_idx, oof_idx) in enumerate(folds):
        oof_ids = [ids[i] for i in oof_idx]
        lg, y, m, _ = forward_frames(model, oof_ids, dev)
        for b in B19_GRID:
            acc[b].append(cm_metrics(lg, y, m, {19: float(b)}))
        for b16 in B16_GRID:
            for b19 in B19_MULTI:
                r = cm_metrics(lg, y, m, {16: float(b16), 19: float(b19)})
                # 补 trunk 召回：从 cms 直接算（cm_metrics 未含）
                cms = r["cms"].sum(0)
                gt16 = r["cms"].sum(1)[:, 16]
                pos16 = gt16 > 0
                r["trunk_recall_pos"] = float(r["cms"][pos16, 16, 16].sum() / gt16[pos16].sum()) if pos16.any() and gt16[pos16].sum() > 0 else 0.0
                acc_multi[(b16, b19)].append(r)
    out = {float(b): _avg_oof(acc[b]) for b in B19_GRID}
    # 多类：OOF mIoU 最大，且 sign/trunk 正帧召回相对 b=0 不降超过 0.02
    base = out[0.0]
    base_trunk = float(np.average([r["trunk_recall_pos"] for r in acc_multi[(0.0, 0.0)]],
                                  weights=np.array([len(r["F_arr"]) for r in acc_multi[(0.0, 0.0)]], float) /
                                         sum(len(r["F_arr"]) for r in acc_multi[(0.0, 0.0)])))
    multi = {}
    for key, rows in acc_multi.items():
        m = _avg_oof(rows)
        m["trunk_recall_pos"] = float(np.average([r["trunk_recall_pos"] for r in rows],
                                                 weights=np.array([len(r["F_arr"]) for r in rows], float) /
                                                        sum(len(r["F_arr"]) for r in rows)))
        multi[f"b16_{key[0]:+.1f}_b19_{key[1]:+.1f}"] = m
    feasible = [(k, v) for k, v in multi.items()
                if v["sign_recall_pos"] >= base["sign_recall_pos"] - 0.02
                and v["trunk_recall_pos"] >= base_trunk - 0.02]
    best = max(feasible, key=lambda kv: kv[1]["F_frame"]) if feasible else None
    return out, dict(grid=multi, base_sign_recall=base["sign_recall_pos"],
                     base_trunk_recall=base_trunk, best=best)


def match_b_star(oof, target_recall=None, fp_cap=None, mode="max_miou"):
    """从 OOF 曲线选冻结 b*：按目标召回匹配 / FP 上限约束 / 最大化 mIoU。"""
    grid = sorted(oof.keys())
    if fp_cap is not None:
        cand = [b for b in grid if oof[b]["sign_fp_px"] <= fp_cap]
        if not cand:
            return None
        return float(max(cand, key=lambda b: oof[b]["F_frame"]))
    if target_recall is not None:
        cand = [b for b in grid if not np.isnan(oof[b]["sign_recall_pos"])]
        if not cand:
            return None
        return float(min(cand, key=lambda b: abs(oof[b]["sign_recall_pos"] - target_recall)))
    return float(max(grid, key=lambda b: oof[b]["F_frame"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(V3, exist_ok=True)
    rig_precision()
    dev = a.device if torch.cuda.is_available() else "cpu"

    import json as _j
    with open(os.path.join(ROOT, "02_processed", "splits", "dense_fog_split.json"), encoding="utf-8") as f:
        split = _j.load(f)
    train_ids = sorted(set(split["train"])); val_ids = sorted(set(split["val"]))
    assert len(train_ids) == 403 and len(val_ids) == 78

    pareto = {}
    for arm in ARMS:
        for seed in SEEDS:
            model = load_frozen(arm, seed, dev)
            oof, oof_multi = scan_b19_oof(train_ids, model, dev)
            # val 前向一次
            lg_v, y_v, m_v, _ = forward_frames(model, val_ids, dev)
            base_v = cm_metrics(lg_v, y_v, m_v)
            # 多类联合：冻结 OOF 选出的 b* 迁移 val
            multi_val = None
            if oof_multi["best"] is not None:
                best_key, best_metrics = oof_multi["best"]
                bs = best_key.replace("b16_", "").split("_b19_")
                b16, b19 = float(bs[0]), float(bs[1])
                mv = cm_metrics(lg_v, y_v, m_v, {16: b16, 19: b19})
                multi_val = dict(best_key=best_key, b16=b16, b19=b19,
                                 oof_F=best_metrics["F_frame"],
                                 val=dict(F_frame=mv["F_frame"], global_miou=mv["global_miou"],
                                          excl_sign=mv["excl_sign"], sign_recall_pos=mv["sign_recall_pos"],
                                          sign_fp_px=mv["sign_fp_px"], sign_fp_frames=mv["sign_fp_frames"]))
            # 冻结 b* 工作点：目标召回全部来自 train OOF 本身（b=0 原始召回），
            # 绝不使用 val 的任何统计量来选目标，严格遵守"严禁用 val 调偏置"。
            oof_base_recall = oof[0.0]["sign_recall_pos"]
            work = {}
            for name, bstar in [
                ("max_oof_miou", match_b_star(oof, mode="max_miou")),
                ("recall_90pct_oof", match_b_star(oof, target_recall=0.9 * oof_base_recall)),
                ("recall_80pct_oof", match_b_star(oof, target_recall=0.8 * oof_base_recall)),
                ("recall_70pct_oof", match_b_star(oof, target_recall=0.7 * oof_base_recall)),
                ("fp_le_150px", match_b_star(oof, fp_cap=150.0)),
            ]:
                if bstar is None:
                    work[name] = dict(b_star=None, status="no_feasible_point")
                    continue
                mv = cm_metrics(lg_v, y_v, m_v, {19: float(bstar)})
                work[name] = dict(b_star=float(bstar),
                                  val=dict(F_frame=mv["F_frame"], global_miou=mv["global_miou"],
                                           excl_sign=mv["excl_sign"], sign_recall_pos=mv["sign_recall_pos"],
                                           sign_fp_px=mv["sign_fp_px"], sign_fp_frames=mv["sign_fp_frames"]))
            work["no_bias_baseline"] = dict(b_star=0.0, val={k: base_v[k] for k in
                ("F_frame", "global_miou", "excl_sign", "sign_recall_pos", "sign_fp_px", "sign_fp_frames")})
            pareto[f"{arm}_s{seed}"] = dict(oof_curve=oof, oof_multi=oof_multi,
                                            multi_class_val=multi_val, val_workpoints=work)
            del model
            if dev == "cuda":
                torch.cuda.empty_cache()
            print(f"[{arm}_s{seed}] pareto done", flush=True)

    res = dict(part="V3 任务2：折外 logit 偏置 + 等路牌召回 Pareto（dense_fog）",
               note="偏置 b* 全部由 train OOF(403,GroupKFold5) 拟合后冻结迁移 val(78)；val 不参与调参；未碰 test",
               b19_grid=[float(b) for b in B19_GRID], models=pareto)
    jp = os.path.join(V3, "equal_recall_pareto_val.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, allow_nan=False)

    L = []; A = L.append
    A("# V3 任务2：等路牌召回 Pareto 报告（dense_fog val）\n")
    A("> 偏置 b* 仅由 train OOF（403 帧，按序列 GroupKFold 5 折）拟合，冻结后迁移 val（78 帧）；val 不参与调参；未碰 test。\n")
    for key, r in pareto.items():
        A(f"## {key}\n")
        A("| 工作点 | b* | val F_frame | val 路牌召回 | val sign FP px | val 触发帧 | val global |")
        A("|---|---:|---:|---:|---:|---:|---:|")
        for name, w in r["val_workpoints"].items():
            if w.get("b_star") is None:
                A(f"| {name} | — | — | — | — | — | — |"); continue
            v = w["val"]
            A(f"| {name} | {w['b_star']:+.2f} | {v['F_frame']:.5f} | {v['sign_recall_pos']:.4f} | "
              f"{v['sign_fp_px']:.0f} | {v['sign_fp_frames']} | {v['global_miou']:.5f} |")
        mv = r.get("multi_class_val")
        if mv is not None:
            A(f"- 多类联合 (trunk+sign) 冻结 b*: b16={mv['b16']:+.1f}, b19={mv['b19']:+.1f} → "
              f"val F={mv['val']['F_frame']:.5f}, sign FP={mv['val']['sign_fp_px']:.0f}px")
        else:
            A("- 多类联合: OOF 无可行点（召回约束下）")
        A("")
    mp = os.path.join(V3, "pareto_report.md")
    with open(mp, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(json.dumps(dict(json=jp, report=mp, models=len(pareto)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
