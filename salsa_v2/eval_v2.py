# -*- coding: utf-8 -*-
"""V2 独立复评（仅 dense_fog val 78 帧，严禁 test）。

子命令：
  recheck --seed S   读 seed{S}_v2 下 best_full_v2/best_full_pair_v2 权重，逐帧 CM → val_recheck_s{S}_v2.json
  aggregate          汇总三颗种子 → three_seed_val_v2.json（seed_mean_sd_ddof1 + pooled bootstrap + LOSO）
"""
import os
import sys
import json
import argparse
import hashlib

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
RAW = os.environ.get("STF_RAW_ROOT", os.path.join(ROOT, "01_data", "SemanticSTF"))
V2OUT = os.path.join(OUT, "v2_report")
SEEDS = (42, 123, 2024)
NC = 20
BOOT_SEED = 20261207
N_BOOT = 10000

from models.salsa_full import SalsaNextLite
from data import ShapeRangeViewDataset, collate_shape


def f2_frame(cm):
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    union = cm.sum(-1) + cm.sum(-2) - tp
    hit, denom = tp[..., 1:], union[..., 1:]
    present = denom > 0
    out = np.divide(hit, denom, out=np.zeros_like(hit, dtype=np.float64), where=present)
    per = out.sum(-1) / np.maximum(present.sum(-1), 1)
    return np.where(present.sum(-1) > 0, per, np.nan)


def per_class(cm_sum):
    out = {}
    for c in range(1, NC):
        tp = float(cm_sum[c, c]); pred = float(cm_sum[c, :].sum()); gt = float(cm_sum[:, c].sum())
        out[c] = dict(tp=int(tp), fp=int(pred - tp), fn=int(gt - tp),
                      P=(tp / pred if pred > 0 else None), R=(tp / gt if gt > 0 else None),
                      IoU=(tp / (tp + pred - tp + gt - tp) if (pred + gt - tp) > 0 else None))
    return out


def global_miou(cm):
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm); union = cm.sum(0) + cm.sum(1) - tp
    ok = union > 0; ok[0] = False
    return float(np.mean(tp[ok] / union[ok])) if ok.any() else float("nan")


def boot_ci(delta, groups, n=N_BOOT, seed=BOOT_SEED):
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    sizes = np.bincount(inv); totals = np.bincount(inv, weights=np.asarray(delta, dtype=np.float64))
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(sizes), size=(n, len(sizes)))
    vals = totals[draws].sum(1) / np.maximum(sizes[draws].sum(1), 1)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def load_w(seed, model, dev):
    # model 已经是 full_v2 / full_pair_v2；train.py 保存名为 best_{variant}_s{seed}.pth
    p = os.path.join(OUT, f"seed{seed}_v2", f"best_{model}_s{seed}.pth")
    if not os.path.isfile(p):
        raise FileNotFoundError(p)
    sd = torch.load(p, map_location="cpu", weights_only=True)
    m = SalsaNextLite(); m.load_state_dict(sd, strict=True)
    if any(k.startswith("shape_head") for k in sd) or len(sd) != 140:
        raise ValueError(f"bad weights {p}")
    return m.eval().to(dev), hashlib.sha256(open(p, "rb").read()).hexdigest()


def infer(model, dev):
    ds = ShapeRangeViewDataset(ROOT, "dense_fog", "val", raw_root=RAW, need_xyz=False)
    assert len(ds.ids) == 78
    from torch.utils.data import DataLoader
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_shape)
    torch.backends.cudnn.benchmark = False
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    except Exception:
        pass
    cms, ids = [], []
    with torch.no_grad():
        for x, y, m, _ in dl:
            x, y, m = x.to(dev).float(), y.to(dev), m.to(dev)
            lg, _ = model(x)
            p = lg.argmax(1).cpu().numpy(); yt = y.cpu().numpy(); mk = m.cpu().numpy()
            pv = p.reshape(-1); tv = yt.reshape(-1); mv = mk.reshape(-1) & (tv > 0) & (tv < NC)
            cms.append(np.bincount(pv[mv] * NC + tv[mv], minlength=NC * NC).reshape(NC, NC).astype(np.float64))
            ids.append(ds.ids[len(ids)])
    return cms, ids


def cmd_recheck(a):
    os.makedirs(V2OUT, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seed = a.seed
    res = dict(seed=seed, weather="dense_fog", split="val", n_frames=78, weights={}, models={})
    frame_ids = None
    for name in ("full_v2", "full_pair_v2"):
        m, sha = load_w(seed, name, dev)
        cms, ids = infer(m, dev)
        frame_ids = ids
        np.savez_compressed(os.path.join(OUT, f"val_cm_{name}_s{seed}.npz"),
                            ids=np.array(ids), seq=np.array([i.rsplit("_", 1)[0] for i in ids]),
                            cm=np.stack(cms).astype(np.int64), weight_sha256=np.array(sha))
        res["weights"][name] = dict(sha256=sha, keys=140, shape_head=False)
        f2 = f2_frame(np.stack(cms))
        res["models"][name] = dict(F2=float(np.nanmean(f2)),
                                   global_miou=global_miou(np.stack(cms).sum(0)),
                                   per_class=per_class(np.stack(cms).sum(0)))
    f = res["models"]["full_v2"]; p = res["models"]["full_pair_v2"]
    res["delta_F2"] = p["F2"] - f["F2"]
    res["delta_global"] = p["global_miou"] - f["global_miou"]
    res["test_access"] = "forbidden"
    sp = os.path.join(OUT, f"val_recheck_s{seed}_v2.json")
    with open(sp, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(dict(seed=seed, full=f["global_miou"], full_pair=p["global_miou"],
                          delta_global=res["delta_global"], delta_F2=res["delta_F2"],
                          output=sp), ensure_ascii=False, indent=2))
    return 0


def cmd_aggregate(a):
    rows = []
    for s in SEEDS:
        p = os.path.join(OUT, f"val_recheck_s{s}_v2.json")
        if not os.path.isfile(p):
            raise FileNotFoundError(f"missing {p}; run recheck for all seeds first")
        rows.append(json.load(open(p, encoding="utf-8")))
    fg = [r["models"]["full_v2"]["global_miou"] for r in rows]
    pg = [r["models"]["full_pair_v2"]["global_miou"] for r in rows]
    ff = [r["models"]["full_v2"]["F2"] for r in rows]
    pf = [r["models"]["full_pair_v2"]["F2"] for r in rows]
    dg = [b - a for a, b in zip(fg, pg)]
    df = [b - a for a, b in zip(ff, pf)]
    # 种子级 bootstrap（3 个种子有放回重采样，用于 global/F2 的种子均值差）
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(SEEDS), size=(N_BOOT, len(SEEDS)))
    boot_g = np.asarray(dg)[idx].mean(1); boot_f = np.asarray(df)[idx].mean(1)
    # 逐帧 pooled 统计（读已保存的 val_cm_*.npz 逐帧 CM，不再做模型前向）
    # ---- GPT 指令 2.2.1：六份 NPZ 全对齐校验 ----
    # 读全部六份（full_v2 / full_pair_v2 × 3 种子），按唯一 frame_id 排序后逐项校验：
    # 78 帧 / 21 序列 / 每帧各类 GT 计数 cm.sum(1) 一致 / weight_sha256 与 recheck JSON 一致。
    per_seed_cm = {}
    ref_ids = ref_seq = ref_gt = None
    for s in SEEDS:
        rc = json.load(open(os.path.join(OUT, f"val_recheck_s{s}_v2.json"), encoding="utf-8"))
        rec = {}
        for name, key in (("full_v2", "full"), ("full_pair_v2", "pair")):
            p = os.path.join(OUT, f"val_cm_{name}_s{s}.npz")
            z = np.load(p)
            order = np.argsort(z["ids"])
            ids = np.asarray(z["ids"])[order]
            seq = np.asarray(z["seq"])[order]
            cm = z["cm"].astype(np.float64)[order]
            sha = str(z["weight_sha256"])
            if ids.shape != (78,) or cm.shape != (78, NC, NC):
                raise ValueError(f"seed{s} {name}: bad shape ids={ids.shape} cm={cm.shape}")
            if len(set(ids.tolist())) != 78 or len(set(seq.tolist())) != 21:
                raise ValueError(f"seed{s} {name}: expected 78 unique ids / 21 seq")
            if sha != rc["weights"][name]["sha256"]:
                raise ValueError(f"seed{s} {name}: weight_sha256 mismatch npz={sha} json={rc['weights'][name]['sha256']}")
            gt = cm.sum(1)  # [frame, truth] 每帧各类真值计数
            if ref_ids is None:
                ref_ids, ref_seq, ref_gt = ids, seq, gt
            else:
                if not (np.array_equal(ref_ids, ids) and np.array_equal(ref_seq, seq)):
                    raise ValueError(f"seed{s} {name}: frame ids/seq not aligned to reference")
                if not np.array_equal(ref_gt, gt):
                    raise ValueError(f"seed{s} {name}: per-frame GT counts differ")
            rec[key] = cm
        per_seed_cm[s] = rec
    seq_ids = np.asarray(ref_seq)

    # 三种子逐帧 CM 先按种子平均，再做逐帧 / 逐序列块 bootstrap。
    frame_deltas = np.zeros((78,), dtype=np.float64)
    for s in SEEDS:
        a_cm = per_seed_cm[s]["full"].copy()
        b_cm = per_seed_cm[s]["pair"].copy()
        a_cm[:, :, 0] = 0.0; b_cm[:, :, 0] = 0.0
        frame_deltas += (f2_frame(b_cm) - f2_frame(a_cm)) / len(SEEDS)
    pooled_frame_ci = boot_ci(frame_deltas, np.arange(len(frame_deltas)))
    pooled_seq_ci = boot_ci(frame_deltas, seq_ids)
    # ---- GPT 指令 2.2.2：修正全局 LOSO 顺序 ----
    # global：对每个 sq，先在【每颗种子内部】累加剩余帧 CM 算 global_miou(pair)-global_miou(full)，
    #         再对 3 颗种子的 Δglobal 求平均；不再把 3 种子 CM 先混在一起算一次 IoU。
    # F2：继续保持先按同物理帧平均种子差，再共享抽样索引做帧/序列 bootstrap（frame_deltas 已是种子平均）。
    loo_global, loo_f2 = [], []
    for sq in sorted(set(seq_ids.tolist())):
        keep = seq_ids != sq
        per_seed_dg = []
        for s in SEEDS:
            a_cm = per_seed_cm[s]["full"].copy(); b_cm = per_seed_cm[s]["pair"].copy()
            a_cm[:, :, 0] = 0.0; b_cm[:, :, 0] = 0.0
            ga = global_miou(a_cm[keep].sum(0))
            gb = global_miou(b_cm[keep].sum(0))
            per_seed_dg.append(gb - ga)
        loo_global.append(dict(seq=sq, delta_global=float(np.mean(per_seed_dg)),
                               per_seed_delta_global=[float(x) for x in per_seed_dg]))
        loo_f2.append(dict(seq=sq, delta_F2=float(np.mean(frame_deltas[keep]))))
    loo_min_global = min(r["delta_global"] for r in loo_global)
    loo_min_f2 = min(r["delta_F2"] for r in loo_f2)
    # clean vs overlap（与 train 序列前缀重叠）
    tr_seq = set(x.rsplit("_", 1)[0] for x in json.load(
        open(os.path.join(ROOT, "02_processed", "splits", "dense_fog_split.json"), encoding="utf-8"))["train"])
    is_clean = np.asarray([x not in tr_seq for x in seq_ids])
    clean_delta = float(np.mean(frame_deltas[is_clean]))
    overlap_delta = float(np.mean(frame_deltas[~is_clean]))
    out = dict(
        part="three_seed_val_v2", n_seeds=3, split="dense_fog val 78 frames",
        full_global_mean=float(np.mean(fg)), full_global_seed_mean_sd_ddof1=float(np.std(fg, ddof=1)),
        pair_global_mean=float(np.mean(pg)), pair_global_seed_mean_sd_ddof1=float(np.std(pg, ddof=1)),
        global_mean=float(np.mean(dg)), global_seed_mean_sd_ddof1=float(np.std(dg, ddof=1)),
        full_F2_mean=float(np.mean(ff)), full_F2_seed_mean_sd_ddof1=float(np.std(ff, ddof=1)),
        pair_F2_mean=float(np.mean(pf)), pair_F2_seed_mean_sd_ddof1=float(np.std(pf, ddof=1)),
        F2_mean=float(np.mean(df)), F2_seed_mean_sd_ddof1=float(np.std(df, ddof=1)),
        global_bootstrap_ci95=[float(np.percentile(boot_g, 2.5)), float(np.percentile(boot_g, 97.5))],
        F2_bootstrap_ci95=[float(np.percentile(boot_f, 2.5)), float(np.percentile(boot_f, 97.5))],
        pooled_frame_bootstrap_ci95=pooled_frame_ci,
        pooled_sequence_bootstrap_ci95=pooled_seq_ci,
        n_frames=len(frame_deltas), n_sequences=len(set(seq_ids)),
        loso_min_delta_global=loo_min_global, loso_all_positive_global=bool(loo_min_global > 0),
        loso_table_global=loo_global,
        loso_min_delta_F2=loo_min_f2, loso_all_positive_F2=bool(loo_min_f2 > 0),
        loso_table_F2=loo_f2,
        clean_sequences=dict(n_sequences=int(len(set(np.asarray(seq_ids)[is_clean]))),
                             n_frames=int(is_clean.sum()), delta_F2=clean_delta),
        overlap_sequences=dict(n_sequences=int(len(set(np.asarray(seq_ids)[~is_clean]))),
                               n_frames=int((~is_clean).sum()), delta_F2=overlap_delta),
        per_seed=[dict(seed=s, full_global=fg[i], pair_global=pg[i], delta_global=dg[i],
                       full_F2=ff[i], pair_F2=pf[i], delta_F2=df[i]) for i, s in enumerate(SEEDS)],
        note="seed_mean_sd_ddof1 = np.std(per_seed_means, ddof=1)，对齐历史 final_results.csv 的 ±SD 口径；"
             "global/F2 bootstrap 为 3 种子级重采样；pooled_frame/sequence bootstrap 为三种子逐帧均值差"
             "按帧/序列块重采样；loso_global 为每颗种子内部剔除序列后重算 CM 的 global Δ 再对 3 种子平均"
             "（GPT 2.2.2：先种子内算差再平均，非先混 CM）；loso_F2 为剔除序列后剩余帧的逐帧 F2 均值差；"
             "六份 NPZ 已按 frame_id 排序全对齐校验（78帧/21序列/GT逐帧一致/weight_sha256 与 recheck JSON 一致）。",
        test_access="forbidden")
    sp = os.path.join(OUT, "three_seed_val_v2.json")
    with open(sp, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(dict(F2_mean=out["F2_mean"], F2_sd=out["F2_seed_mean_sd_ddof1"],
                          global_mean=out["global_mean"], global_sd=out["global_seed_mean_sd_ddof1"],
                          output=sp), ensure_ascii=False, indent=2))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("recheck"); pr.add_argument("--seed", type=int, required=True); pr.set_defaults(fn=cmd_recheck)
    sub.add_parser("aggregate").set_defaults(fn=cmd_aggregate)
    a = ap.parse_args()
    return int(a.fn(a))


if __name__ == "__main__":
    raise SystemExit(main())
