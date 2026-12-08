# -*- coding: utf-8 -*-
"""V3-B1 等召回简单对照：train OOF 拟合偏置/门控/min_pix，val 画描述性前沿。

严格区分：
- 选模型/选部署工作点只用 train OOF（403 帧，按序列 GroupKFold5），不用 val 调参；
- val 上画所有候选参数的 (recall, FP, F) 只是事后描述性前沿，不用于选模型；
- 报告 95%/100% V2b 原召回两个预定带的 OOF 冻结工作点；
- 主候选原始点必须比偏置与 undiluted_maxp 的可达前沿 FP 都低，否则不作原创晋级。

所有过程仅 dense_fog train/val，绝不访问 test。
"""
import os
import sys
import json
import argparse

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ifHERE = HERE not in sys.path
if ifHERE:
    sys.path.insert(0, HERE)
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
B1ROOT = os.path.join(OUT, "v3_b1_s42")
V3 = os.path.join(OUT, "v3_pilot_s42")
NC = 20

from models.salsa_full import SalsaNextLite
from final_test_v2b import rig_precision, sha256, load_model, WEIGHTS
from v3_bias_pareto import group_kfold
from v3_b1_loss import jdump
from v3_b1_eval import arm_paths, load_state_npz

BIAS_GRID = [float(x) for x in np.round(np.arange(-4.0, 2.0 + 1e-9, 0.1), 2)]
GATE_GRID = [float(x) for x in np.round(np.arange(0.0, 0.95 + 1e-9, 0.05), 2)]
MINPIX_GRID = [0, 1, 2, 3, 5, 10, 20, 50]
MODES = ("bias", "gate", "minpix")
TRACK = ("F_frame", "global_miou", "excl_sign", "sign_recall_pos", "sign_fp_px",
         "sign_fp_frames", "trunk_fp_px", "trunk_fp_frames", "pred0_valid", "n_valid",
         "sign_tp_pos", "sign_gt_pos")


def split_path(weather="dense_fog"):
    return os.path.join(ROOT, "02_processed", "splits", f"{weather}_split.json")


def load_new_model(arm, seed, dev):
    d, w, f, _ = arm_paths(arm, seed)
    if not os.path.isfile(w) or not os.path.isfile(f):
        raise FileNotFoundError(f"missing training outputs for {arm}: {w} / {f}")
    with open(f, encoding="utf-8") as fh:
        meta = json.load(fh)
    got = sha256(w)
    if got != meta["weight_sha256"]:
        raise RuntimeError(f"[ABORT] weight sha mismatch {arm}: {got} != {meta['weight_sha256']}")
    sd = load_state_npz(w)
    if any(k.startswith("shape_head") for k in sd) or len(sd) != 140:
        raise RuntimeError(f"[ABORT] bad state_dict for {arm}")
    m = SalsaNextLite(); m.load_state_dict(sd, strict=True)
    return m.eval().to(dev), got


def load_model_for(arm, seed, dev):
    if (arm, seed) in WEIGHTS:
        m, got = load_model(arm, seed, dev)
        return m, got
    if arm == "full_lovasz_all_s42":
        p = os.path.join(V3, "lovasz_all", "best_full_lovasz_all_s42.pth")
        got = sha256(p)
        sd = torch.load(p, map_location="cpu", weights_only=True)
        m = SalsaNextLite(); m.load_state_dict(sd, strict=True)
        return m.eval().to(dev), got
    return load_new_model(arm, seed, dev)


def forward_frames(model, ids, dev, weather="dense_fog"):
    rig_precision()
    all_lg, all_y, all_m, out_ids = [], [], [], []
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
            all_lg.append(lg.cpu().numpy()[0].astype(np.float32))
            all_y.append(y); all_m.append(m); out_ids.append(fid)
    return np.stack(all_lg), np.stack(all_y), np.stack(all_m), out_ids


def precompute_frame(lg, y, m):
    """为三种静态控制的全部参数预先算好竞争量，避免每次重算 top-2。"""
    valid = m & (y > 0) & (y < NC)
    tmp = lg.copy()
    tmp[19] = -1e9
    alt = tmp.argmax(axis=0).astype(np.int16)          # 排除19的argmax
    gap = (lg[19] - tmp.max(axis=0)).astype(np.float32)  # b19 使 gap+b>=0 则报19
    mx = lg.max(axis=0)
    ex = np.exp(lg - mx)
    p19 = (ex[19] / ex.sum(axis=0)).astype(np.float32)
    base = np.where(gap >= 0, 19, alt).astype(np.int16)
    comp = None
    sizes = None
    try:
        from scipy import ndimage
        labels, _ = ndimage.label(base == 19, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
        sz = np.bincount(labels.ravel())
        comp = labels.astype(np.int32); sizes = sz.astype(np.int64)
    except Exception:
        comp = None; sizes = None
    return dict(valid=valid, y=y, alt=alt, gap=gap, p19=p19, base=base,
                comp=comp, sizes=sizes, sum19=int((base == 19).sum()))


def pred_for(pre, mode, param):
    if mode == "bias":
        p19mask = (pre["gap"] + float(param)) >= 0
        pred = np.where(p19mask, 19, pre["alt"])
    elif mode == "gate":
        p19mask = (pre["base"] == 19) & (pre["p19"] >= float(param))
        pred = np.where(p19mask, 19, pre["alt"])
    elif mode == "minpix":
        pred = pre["base"].copy()
        if float(param) > 0:
            if pre["comp"] is None:
                keep = pre["sum19"] >= float(param)
            else:
                keep = pre["sizes"][pre["comp"]] >= float(param)
            pred[(pre["base"] == 19) & ~keep] = pre["alt"][(pre["base"] == 19) & ~keep]
    else:
        raise ValueError(f"unknown mode {mode}")
    return pred.astype(np.int16)


def metrics_from_pred(pred, pre):
    """单帧静态控制指标；FP 按"该帧无真值类"统计（与 val 32/26 帧口径一致）。"""
    valid = pre["valid"]
    tv = pre["y"][valid]; pv = pred[valid]
    cm = np.bincount(pv.astype(np.int64) * NC + tv.astype(np.int64),
                     minlength=NC * NC).reshape(NC, NC).astype(np.float64)
    tp = np.diag(cm); un = cm.sum(0) + cm.sum(1) - tp
    h, d = tp[1:], un[1:]
    pr = d > 0
    o = np.divide(h, d, out=np.zeros_like(h), where=pr)
    F = float(o.sum() / max(int(pr.sum()), 1)) if pr.any() else 0.0
    gt_sum = cm.sum(0)           # 列和=每类 GT support
    pred_sum = cm.sum(1)         # 行和=每类预测数
    gun = gt_sum + pred_sum - tp
    ok = gun > 0; ok[0] = False
    gm = float(np.mean(tp[ok] / gun[ok])) if ok.any() else 0.0
    ex = [c for c in range(1, NC) if c != 19 and gun[c] > 0]
    excl = float(np.mean([tp[c] / gun[c] for c in ex])) if ex else 0.0
    # 单帧口径：有 GT19 的帧算正帧召回；无 GT19 的帧只记 FP（与 val 32 帧口径一致）
    gt19 = int(((pre["y"] == 19) & valid).sum())
    pred19 = int(((pred == 19) & valid).sum())
    tp19 = int(((pred == 19) & (pre["y"] == 19) & valid).sum())
    rec19 = float(tp19 / gt19) if gt19 > 0 else 0.0
    fp19 = float(max(pred19 - tp19, 0)) if gt19 == 0 else 0.0
    gt16 = int(((pre["y"] == 16) & valid).sum())
    pred16 = int(((pred == 16) & valid).sum())
    fp16 = float(pred16) if gt16 == 0 else 0.0
    return dict(F_frame=F, global_miou=gm, excl_sign=excl,
                sign_recall_pos=rec19, sign_tp_pos=float(tp19), sign_gt_pos=float(gt19),
                sign_fp_px=fp19, sign_fp_frames=float(fp19 > 0),
                trunk_fp_px=fp16, trunk_fp_frames=float(fp16 > 0),
                pred0_valid=float((pv == 0).sum()), n_valid=float(len(pv)))


def aggregate_rows(rows):
    """逐帧指标聚合；召回按 GT support 加权，与 CM 口径一致。"""
    agg = {k: float(np.mean([float(r[k]) for r in rows])) for k in TRACK}
    gt = float(sum(float(r["sign_gt_pos"]) for r in rows))
    tp = float(sum(float(r["sign_tp_pos"]) for r in rows))
    agg["sign_recall_pos"] = (tp / gt) if gt > 0 else 0.0
    return agg


def scan_arm(arm, seed, train_ids, val_ids, dev):
    model, wsha = load_model_for(arm, seed, dev)
    split_sha = sha256(split_path())
    folds = group_kfold(train_ids, 5)
    pre_of_fold = []
    prov = []
    for fi, (tr_idx, oof_idx) in enumerate(folds):
        oof_ids = [train_ids[i] for i in oof_idx]
        if not oof_ids:
            continue
        lg, y, m, ids = forward_frames(model, oof_ids, dev)
        pre = [precompute_frame(lg[i], y[i], m[i]) for i in range(len(oof_ids))]
        pre_of_fold.append(pre)
        seq_eval = sorted(set(x.rsplit("_", 1)[0] for x in oof_ids))
        seq_train = sorted(set(x.rsplit("_", 1)[0] for x in train_ids) - set(seq_eval))
        if (arm, seed) in WEIGHTS:
            ckpt = os.path.join(ROOT, "03_code（2）", "salsa_v2", WEIGHTS[(arm, seed)][0])
        elif arm == "full_lovasz_all_s42":
            ckpt = os.path.join(V3, "lovasz_all", f"best_full_lovasz_all_s{seed}.pth")
        else:
            ckpt = arm_paths(arm, seed)[1]
        prov.append(dict(fold=fi, backbone="SalsaNextLite", checkpoint=os.path.relpath(ckpt, HERE),
                         model_sha256=wsha, split_sha256=split_sha,
                         train_sequences=seq_train, eval_sequences=seq_eval,
                         n_eval_frames=len(oof_ids)))
        del lg, y, m
    val_lg, val_y, val_m, val_ids_out = forward_frames(model, val_ids, dev)
    val_pre = [precompute_frame(val_lg[i], val_y[i], val_m[i]) for i in range(len(val_ids_out))]

    def curve_from(frames, grid):
        """frames: 单帧 precompute 字典列表；一帧只遍历一次。"""
        out = {}
        for mode in MODES:
            out[mode] = {}
            for param in grid[mode]:
                rows = [metrics_from_pred(pred_for(fr, mode, param), fr) for fr in frames]
                if not rows:
                    continue
                out[mode][str(param)] = aggregate_rows(rows)
        return out

    oof_curve = {}
    for mode in MODES:
        per_param_rows = {}
        for param in (BIAS_GRID if mode == "bias" else GATE_GRID if mode == "gate" else MINPIX_GRID):
            rows = []
            for pres in pre_of_fold:
                for fr in pres:
                    rows.append(metrics_from_pred(pred_for(fr, mode, param), fr))
            oof_curve.setdefault(mode, {})[str(param)] = aggregate_rows(rows)

    val_curve = curve_from(val_pre, dict(bias=BIAS_GRID, gate=GATE_GRID, minpix=MINPIX_GRID))
    return dict(arm=arm, seed=seed, model_sha256=wsha, split_sha256=split_sha,
                provenance=prov, oof_curve=oof_curve, val_curve=val_curve,
                n_train=len(train_ids), n_val=len(val_ids), modes=list(MODES))


def select_param(curve, target_recall):
    """返回原始 key 字符串（int/float 网格混用时不能统一转 float）。"""
    cand = []
    for key, m in curve.items():
        if m["sign_recall_pos"] + 1e-12 >= float(target_recall):
            cand.append((key, m))
    if not cand:
        return None
    # 达到目标召回的最低实测 FP；并列取 F 更高
    return min(cand, key=lambda kv: (kv[1]["sign_fp_px"], -kv[1]["F_frame"]))[0]


def frontier_fp(curve, recall_q):
    cand = [m for m in curve.values() if m["sign_recall_pos"] + 1e-12 >= float(recall_q)]
    if not cand:
        return None
    return float(min(m["sign_fp_px"] for m in cand))


def raw_metrics_from_cm(npz_path):
    with np.load(npz_path) as z:
        cms = z["cm"].astype(np.float64)
        pv0 = int(z["pred0_valid"]); vt = int(z["valid_total"])
    if cms.ndim != 3:
        cms = cms[None, ...]
    cm = cms.sum(0)
    tp = np.diag(cm); un = cm.sum(0) + cm.sum(1) - tp
    h, d = tp[1:], un[1:]; pr = d > 0
    F = float((h[pr] / d[pr]).mean()) if pr.any() else 0.0
    gt19 = cm[:, 19].sum(); tp19 = cm[19, 19]
    absent = cms.sum(1)[:, 19] == 0      # 逐帧 GT19 support=0
    fp19 = float((cms[absent, 19].sum(1) - cms[absent, 19, 19]).sum())
    gt16_frame = cms.sum(1)[:, 16]
    absent16 = gt16_frame == 0
    fp16 = float((cms[absent16, 16].sum(1) - cms[absent16, 16, 16]).sum())
    return dict(F_frame=F, sign_recall_pos=float(tp19 / gt19) if gt19 > 0 else 0.0,
                sign_fp_px=fp19, trunk_fp_px=fp16,
                pred0_frac=(pv0 / vt if vt else None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="full_v2,full_lovasz_v2b,full_lovasz_all_s42,undiluted_maxp,B1_full")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    with open(split_path(), encoding="utf-8") as f:
        split = json.load(f)
    train_ids = sorted(set(split["train"])); val_ids = sorted(set(split["val"]))
    if len(train_ids) != 403 or len(val_ids) != 78:
        raise RuntimeError(f"[ABORT] unexpected split sizes {len(train_ids)}/{len(val_ids)}")
    dev = a.device if torch.cuda.is_available() else "cpu"

    scans = {}
    for arm in arms:
        scans[arm] = scan_arm(arm, a.seed, train_ids, val_ids, dev)
        print(f"[equal_recall] {arm} scanned", flush=True)

    base_oof = scans["full_lovasz_v2b"]["oof_curve"]["bias"]["0.0"]["sign_recall_pos"]
    base_val = scans["full_lovasz_v2b"]["val_curve"]["bias"]["0.0"]["sign_recall_pos"]
    workpoints = {}
    for arm, sc in scans.items():
        workpoints[arm] = {}
        for frac in (0.95, 1.0):
            band = {}
            for mode in MODES:
                target_oof = frac * base_oof
                pkey = select_param(sc["oof_curve"][mode], target_oof)
                if pkey is None:
                    band[mode] = dict(status="uncovered", target_oof_recall=target_oof)
                    continue
                m = sc["val_curve"][mode][pkey]
                band[mode] = dict(status="ok", param_key=pkey, param=float(pkey),
                                  target_oof_recall=target_oof,
                                  val=dict(F_frame=m["F_frame"], sign_recall_pos=m["sign_recall_pos"],
                                           sign_fp_px=m["sign_fp_px"], global_miou=m["global_miou"]))
            workpoints[arm][f"{frac:.2f}x_v2b_recall"] = dict(
                target_val_recall=frac * base_val, bands=band)

    comparisons = {}
    cand_path = os.path.join(B1ROOT, "val_cm_B1_full_s42.npz")
    if os.path.isfile(cand_path):
        raw = raw_metrics_from_cm(cand_path)
        controls = {}
        for ctrl in ("full_lovasz_v2b", "undiluted_maxp"):
            if ctrl not in scans:
                continue
            fr = {}
            for mode in MODES:
                fr[mode] = frontier_fp(scans[ctrl]["val_curve"][mode], raw["sign_recall_pos"])
            covered = [v for v in fr.values() if v is not None]
            controls[ctrl] = dict(frontier_fp=fr, n_covered=len(covered),
                                  candidate_fp=raw["sign_fp_px"],
                                  strictly_better=bool(len(covered) == len(MODES) and
                                                       all(raw["sign_fp_px"] < v for v in covered)))
        comparisons["B1_full_raw_vs_simple_frontier"] = dict(
            candidate=raw, controls=controls,
            frontier_resolution=dict(bias_step=0.1, gate_step=0.05, minpix_grid=MINPIX_GRID,
                                     note="稀疏采样点标 uncovered，不外推；val 曲线仅描述，不用于选模型"),
            pass_simple_control=bool(controls and all(v["strictly_better"] for v in controls.values())))

    res = dict(
        part="V3-B1 等召回简单对照（仅 dense_fog train/val；未碰 test）",
        note="OOF 选 b*/gate/min_pix 部署点；val 全参数曲线仅作事后描述性前沿；95%/100% 带由 OOF 目标召回冻结迁移",
        v2b_base=dict(oof_recall=base_oof, val_recall=base_val),
        grids=dict(bias=BIAS_GRID, gate=GATE_GRID, minpix=MINPIX_GRID),
        workpoints=workpoints, comparisons=comparisons, scans=scans)
    jp = os.path.join(B1ROOT, "equal_recall_val.json")
    jdump(jp, res)

    L = []; A = L.append
    A("# V3-B1 等召回简单对照报告（dense_fog val，未碰 test）\n")
    A(f"> V2b 原召回：train OOF={base_oof:.4f}，val={base_val:.4f}。OOF 冻结工作点迁移 val；val 前沿仅描述。\n")
    A("| 臂 | 带宽 | 控制 | param | val 召回 | val FP | val F |")
    A("|---|---|---|---:|---:|---:|---:|")
    for arm, bands in workpoints.items():
        for band_name, bw in bands.items():
            for mode, d in bw["bands"].items():
                if d["status"] != "ok":
                    A(f"| {arm} | {band_name} | {mode} | — | — | — | — |")
                else:
                    v = d["val"]
                    A(f"| {arm} | {band_name} | {mode} | {d['param']:+.2f} | "
                      f"{v['sign_recall_pos']:.4f} | {v['sign_fp_px']:.0f} | {v['F_frame']:.5f} |")
    A("\n## 主候选原始点 vs 简单控制可达前沿\n")
    cmp = comparisons.get("B1_full_raw_vs_simple_frontier")
    if cmp:
        A(f"- B1_full raw: recall={cmp['candidate']['sign_recall_pos']:.4f}, "
          f"FP={cmp['candidate']['sign_fp_px']:.0f}px")
        for k, v in cmp["controls"].items():
            A(f"- {k}: {json.dumps(v['frontier_fp'], ensure_ascii=False)} "
              f"严格更低={v['strictly_better']}")
        A(f"- 判定: {'PASS' if cmp['pass_simple_control'] else 'FAIL'}")
    A("")
    mp = os.path.join(B1ROOT, "equal_recall_report.md")
    with open(mp, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(json.dumps(dict(json=jp, report=mp, arms=len(arms)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
