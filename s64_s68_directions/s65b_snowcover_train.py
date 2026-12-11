# -*- coding: utf-8 -*-
"""方向二十八 阶段2（训练与启发式基线）：s65b_snowcover_train.py

留一序列（LOSO）：留出序列的 train+val 帧只做评估；其余序列的 train 帧做训练、
val 帧做早停。落雪(110) 与未标注(0) 既不进正样本也不进负样本。

两条启发式基线（阈值一律在训练折上网格拟合，再原样用到留出序列）：
  h_intensity : (intensity <= tau_i) & (range <= tau_r)
  h_ground    : (row >= r0) & (range <= tau_r)

输出：outputs/d28/fold_metrics.npz（逐帧 tp/fp/fn/tn，按 fold x arm x seed）与 summary.json。
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C           # noqa: E402

D28 = C.CFG["d28"]
ACC = int(D28["label_ids"]["accumulated_snow"])
FALL = int(D28["label_ids"]["falling_snow"])
RANGE_SCALE = 200.0
I_BINS = int(D28["baseline"]["intensity_bins"])
R_BINS = int(D28["baseline"]["range_bins"])
SCORE_BINS = 1000
SCORE_EDGES = np.linspace(0.0, 1.0, SCORE_BINS + 1)


# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #
def load_frame(weather, fid):
    """返回 (x float16[3,H,W], y int8[H,W], mask, range) ；y=-1 表示不进损失。"""
    rv = C.read_rv(weather, fid)
    lab = rv["label"]
    m = rv["mask"]
    sup = m & (lab > 0) & (lab != FALL)
    y = np.full(lab.shape, -1, dtype=np.int8)
    y[sup] = (lab[sup] == ACC).astype(np.int8)
    x = np.stack([np.clip(rv["range"] / RANGE_SCALE, 0, 1), rv["intensity"], m.astype(np.float32)])
    return x.astype(np.float16), y, m, rv["range"].astype(np.float32)


def pick_frames(frames, n):
    """等间隔抽样（不按难度挑）。"""
    if n is None or len(frames) <= int(n):
        return list(frames)
    idx = np.linspace(0, len(frames) - 1, int(n)).round().astype(int)
    return [frames[int(i)] for i in sorted(set(idx.tolist()))]


def stack_frames(weather, frames):
    xs, ys = [], []
    for fid in frames:
        x, y, m, r = load_frame(weather, fid)
        xs.append(x)
        ys.append(y.astype(np.int16))
        yield fid, x, y, r


# --------------------------------------------------------------------------- #
# 启发式基线（训练折拟合）
# --------------------------------------------------------------------------- #
def fit_heuristics(weather, frames):
    it_vals, r_vals, y_vals, row_vals = [], [], [], []
    for fid, x, y, r in stack_frames(weather, frames):
        sup = y >= 0
        if not sup.any():
            continue
        it_vals.append(x[1][sup].astype(np.float32))
        r_vals.append(r[sup])
        y_vals.append(y[sup].astype(np.int64))
        rows = np.broadcast_to(np.arange(y.shape[0])[:, None], y.shape)[sup]
        row_vals.append(rows)
    if not y_vals:
        return None
    it = np.concatenate(it_vals)
    r = np.concatenate(r_vals)
    yy = np.concatenate(y_vals)
    rw = np.concatenate(row_vals)
    n_pos = float((yy == 1).sum())
    if n_pos == 0:
        return None
    pos_rate = n_pos / len(yy)

    i_edges = np.unique(np.quantile(it, np.linspace(0, 1, I_BINS + 1)))
    r_edges = np.unique(np.quantile(r, np.linspace(0, 1, R_BINS + 1)))
    if len(i_edges) < 2 or len(r_edges) < 2:
        return None
    i_idx = np.clip(np.digitize(it, i_edges[1:-1]), 0, len(i_edges) - 2)
    r_idx = np.clip(np.digitize(r, r_edges[1:-1]), 0, len(r_edges) - 2)
    ni, nr = len(i_edges) - 1, len(r_edges) - 1
    H = np.zeros((ni, nr, 2), dtype=np.float64)
    np.add.at(H, (i_idx, r_idx, yy), 1.0)
    cum = H.cumsum(0).cumsum(1)  # cum[i,j,y] = 计数 it<=edge[i+1] & r<=edge[j+1]
    tp = cum[:, :, 1]
    fp = cum[:, :, 0]
    fn = n_pos - tp
    iou = np.divide(tp, tp + fp + fn, out=np.full_like(tp, -1.0), where=(tp + fp + fn) > 0)
    k = int(np.nanargmax(iou))
    bi, bj = np.unravel_index(k, iou.shape)
    best_it = {"tau_i": float(i_edges[bi + 1]), "tau_r": float(r_edges[bj + 1]),
               "train_iou": float(iou[bi, bj])}

    # ground 基线：row >= r0 且 range <= tau_r
    Hr = np.zeros((64, nr, 2), dtype=np.float64)
    np.add.at(Hr, (rw, r_idx, yy), 1.0)
    cumr = Hr[::-1].cumsum(0)[::-1].cumsum(1)  # cumr[row, j] = row'>=row & r<=edge[j+1]
    tp_r = cumr[:, :, 1]
    fp_r = cumr[:, :, 0]
    fn_r = n_pos - tp_r
    iou_r = np.divide(tp_r, tp_r + fp_r + fn_r, out=np.full_like(tp_r, -1.0),
                      where=(tp_r + fp_r + fn_r) > 0)
    lo, hi = int(D28["baseline"]["ground_rows"][0]), int(D28["baseline"]["ground_rows"][1])
    lo = max(0, min(63, lo))
    # config 的 ground_rows 是闭区间 [30,63]，切片上界需 +1 才能把 row=63 纳入搜索
    hi = max(lo + 1, min(64, hi + 1))
    sub = iou_r[lo:hi]
    kk = int(np.nanargmax(sub))
    br, bj2 = np.unravel_index(kk, sub.shape)
    row0 = lo + br
    best_g = {"row0": int(row0), "tau_r": float(r_edges[bj2 + 1]),
              "train_iou": float(sub[br, bj2])}
    return {"h_intensity": best_it, "h_ground": best_g, "pos_rate": pos_rate,
            "i_edges": i_edges.tolist(), "r_edges": r_edges.tolist()}


def predict_heuristic(x, r, params, which):
    if params is None:
        return np.zeros(r.shape, dtype=bool)
    if which == "h_intensity":
        p = params["h_intensity"]
        if p.get("tau_i") is None or p.get("tau_r") is None:
            return np.zeros(r.shape, dtype=bool)
        return (x[1].astype(np.float32) <= p["tau_i"]) & (r <= p["tau_r"])
    p = params["h_ground"]
    if p.get("tau_r") is None or p.get("row0") is None:
        return np.zeros(r.shape, dtype=bool)
    rows = np.arange(r.shape[0])[:, None]
    return (rows >= p["row0"]) & (r <= p["tau_r"])


# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #
def build_model():
    import torch
    import torch.nn as nn

    base = int(D28["train"]["base_channels"])

    class LiteUNet(nn.Module):
        def __init__(self):
            super().__init__()
            def blk(cin, cout):
                return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout),
                                     nn.ReLU(inplace=True),
                                     nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout),
                                     nn.ReLU(inplace=True))
            self.e1 = blk(3, base)
            self.e2 = blk(base, base * 2)
            self.pool = nn.MaxPool2d(2)
            self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
            self.d1 = blk(base * 2, base)
            self.out = nn.Conv2d(base, 2, 1)

        def forward(self, x):
            s1 = self.e1(x)
            s2 = self.e2(self.pool(s1))
            u = self.up1(s2)
            d = self.d1(torch.cat([u, s1], dim=1))
            return self.out(d)

    return LiteUNet()


def seg_counts(pred, y):
    """只统计有监督像素：返回 tp, fp, fn, tn。"""
    sup = y >= 0
    p = pred[sup].astype(bool)
    t = (y[sup] == 1)
    tp = int((p & t).sum())
    fp = int((p & ~t).sum())
    fn = int((~p & t).sum())
    tn = int((~p & ~t).sum())
    return tp, fp, fn, tn


def _iou(tp, fp, fn):
    d = tp + fp + fn
    return float(tp / d) if d > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser(description="方向二十八 阶段2：LiteUNet 积雪分割 + LOSO")
    ap.add_argument("--root", default=None)
    ap.add_argument("--folds", default=None, help="只跑指定序列，如 11,12（冒烟用）")
    ap.add_argument("--seeds", default=None, help="覆盖种子，如 42")
    args = ap.parse_args()
    C.exp_root(args.root)
    C.stage_banner("方向二十八 阶段2：LiteUNet 距离视图积雪分割（LOSO）")

    audit = C.jload(C.out_path("d28", "label_audit.json"))
    if audit.get("stopped"):
        C.log("阶段0 判定 STOP，按预注册不进入训练。")
        return
    seqs_all = list(audit["sequences"])  # 原恒真表达式 [s for s in X if s in X] 无意义，直接取序列表
    per = {r["seq"]: r for r in audit["per_sequence"]}
    seqs = [s for s in seqs_all if per.get(s, {}).get("acc_snow_points", 0) > 0]
    if args.folds:
        seqs = [s for s in seqs if s in args.folds.split(",")]
    seeds = C.SEEDS if not args.seeds else [int(s) for s in args.seeds.split(",")]
    C.log("LOSO 序列数=%d，种子=%s" % (len(seqs), seeds))

    import torch
    import torch.nn as nn
    dev = C.device()
    epochs = int(D28["train"]["epochs"])
    batch = int(D28["train"]["batch"])
    lr = float(D28["train"]["lr"])
    wd = float(D28["train"]["weight_decay"])
    n_fr = int(D28["train"]["frames_per_seq"])
    n_val = int(D28["train"]["val_frames_per_seq"])

    records = []      # 每行 = 一个 (fold, frame, arm, seed)
    fold_summary = []
    hists = {}        # (fold, seed) -> (pos_hist, neg_hist) 供 PR-AUC 用
    for fold in seqs:
        weather = "wads_%s" % fold
        held = sorted(set(C.frame_ids(weather, "train", allow_empty=True)) | set(C.frame_ids(weather, "val", allow_empty=True)))
        tr_weather = [("wads_%s" % s, fid) for s in seqs if s != fold
                      for fid in pick_frames(sorted(C.frame_ids("wads_%s" % s, "train", allow_empty=True)), n_fr)]
        va_weather = [("wads_%s" % s, fid) for s in seqs if s != fold
                      for fid in pick_frames(sorted(C.frame_ids("wads_%s" % s, "val", allow_empty=True)), n_val)]
        C.log("fold %-3s: train %d 帧 / val %d 帧 / held-out %d 帧" %
              (fold, len(tr_weather), len(va_weather), len(held)))

        # 基线只在训练折上拟合（逐序列拟合后按帧数加权中位数合并）
        fits = []
        counts = []
        for s in seqs:
            if s == fold:
                continue
            w = "wads_%s" % s
            fs = [fid for (ww, fid) in tr_weather if ww == w]
            f = fit_heuristics(w, fs)
            if f is not None:
                fits.append(f)
                counts.append(len(fs))
        params = _merge_fits(fits, counts)

        # 评估帧的启发式预测（种子无关）
        for fid in held:
            x, y, m, r = load_frame(weather, fid)
            for arm in ("h_intensity", "h_ground"):
                pr = predict_heuristic(x, r, params, arm)
                tp, fp, fn, tn = seg_counts(pr, y)
                records.append({"fold": fold, "frame_id": fid, "arm": arm, "seed": -1,
                                "tp": tp, "fp": fp, "fn": fn, "tn": tn})
            # 全负预测（平凡对照，用于说明自然正例率）
            tp, fp, fn, tn = seg_counts(np.zeros(r.shape, dtype=bool), y)
            records.append({"fold": fold, "frame_id": fid, "arm": "all_negative", "seed": -1,
                            "tp": tp, "fp": fp, "fn": fn, "tn": tn})

        for seed in seeds:
            C.seed_everything(seed)
            model = build_model().to(dev)
            opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
            lossf = nn.CrossEntropyLoss(ignore_index=-1, reduction="sum")
            best = {"iou": -1.0, "state": None, "epoch": -1}
            t0 = time.time()
            for ep in range(1, epochs + 1):
                model.train()
                rng = np.random.default_rng(seed + ep)
                order = rng.permutation(len(tr_weather))
                for s in range(0, len(order), batch):
                    sel = order[s:s + batch]
                    xs, ys = [], []
                    for i in sel:
                        w, fid = tr_weather[int(i)]
                        x, y, _, _ = load_frame(w, fid)
                        xs.append(np.asarray(x, dtype=np.float32))
                        ys.append(y.astype(np.int64))
                    xb = torch.as_tensor(np.stack(xs), device=dev)
                    yb = torch.as_tensor(np.stack(ys), device=dev)
                    opt.zero_grad(set_to_none=True)
                    out = model(xb)
                    nvalid = int((yb >= 0).sum())
                    if nvalid == 0:
                        continue
                    loss = lossf(out, yb) / float(nvalid)
                    loss.backward()
                    opt.step()
                # 早停：训练序列的 val 帧 IoU
                tp = fp = fn = 0
                model.eval()
                with torch.no_grad():
                    for (w, fid) in va_weather:
                        x, y, _, _ = load_frame(w, fid)
                        xb = torch.as_tensor(np.asarray(x, dtype=np.float32), device=dev)[None]
                        pred = model(xb).argmax(1)[0].cpu().numpy()
                        a, b, c, _ = seg_counts(pred, y)
                        tp += a
                        fp += b
                        fn += c
                iou = _iou(tp, fp, fn)
                if np.isfinite(iou) and iou > best["iou"]:
                    best = {"iou": float(iou), "epoch": ep,
                            "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            if best["state"] is not None:
                model.load_state_dict(best["state"])
            model.eval()
            hp = np.zeros(SCORE_BINS, dtype=np.int64)
            hn = np.zeros(SCORE_BINS, dtype=np.int64)
            with torch.no_grad():
                for fid in held:
                    x, y, m, r = load_frame(weather, fid)
                    xb = torch.as_tensor(np.asarray(x, dtype=np.float32), device=dev)[None]
                    prob = torch.softmax(model(xb), dim=1)[0, 1].cpu().numpy()
                    pred = (prob >= 0.5).astype(np.int64)
                    tp, fp, fn, tn = seg_counts(pred, y)
                    records.append({"fold": fold, "frame_id": fid, "arm": "model", "seed": seed,
                                    "tp": tp, "fp": fp, "fn": fn, "tn": tn})
                    sup = y >= 0
                    hp += np.histogram(prob[(sup) & (y == 1)], bins=SCORE_EDGES)[0]
                    hn += np.histogram(prob[(sup) & (y == 0)], bins=SCORE_EDGES)[0]
            hists[(fold, seed)] = (hp, hn)
            torch.save(best["state"] or model.state_dict(),
                       C.out_path("d28", "model_fold%s_s%d.pt" % (fold, seed)))
            fold_summary.append({"fold": fold, "seed": seed, "best_epoch": best["epoch"],
                                 "internal_val_iou": best["iou"],
                                 "seconds": round(time.time() - t0, 1)})
            C.log("  fold %-3s seed %4d: internal_val_iou=%.4f (%.0fs)" %
                  (fold, seed, best["iou"], time.time() - t0))

    # 汇总
    arms = sorted(set(r["arm"] for r in records))
    metrics = {}
    for arm in arms:
        for seed in sorted(set(r["seed"] for r in records)):
            rows = [r for r in records if r["arm"] == arm and r["seed"] == seed]
            if not rows:
                continue
            tp = sum(r["tp"] for r in rows)
            fp = sum(r["fp"] for r in rows)
            fn = sum(r["fn"] for r in rows)
            per_fold = {}
            for fold in seqs:
                fr = [r for r in rows if r["fold"] == fold]
                if not fr:
                    continue
                per_fold[fold] = _iou(sum(r["tp"] for r in fr), sum(r["fp"] for r in fr),
                                      sum(r["fn"] for r in fr))
            vals = [v for v in per_fold.values() if np.isfinite(v)]
            metrics["%s|seed%d" % (arm, seed)] = {
                "pooled_iou": _iou(tp, fp, fn),
                "mean_fold_iou": float(np.mean(vals)) if vals else None,
                "sd_fold_iou": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                "per_fold": per_fold, "n_folds": len(per_fold),
            }

    out_npz = C.out_path("d28", "fold_metrics.npz")
    hist_pos = np.zeros((len(seqs), len(seeds), SCORE_BINS), dtype=np.int64)
    hist_neg = np.zeros((len(seqs), len(seeds), SCORE_BINS), dtype=np.int64)
    hist_ok = np.zeros((len(seqs), len(seeds)), dtype=bool)
    for fi, fold in enumerate(seqs):
        for si, seed in enumerate(seeds):
            if (fold, seed) in hists:
                hp, hn = hists[(fold, seed)]
                hist_pos[fi, si] = hp
                hist_neg[fi, si] = hn
                hist_ok[fi, si] = True
    np.savez_compressed(
        out_npz,
        fold=np.array([r["fold"] for r in records]),
        frame_id=np.array([r["frame_id"] for r in records]),
        arm=np.array([r["arm"] for r in records]),
        seed=np.array([r["seed"] for r in records], dtype=np.int64),
        tp=np.array([r["tp"] for r in records], dtype=np.int64),
        fp=np.array([r["fp"] for r in records], dtype=np.int64),
        fn=np.array([r["fn"] for r in records], dtype=np.int64),
        tn=np.array([r["tn"] for r in records], dtype=np.int64),
        hist_pos=hist_pos, hist_neg=hist_neg, hist_ok=hist_ok,
        hist_edges=SCORE_EDGES, fold_order=np.array(seqs),
        seed_order=np.array(seeds, dtype=np.int64),
    )
    # 帧清单 SHA：把"哪一折用了哪些帧"固化成可复核的清单
    manifest_frames = {}
    for fold in seqs:
        held = sorted(set(C.frame_ids("wads_%s" % fold, "train", allow_empty=True))
                      | set(C.frame_ids("wads_%s" % fold, "val", allow_empty=True)))
        tr = [(s, fid) for s in seqs if s != fold
              for fid in pick_frames(sorted(C.frame_ids("wads_%s" % s, "train", allow_empty=True)), n_fr)]
        va = [(s, fid) for s in seqs if s != fold
              for fid in pick_frames(sorted(C.frame_ids("wads_%s" % s, "val", allow_empty=True)), n_val)]
        manifest_frames[fold] = {"held_out": held, "train": tr, "val": va}
    manifest_path = C.out_path("d28", "frame_manifest.json")
    C.jdump(manifest_path, {"folds": manifest_frames,
                            "test_access": "forbidden",
                            "note": "每折只用其余序列的 train 帧训练、val 帧早停；留出序列的 train+val 帧只评估"})

    summary = {"direction": "28", "stage": "stage2_train",
               "folds": seqs, "seeds": seeds, "arms": arms,
               "metrics": metrics, "fold_runs": fold_summary,
               "frame_manifest_sha256": C.sha256(manifest_path),
               "budget": {"frames_per_seq": n_fr, "val_frames_per_seq": n_val,
                          "epochs": epochs, "batch": batch,
                          "note": "等间隔抽样，非按难度挑选；仅 train/val 帧"},
               "prereg_sha256": C.prereg_sha("v28"),
               "test_access": "forbidden",
               "natural_positive_rate": audit.get("natural_positive_rate"),
               "files": C.db_sha(out_npz)}
    C.jdump(C.out_path("d28", "summary.json"), summary)
    for k, v in metrics.items():
        C.log("  %-22s pooledIoU=%.4f meanFoldIoU=%.4f±%s" %
              (k, v["pooled_iou"], C.nanify(v["mean_fold_iou"]), C.fmt(v["sd_fold_iou"])))
    C.log("完成。下一步：python s65c_snowcover_eval.py")


def _merge_fits(fits, counts):
    """把逐序列拟合的阈值按中位数合并（等价于"训练折上的稳健汇总"）。"""
    if not fits:
        return None
    w = np.asarray(counts, dtype=np.float64)
    w = w / max(w.sum(), 1.0)

    def wmed(key, sub):
        vals = np.array([f[key][sub] for f in fits if key in f], dtype=np.float64)
        if len(vals) == 0:
            return None
        # 权重须与 vals 逐条对齐（原实现用全局 w，长度/顺序都可能错位）；全零时回退到中位数
        ww = np.asarray(counts, dtype=np.float64)
        keep = [i for i, f in enumerate(fits) if key in f]
        ww = ww[keep] if len(ww) == len(fits) else np.ones(len(vals))
        if ww.sum() <= 0:
            return float(np.median(vals))
        order = np.argsort(vals)
        cw = np.cumsum(ww[order] / ww.sum())
        idx = min(int(np.searchsorted(cw, 0.5)), len(vals) - 1)
        return float(vals[order][idx])

    merged = {"pos_rate": float(np.mean([f["pos_rate"] for f in fits])),
              "i_edges": fits[0]["i_edges"], "r_edges": fits[0]["r_edges"],
              "h_intensity": {"tau_i": wmed("h_intensity", "tau_i"),
                              "tau_r": wmed("h_intensity", "tau_r")},
              "h_ground": {"row0": int(round(wmed("h_ground", "row0") or 40.0)),
                           "tau_r": wmed("h_ground", "tau_r")}}
    return merged


if __name__ == "__main__":
    main()
