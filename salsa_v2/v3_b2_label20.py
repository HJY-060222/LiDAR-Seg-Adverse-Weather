# -*- coding: utf-8 -*-
"""V3 任务4（只读审计）：label==20 与空白帧 FP 覆盖度验证。

为备选 B2 方案查最低前置条件：在 dense_fog val(78) 上，V2b(s42) 在无路牌32帧
误报为 sign(19)、无树干26帧误报为 trunk(16) 的有效点上，其 3x3 邻域或同 ring
左右邻域(±2 col)内包含原始 label==20 的比例；与同距离/同 ring/同序列的"正确
预测背景点"对照；并报告 label==20 实际点数占比与涉及帧数。只读 npz 原始 label，
不碰 test、不改任何资产。输出 v3_pilot_s42/b2_label20_prereq.json。
"""
import os
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
V3 = os.path.join(OUT, "v3_pilot_s42")
NC = 20
H, W = 64, 2048


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def raw_frame(fid):
    p = os.path.join(ROOT, "02_processed", "rangeview", "dense_fog", fid + ".npz")
    with np.load(p) as z:
        return (np.asarray(z["label"], dtype=np.int64),
                np.asarray(z["mask"], dtype=bool),
                np.asarray(z["range"], dtype=np.float32),
                np.asarray(z["intensity"], dtype=np.float32))


def neighborhood_has20(label20, rows, cols, mode):
    """对给定像素点集，判断邻域内是否有原始 label==20。mode: '3x3' | 'ring'。"""
    flags = np.zeros(len(rows), dtype=bool)
    if mode == "3x3":
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr = np.clip(rows + dr, 0, H - 1); cc = np.clip(cols + dc, 0, W - 1)
                flags |= label20[rr, cc]
    else:  # ring ±2 col 同行
        for dc in (-2, -1, 0, 1, 2):
            cc = (cols + dc) % W
            flags |= label20[rows, cc]
    return flags


def matched_bg_sample(fp_rr, fp_cc, fp_range, bg_rr, bg_cc, bg_range, rng_state, bin_width=2.0):
    """按 (ring=行, 距离段=range分桶) 为背景对照点匹配抽样：每个误报点抽1个同条件背景点。
    同序列前缀条件在同帧内天然满足。若无同 (row,bin) 背景则放宽到同 row；仍无则跳过。"""
    fp_rr = np.asarray(fp_rr); fp_cc = np.asarray(fp_cc); fpr = np.asarray(fp_range)
    bg_rr = np.asarray(bg_rr); bg_cc = np.asarray(bg_cc); bgr = np.asarray(bg_range)
    if len(fp_rr) == 0 or len(bg_rr) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    fb = np.floor(fpr / bin_width).astype(int); bb = np.floor(bgr / bin_width).astype(int)
    from collections import defaultdict
    by_key = defaultdict(list); by_row = defaultdict(list)
    for i in range(len(bg_rr)):
        by_key[(int(bg_rr[i]), int(bb[i]))].append(i)
        by_row[int(bg_rr[i])].append(i)
    sel_r, sel_c = [], []
    for j in range(len(fp_rr)):
        cand = by_key.get((int(fp_rr[j]), int(fb[j]))) or by_row.get(int(fp_rr[j])) or []
        if cand:
            k = int(rng_state.choice(cand))
            sel_r.append(bg_rr[k]); sel_c.append(bg_cc[k])
    return np.asarray(sel_r, dtype=int), np.asarray(sel_c, dtype=int)


def permute_label20(label20, valid, seed):
    """帧内置换负对照：把 label==20 点在同一 ring(行) 内随机重排到有效点上，
    保持每行 label20 数量不变；置换后原 invalid 位置清除。"""
    perm = np.zeros_like(label20)
    rng = np.random.default_rng(int(seed))
    for r in range(H):
        orig = np.where(label20[r])[0]
        if len(orig) == 0:
            continue
        cand = np.where(valid[r])[0]      # 有效点（label20 已被映射为0，不在其中）
        if len(cand) >= len(orig):
            chosen = rng.choice(cand, size=len(orig), replace=False)
            perm[r, chosen] = True
    return perm


def main():
    os.makedirs(V3, exist_ok=True)
    with open(os.path.join(ROOT, "02_processed", "splits", "dense_fog_split.json"), encoding="utf-8") as f:
        split = json.load(f)
    val_ids = sorted(set(split["val"]))
    # V2b s42 的逐帧预测：从 val CM 无法还原像素级 pred，需重新前向一次（只读权重，不重训）
    import torch
    from models.salsa_full import SalsaNextLite
    from final_test_v2b import WEIGHTS, sha256, rig_precision
    rel, expect = WEIGHTS[("full_lovasz_v2b", 42)]
    wp = os.path.join(ROOT, "03_code（2）", "salsa_v2", rel)
    if sha256(wp) != expect:
        raise RuntimeError("V2b s42 weight sha mismatch")
    sd = torch.load(wp, map_location="cpu", weights_only=True)
    if isinstance(sd, dict):
        for k in ("model", "state_dict", "model_state_dict"):
            if k in sd and isinstance(sd[k], dict):
                sd = sd[k]; break
    m = SalsaNextLite(); m.load_state_dict(sd, strict=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = m.eval().to(dev)
    rig_precision()

    stats = {c: dict(fp_points=0, fp_with20_3x3=0, fp_with20_ring=0,
                     bg_points=0, bg_with20_3x3=0, bg_with20_ring=0,
                     matched_bg_points=0, matched_bg_with20_3x3=0, matched_bg_with20_ring=0,
                     perm_fp_points=0, perm_fp_with20_3x3=0, perm_fp_with20_ring=0)
             for c in (19, 16)}
    label20_total = 0; label20_frames = 0; val_pixels = 0
    rng_match = np.random.default_rng(20261208)
    with torch.no_grad():
        for fi, fid in enumerate(val_ids):
            y, mask, rng, it = raw_frame(fid)
            label20 = (y == 20)
            label20_total += int(label20.sum())
            label20_frames += int(label20.any())
            val_pixels += y.size
            ym = y.copy(); ym[ym == 20] = 0; ym = np.clip(ym, 0, NC - 1)
            x = np.stack([rng, it]).astype(np.float32)[None, ...]
            lg, _ = m(torch.from_numpy(x).to(dev))
            pred = lg.argmax(1).cpu().numpy()[0]
            valid = mask & (ym > 0) & (ym < 20)
            # 帧内置换负对照：同 ring 随机重排 label20 位置（每帧每类共用同一置换）
            label20_perm = permute_label20(label20, valid, 20261208 + fi) if label20.any() else label20
            for c in (19, 16):
                gt_c = valid & (ym == c)
                if gt_c.any():
                    continue  # 只看该帧 GT 无类 c（空白帧）
                fp = valid & (pred == c)
                bg = valid & (pred != c) & (pred != 0)
                rr, cc = np.where(fp)
                if len(rr):
                    stats[c]["fp_points"] += len(rr)
                    stats[c]["fp_with20_3x3"] += int(neighborhood_has20(label20, rr, cc, "3x3").sum())
                    stats[c]["fp_with20_ring"] += int(neighborhood_has20(label20, rr, cc, "ring").sum())
                    # 置换对照：误报点邻域内"被重排的 label20"出现比例
                    stats[c]["perm_fp_points"] += len(rr)
                    stats[c]["perm_fp_with20_3x3"] += int(neighborhood_has20(label20_perm, rr, cc, "3x3").sum())
                    stats[c]["perm_fp_with20_ring"] += int(neighborhood_has20(label20_perm, rr, cc, "ring").sum())
                rr2, cc2 = np.where(bg)
                if len(rr2):
                    stats[c]["bg_points"] += len(rr2)
                    stats[c]["bg_with20_3x3"] += int(neighborhood_has20(label20, rr2, cc2, "3x3").sum())
                    stats[c]["bg_with20_ring"] += int(neighborhood_has20(label20, rr2, cc2, "ring").sum())
                    # 同 (ring, 距离段) 匹配抽样背景对照
                    if len(rr):
                        mrr, mcc = matched_bg_sample(rr, cc, rng[rr, cc], rr2, cc2, rng[rr2, cc2], rng_match)
                        if len(mrr):
                            stats[c]["matched_bg_points"] += len(mrr)
                            stats[c]["matched_bg_with20_3x3"] += int(neighborhood_has20(label20, mrr, mcc, "3x3").sum())
                            stats[c]["matched_bg_with20_ring"] += int(neighborhood_has20(label20, mrr, mcc, "ring").sum())

    def frac(num, den):
        return (num / den) if den else None

    out = {}
    for c in (19, 16):
        s = stats[c]
        out[f"class_{c}"] = dict(
            fp_points=s["fp_points"],
            fp_3x3_with20_frac=frac(s["fp_with20_3x3"], s["fp_points"]),
            fp_ring_with20_frac=frac(s["fp_with20_ring"], s["fp_points"]),
            bg_points=s["bg_points"],
            bg_3x3_with20_frac=frac(s["bg_with20_3x3"], s["bg_points"]),
            bg_ring_with20_frac=frac(s["bg_with20_ring"], s["bg_points"]),
            matched_bg_points=s["matched_bg_points"],
            matched_bg_3x3_with20_frac=frac(s["matched_bg_with20_3x3"], s["matched_bg_points"]),
            matched_bg_ring_with20_frac=frac(s["matched_bg_with20_ring"], s["matched_bg_points"]),
            perm_fp_points=s["perm_fp_points"],
            perm_fp_3x3_with20_frac=frac(s["perm_fp_with20_3x3"], s["perm_fp_points"]),
            perm_fp_ring_with20_frac=frac(s["perm_fp_with20_ring"], s["perm_fp_points"]))
    res = dict(
        part="V3 任务4：label20 与空白帧 FP 覆盖度（dense_fog val，只读）",
        note="V2b s42 冻结权重前向；误报点、同帧全背景、同(ring,距离段)匹配背景、帧内置换label20四种口径邻域包含 label==20 的比例序列前缀同帧天然满足",
        label20=dict(total_points=label20_total, n_frames=label20_frames,
                     frac_of_val_pixels=frac(label20_total, val_pixels)),
        classes=out)
    jp = os.path.join(V3, "b2_label20_prereq.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(dict(json=jp, label20_frames=label20_frames,
                          sign_fp3x3=out["class_19"]["fp_3x3_with20_frac"]), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
