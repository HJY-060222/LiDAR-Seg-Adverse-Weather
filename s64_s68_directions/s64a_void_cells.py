# -*- coding: utf-8 -*-
"""方向二十七 阶段1（数据构建）：s64a_void_cells.py

产出（outputs/d27/）：
  cells_train.csv / cells_val.csv  空洞单元表（几何统计 + 银标）
  cells_kitti.csv                  SemanticKITTI 晴天特异性对照单元
  gold_template.csv                人工金标模板（各天气 100 单元，两名标注者盲标）
  manifest.json                    协议、计数、SHA-256 封存

红线：只读 train/val；KITTI 的 test 帧永不读取；银标不参与任何阈值拟合。
"""
import argparse
import hashlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C           # noqa: E402
import void as V             # noqa: E402

D27 = C.CFG["d27"]
FIELDS = ["weather", "split", "frame_id", "seq", "unit_id", "row", "col_start", "width",
          "r_left", "r_right", "r_exp", "gap", "coh", "coh_left", "coh_right", "coh_denom",
          "it_left", "it_right", "it_shoulder", "it_local_median", "heuristic_label"]
KFIELDS = ["weather", "split", "frame_id", "seq", "unit_id", "row", "col_start", "width",
           "r_left", "r_right", "r_exp", "gap", "coh", "it_shoulder", "heuristic_label"]


def _rng_for(tag, seed):
    h = hashlib.sha256(("%s|%d" % (tag, int(seed))).encode("utf-8")).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


def collect_weather(weather, split, caps, seed, verbose=True, frames=None):
    """按固定随机帧序流式收集单元，直到每类配额填满或帧耗尽。

    frames 显式给定时使用它（方向27要求序列互斥，必须传 seq_disjoint_split 的结果）；
    否则退回官方 split（仅用于不需要序列互斥的方向）。
    """
    frames = C.frame_ids(weather, split) if frames is None else list(frames)
    rng = _rng_for("%s|%s" % (weather, split), seed)
    order = rng.permutation(len(frames))
    counts = {k: 0 for k in V.LABELS}
    rows = []
    n_frames = 0
    for oi in order:
        fid = frames[int(oi)]
        rv = C.read_rv(weather, fid)
        units = V.frame_units(rv["range"], rv["intensity"], rv["mask"], D27)
        n_frames += 1
        for u in units:
            lab = u["heuristic_label"]
            if counts.get(lab, 0) >= caps.get(lab, 0):
                continue
            counts[lab] = counts.get(lab, 0) + 1
            row = dict(u)
            row.update({"weather": weather, "split": split, "frame_id": fid,
                        "seq": C.seq_of(fid)})
            rows.append(row)
        if all(counts.get(k, 0) >= caps.get(k, 0) for k in V.LABELS):
            break
    if verbose:
        C.log("  %-10s %-5s frames=%3d units=%5d %s" %
              (weather, split, n_frames, len(rows), counts))
    return rows, {"weather": weather, "split": split, "frames_scanned": n_frames,
                  "units": len(rows), "by_label": counts}


def collect_kitti():
    """晴天特异性对照：全量先扫（只为统计总体标签比例），再按均匀随机抽样到 max_units。

    注意：必须均匀抽样而不是分层抽样——特异性是"衰减占全部单元"的比例，分层会把它抬虚。
    """
    k = D27["kitti"]
    out, stats = [], []
    pop = {kk: 0 for kk in V.LABELS}
    pop_total = 0
    for seq in k["seqs"]:
        weather = "kitti_%s" % seq
        frames = C.kitti_frame_ids(seq, "val")[: int(k["max_frames"])]
        cnt = {kk: 0 for kk in V.LABELS}
        n_units = 0
        for fid in frames:
            rv = C.read_rv(weather, fid)
            units = V.frame_units(rv["range"], rv["intensity"], rv["mask"], D27)
            for u in units:
                cnt[u["heuristic_label"]] += 1
                n_units += 1
                row = dict(u)
                row.update({"weather": weather, "split": "val", "frame_id": fid,
                            "seq": C.seq_of(fid)})
                out.append(row)
        for kk in V.LABELS:
            pop[kk] += cnt[kk]
        pop_total += n_units
        stats.append({"weather": weather, "frames": len(frames), "units_all": n_units,
                      "by_label_all": cnt})
        C.log("  %-10s kitti frames=%d units=%d %s" % (weather, len(frames), n_units, cnt))

    cap = int(k.get("max_units", 4000))
    kept = out
    if len(out) > cap:
        rng = _rng_for("kitti", D27["gold"]["seed"])
        idx = rng.choice(len(out), size=cap, replace=False)
        kept = [out[int(i)] for i in sorted(idx.tolist())]
        C.log("  kitti 均匀抽样：%d -> %d（总体标签比例另存，供特异性用）" % (len(out), len(kept)))
    stats.append({"kitti_population": {"units": pop_total, "by_label": pop,
                                       "attenuation_rate_rule":
                                           (pop["attenuation"] / pop_total) if pop_total else None}})
    return kept, stats


def build_gold(rows_val):
    """从 val 单元里按银标分层抽 100/天气，生成双人盲标模板（不含任何答案提示）。"""
    g = D27["gold"]
    rng = _rng_for("gold", g["seed"])
    picked = []
    for weather in g["weathers"]:
        cand = [r for r in rows_val if r["weather"] == weather and r["heuristic_label"] != "ambiguous"]
        if not cand:
            C.log("  [warn] %s 无可用 val 单元，金标模板为空" % weather)
            continue
        by_lab = {}
        for r in cand:
            by_lab.setdefault(r["heuristic_label"], []).append(r)
        half = g["n_per_weather"] // 2
        take = []
        used = set()
        for lab in ("shadow", "attenuation"):
            pool = by_lab.get(lab, [])
            if not pool:
                continue
            n = min(half, len(pool))
            idx = rng.choice(len(pool), size=n, replace=False)
            for i in idx:
                r = pool[int(i)]
                take.append(r)
                used.add((r["frame_id"], r["unit_id"]))
        # 若某一类不足，用另一类补足到 n_per_weather
        if len(take) < g["n_per_weather"]:
            left = [r for r in cand if (r["frame_id"], r["unit_id"]) not in used]
            extra = min(g["n_per_weather"] - len(take), len(left))
            if extra > 0:
                idx = rng.choice(len(left), size=extra, replace=False)
                take.extend(left[int(i)] for i in idx)
        for r in take:
            picked.append({"weather": weather, "frame_id": r["frame_id"], "unit_id": r["unit_id"],
                           "row": r["row"], "col_start": r["col_start"], "width": r["width"],
                           "annotatorA": "", "annotatorB": "", "arbitrated": ""})
    return picked


def main():
    ap = argparse.ArgumentParser(description="方向二十七 阶段1：空洞单元表构建")
    ap.add_argument("--root", default=None, help="实验根目录（默认自动探测）")
    ap.add_argument("--quick", action="store_true", help="冒烟：每类只收 200 个单元")
    args = ap.parse_args()
    root = C.exp_root(args.root)
    C.stage_banner("方向二十七 阶段1：单帧空洞类型判别 —— 空洞单元表", {"root": root})

    prereg, prereg_sha = C.freeze_prereg("v27", [
        "# 预注册：方向二十七 单帧空洞类型判别（遮挡阴影 vs 天气衰减）",
        "",
        "假设：两类空洞在单帧统计上可分。",
        "单元：行内被有效回波夹住的连续无回波方位区间，宽度 %d~%d 列（方位角环绕）。"
        % (D27["void"]["min_width_cols"], D27["void"]["max_width_cols"]),
        "银标：遮挡=边界与近距表面对齐且纵向连贯>=%d 行；衰减=远距>=%.0f m 且边界强度<=%.2f*局部中位数；其余 ambiguous。"
        % (D27["rule"]["coh_min_rows"], D27["rule"]["att_min_range_m"], D27["rule"]["att_intensity_ratio"]),
        "唯一主终点：人工金标（dense_fog/snow 各 %d 单元，双人盲标+仲裁）上的宏 F1；Cohen kappa<%.1f 时结论收窄为启发式蒸馏复现。"
        % (D27["gold"]["n_per_weather"], D27["gold"]["min_kappa"]),
        "基线：冻结启发式规则本身、全局强度阈值规则。种子 42/123/2024。",
        "Go：金标宏 F1 相对最优基线配对提升 >=%.2f 且 95%% CI 下界>0，且 KITTI 晴天特异性 >=%.1f。"
        % (D27["gates"]["macro_f1_gain"], D27["gates"]["kitti_specificity"]),
        "阴性：任一不满足按阴性如实记录，不加特征追阳性；金标缺失则不出定量结论。",
        "红线：只读 train/val，不访问 test。",
    ])
    C.log("预注册冻结：%s (sha256=%s)" % (os.path.basename(prereg), prereg_sha[:16]))

    caps_tr = dict(D27["caps"]["train"])
    caps_va = dict(D27["caps"]["val"])
    if args.quick:
        caps_tr = {k: min(v, 200) for k, v in caps_tr.items()}
        caps_va = {k: min(v, 80) for k, v in caps_va.items()}

    train_rows, val_rows, per = [], [], []
    split_meta = {}
    for weather in D27["weathers"]:
        tr_frames, va_frames, meta = C.seq_disjoint_split(weather)
        split_meta[weather] = meta
        # 硬校验：train/val 按整序列互斥，禁止官方帧级重叠（否则金标被同序列时序相关性污染）
        tr_seqs = set(C.seq_of(f) for f in tr_frames)
        va_seqs = set(C.seq_of(f) for f in va_frames)
        overlap = tr_seqs & va_seqs
        if overlap:
            raise RuntimeError("%s 序列互斥重划失败：train/val 共享 %d 个序列 %s" %
                               (weather, len(overlap), sorted(overlap)[:3]))
        C.log("%s: 序列互斥重划 -> train %d 帧/%d 序列, val %d 帧/%d 序列" %
              (weather, len(tr_frames), len(meta["train_seqs"]), len(va_frames), len(meta["val_seqs"])))
        r, s = collect_weather(weather, "train", caps_tr, C.SEEDS[0], frames=tr_frames)
        train_rows.extend(r)
        per.append(s)
        r, s = collect_weather(weather, "val", caps_va, C.SEEDS[0], frames=va_frames)
        val_rows.extend(r)
        per.append(s)

    kitti_rows, kitti_stats = collect_kitti()

    gold = build_gold(val_rows)
    C.log("金标模板：%d 条（%s）" % (len(gold), "、".join(D27["gold"]["weathers"])))

    # 落盘前最终校验：金标来自 val，训练来自 train，二者必须序列互斥
    seq_tr = set(r["seq"] for r in train_rows)
    seq_va = set(r["seq"] for r in val_rows)
    bad_overlap = seq_tr & seq_va
    if bad_overlap:
        raise RuntimeError("train/val 单元序列重叠 %d 个：%s（金标评估会被时序泄漏污染）" %
                           (len(bad_overlap), sorted(bad_overlap)[:3]))

    p_tr = C.out_path("d27", "cells_train.csv")
    p_va = C.out_path("d27", "cells_val.csv")
    p_kt = C.out_path("d27", "cells_kitti.csv")
    p_gd = C.out_path("d27", "gold_template.csv")
    C.write_csv(p_tr, train_rows, FIELDS)
    C.write_csv(p_va, val_rows, FIELDS)
    C.write_csv(p_kt, kitti_rows, KFIELDS)
    C.write_csv(p_gd, gold, ["weather", "frame_id", "unit_id", "row", "col_start", "width",
                             "annotatorA", "annotatorB", "arbitrated"])

    def _dist(rows):
        d = {}
        for r in rows:
            d.setdefault(r["weather"], {k: 0 for k in V.LABELS})
            d[r["weather"]][r["heuristic_label"]] += 1
        return d

    manifest = {
        "direction": "27",
        "stage": "stage1_cells",
        "protocol": {
            "unit": "row-wise interior void run, azimuth wrap",
            "void": D27["void"], "rule": D27["rule"],
            "caps": {"train": caps_tr, "val": caps_va},
            "seq_split": D27["seq_split"],
            "warning": "官方 train/val 共享序列；本方向在 train+val 并集上按整序列重划为序列互斥子集",
        },
        "split_meta": split_meta,
        "per_group": per,
        "kitti": kitti_stats,
        "counts": {"train": len(train_rows), "val": len(val_rows), "kitti": len(kitti_rows),
                   "gold": len(gold)},
        "label_distribution": {"train": _dist(train_rows), "val": _dist(val_rows)},
        "files": C.db_sha(p_tr, p_va, p_kt, p_gd),
        "prereg_sha256": prereg_sha,
        "test_access": "forbidden",
        "device": C.device_report(),
    }
    C.jdump(C.out_path("d27", "manifest.json"), manifest)
    C.log("完成：train=%d val=%d kitti=%d" % (len(train_rows), len(val_rows), len(kitti_rows)))
    C.log("下一步：python s64b_void_train.py")


if __name__ == "__main__":
    main()
