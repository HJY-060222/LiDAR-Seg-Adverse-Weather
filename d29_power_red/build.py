# -*- coding: utf-8 -*-
"""方向29 功效补足 阶段0/1：四天气合并的序列标签与早期特征构建。

复用 s64_s68_directions/s66a_seqfp_build.py 的 frame_stats / seq_features 口径，
只把数据域从 dense_fog 扩展为四天气合并，并给序列ID加天气前缀避免 LOSO 串台。
"""
import argparse
import os
import sys

import numpy as np

import dr_common as R

SIBLING = os.path.join(os.path.dirname(R.HERE), "s64_s68_directions")
sys.path.insert(0, SIBLING)
import s66a_seqfp_build as A  # noqa: E402  复用逐帧统计与序列特征函数


def main():
    ap = argparse.ArgumentParser(description="方向29 功效补足：四天气合并特征构建")
    ap.add_argument("--root", default=None)
    ap.add_argument("--frames-per-weather", type=int, default=0, help="调试用，正常留0(全量)")
    args = ap.parse_args()
    R.exp_root(args.root)
    R.stage_banner("方向29 功效补足：四天气合并标签与早期特征", {"weathers": ",".join(R.WEATHERS), "k": R.K})
    R.assert_config_frozen("v29_power")

    model, wsha, v4cfg, _adapter = R.load_v2b(R.device())
    R.log("冻结 V2b 权重 SHA256=%s" % wsha[:16])

    # 逐天气前向、逐序列汇总
    per_frame = {}          # (weather, fid) -> stats
    seq_frames = {}         # merged_seq -> list of (weather, fid, frame_no)
    for weather in R.WEATHERS:
        tr = R.frame_ids(weather, "train")
        va = R.frame_ids(weather, "val")
        ids = sorted(set(tr) | set(va))
        if args.frames_per_weather:
            ids = ids[: args.frames_per_weather]
        split_of = {fid: ("train" if fid in set(tr) else "val") for fid in ids}
        R.log("[%s] 前向 %d 帧（train %d / val %d）" % (weather, len(ids), len(tr), len(va)))
        for i, fid in enumerate(ids):
            rv = R.read_rv(weather, fid)
            logits = R.forward_frame(model, R.model_input(rv), R.device())
            st = A.frame_stats(rv, logits)   # 与 s66a 完全同口径
            st["weather"] = weather
            st["fid"] = fid
            st["frame_no"] = R.frame_no(fid)
            st["split"] = split_of[fid]
            per_frame[(weather, fid)] = st
            mseq = R.merged_seq_id(weather, fid)
            seq_frames.setdefault(mseq, []).append((weather, fid, st["frame_no"]))
            if (i + 1) % 100 == 0:
                R.log("  %s %d/%d" % (weather, i + 1, len(ids)))

    # 逐序列：标签（空白帧 sign 误报密度）、早期特征（前 k 帧）
    table = []
    feats, feats1, feats5, labels, groups = [], [], [], [], []
    for mseq in sorted(seq_frames):
        items = sorted(seq_frames[mseq], key=lambda t: t[2])  # 按帧号排序
        weather = items[0][0]
        splits = set(per_frame[(w, f)]["split"] for w, f, _ in items)
        split = "train" if "train" in splits else "val"
        blank_sign = [per_frame[(w, f)]["sign_pred_px"]
                      for w, f, _ in items if per_frame[(w, f)]["sign_gt_px"] == 0]
        blank_truck = [per_frame[(w, f)]["truck_pred_px"]
                       for w, f, _ in items if per_frame[(w, f)]["truck_gt_px"] == 0]
        density = float(np.mean(blank_sign)) if blank_sign else 0.0
        got = [per_frame[(w, f)] for w, f, _ in items[: R.K]]  # 前 k 帧
        if len(got) == 0:
            continue
        table.append({"merged_seq": mseq, "weather": weather, "split": split,
                      "n_frames": len(items), "n_blank_sign_frames": len(blank_sign),
                      "sign_fp_px_total": int(np.sum(blank_sign)), "sign_fp_density": density,
                      "n_blank_truck_frames": len(blank_truck),
                      "truck_fp_px_total": int(np.sum(blank_truck)),
                      "truck_fp_density": float(np.mean(blank_truck)) if blank_truck else 0.0,
                      "first_k_frames": [fn for _, _, fn in items[: R.K]]})
        feats.append(A.seq_features(got))
        feats1.append(A.seq_features(got[:1]))
        feats5.append(A.seq_features(got[: min(5, R.K)]))
        groups.append(mseq)

    # 标签阈值：只在 train 序列上取分位并冻结
    dens_tr = np.array([t["sign_fp_density"] for t in table if t["split"] == "train"], dtype=np.float64)
    if len(dens_tr) == 0:
        raise RuntimeError("没有 train 序列，无法确定标签阈值")
    thr = float(np.quantile(dens_tr, float(R.CFGD29["label"]["quartile"])))
    split_by_seq = {t["merged_seq"]: t["split"] for t in table}
    labels = [int(t["sign_fp_density"] > thr) for t in table]
    y = np.asarray(labels, dtype=np.int64)
    X = np.stack(feats)
    X1 = np.stack(feats1)
    X5 = np.stack(feats5)
    names = A.feature_names()
    if len(names) != X.shape[1]:
        raise RuntimeError("特征名数 %d != 特征维 %d" % (len(names), X.shape[1]))

    n_seq = len(groups)
    n_pos = int(y.sum())
    n_train_seq = sum(1 for t in table if t["split"] == "train")
    n_val_seq = sum(1 for t in table if t["split"] == "val")
    powered = (n_seq >= int(R.CFGD29["power"]["min_sequences"])
               and n_pos >= int(R.CFGD29["power"]["min_positives"]))
    R.log("合并序列=%d（train %d / val %d），正类=%d，阈值密度=%.3f，功效达标=%s" %
          (n_seq, n_train_seq, n_val_seq, n_pos, thr, powered))
    if not powered:
        R.log("[警告] 合并后仍未达功效门槛，eval.py 将保持 PILOT_ONLY，不会判红/绿")

    # 全局断言：序列ID唯一、天气前缀正确
    assert len(set(groups)) == n_seq, "序列ID不唯一"
    assert all("|" in g for g in groups), "存在未加天气前缀的序列ID"

    # 先落盘最昂贵的特征（V2b 前向 3 分钟），再写 csv/json；即便后续写盘异常也可复用
    R.savez_compressed(R.out_path("features.npz"),
                       X=X, X1=X1, X5=X5, y=y, groups=np.array(groups),
                       feature_names=np.array(names), k=np.int64(R.K), k5=np.int64(min(5, R.K)))
    R.write_csv(R.out_path("seq_table.csv"), table,
                ["merged_seq", "weather", "split", "n_frames", "n_blank_sign_frames",
                 "sign_fp_px_total", "sign_fp_density", "n_blank_truck_frames",
                 "truck_fp_px_total", "truck_fp_density", "label"])
    build = {
        "direction": "29", "stage": "stage0_1_build_power",
        "data_definition": "merged 4 weathers official train+val",
        "weathers": list(R.WEATHERS), "k": R.K,
        "n_sequences": n_seq, "n_positive": n_pos,
        "n_train_seq": n_train_seq, "n_val_seq": n_val_seq,
        "per_weather_seq": {w: sum(1 for t in table if t["weather"] == w) for w in R.WEATHERS},
        "threshold": thr, "threshold_source": "train sequences only (merged)",
        "threshold_quantile": float(R.CFGD29["label"]["quartile"]),
        "powered": bool(powered), "power_gate": R.CFGD29["power"],
        "feature_dim": int(X.shape[1]), "feature_names": names,
        "v2b_weight_sha256": wsha, "v2b_split_sha256_expected": v4cfg["split"]["sha256"],
        "seq_id_scheme": "<weather>|<original_seq>",
        "prereg_sha256": R.prereg_sha("v29_power"),
        "test_access": "forbidden", "device": R.device_report(),
    }
    R.jdump(R.out_path("build.json"), build)
    R.log("写出：seq_table.csv / features.npz / build.json")


if __name__ == "__main__":
    main()
