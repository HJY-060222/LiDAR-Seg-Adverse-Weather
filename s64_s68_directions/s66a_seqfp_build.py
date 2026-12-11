# -*- coding: utf-8 -*-
"""方向二十九 阶段0/1（功效核算 + 标签与特征构建）：s66a_seqfp_build.py

做法：
  1) 冻结 V2b（seed42）对 dense_fog train/val 全部帧做一次前向，得到逐帧空白帧误报像素；
  2) 序列标签 = 该序列"空白帧误报密度"（空白帧平均 traffic-sign 误报像素）；
     阈值 = 只在 train 序列上取 75% 分位并冻结，val 序列用同一阈值打标；
  3) 特征只用该序列前 k 帧（k<=10）的输入统计与 V2b 输出统计，代码里硬断言帧序号 < k。

红线：只读 dense_fog train/val；V2b 权重冻结（adapter 三重 SHA/键数/参数量校验）。
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C           # noqa: E402

D29 = C.CFG["d29"]
K = int(D29["k"])
SIGN = C.SIGN_CLASS
FB = int(D29["features"]["intensity_bins"])
RB = int(D29["features"]["range_bins"])
PCTS = [int(x) for x in D29["features"]["range_percentiles"]]


def frame_stats(rv, logits):
    """逐帧输入统计 + 冻结 V2b 输出统计（全部不依赖真值的部分先算，真值只用于标签）。"""
    m = rv["mask"]
    n = int(m.sum())
    r = rv["range"][m].astype(np.float64)
    it = rv["intensity"][m].astype(np.float64)
    pred = logits.argmax(0).astype(np.int64)
    lg = logits.astype(np.float64)
    # margin / entropy 只在有效像素上算
    srt = np.sort(lg, axis=0)
    margin = (srt[-1] - srt[-2])[m]
    z = lg - lg.max(0, keepdims=True)
    p = np.exp(z)
    p /= p.sum(0, keepdims=True)
    ent = (-(p * np.log(np.maximum(p, 1e-12))).sum(0))[m]
    counts = np.bincount(pred[m], minlength=C.NC).astype(np.float64)
    y = rv["label"]
    gt_count = np.bincount(y[m], minlength=C.NC).astype(np.int64)
    return {
        "n_valid": n,
        "intensity_mean": float(it.mean()) if n else 0.0,
        "intensity_hist": np.histogram(it, bins=FB, range=(0.0, 1.0))[0].astype(np.float64),
        "range_pct": (np.percentile(r, PCTS).astype(np.float64) if n else np.zeros(len(PCTS))),
        "range_hist": np.histogram(r, bins=RB, range=(0.0, 80.0))[0].astype(np.float64),
        "pred_counts": counts,
        "pred_frac": counts / max(n, 1),
        "margin_mean": float(margin.mean()) if n else 0.0,
        "margin_std": float(margin.std(ddof=1)) if n > 1 else 0.0,
        "entropy_mean": float(ent.mean()) if n else 0.0,
        "gt_count": gt_count,
        "sign_pred_px": int(((pred == SIGN) & m).sum()),
        "sign_gt_px": int(gt_count[SIGN]),
        "truck_pred_px": int(((pred == 16) & m).sum()),
        "truck_gt_px": int(gt_count[16]),
    }


def feature_names():
    return (["n_valid_mean", "n_valid_std", "intensity_mean"]
            + ["it_hist_%d" % i for i in range(FB)]
            + ["range_pct_%d" % p for p in PCTS]
            + ["range_hist_%d" % i for i in range(RB)]
            + ["pred_frac_%d" % i for i in range(C.NC)]
            + ["margin_mean", "margin_std", "entropy_mean", "sign_pred_std", "truck_pred_std"])


def seq_features(got):
    """把若干帧的统计聚合成一条序列特征（只用这些帧，调用方保证帧序号 < k）。"""
    n_mean = float(np.mean([g["n_valid"] for g in got]))
    v = [n_mean / 1e4,
         float(np.std([g["n_valid"] for g in got], ddof=1)) / 1e4 if len(got) > 1 else 0.0,
         float(np.mean([g["intensity_mean"] for g in got]))]
    v.extend(np.mean([g["intensity_hist"] for g in got], axis=0) / max(n_mean, 1.0))
    v.extend(np.mean([g["range_pct"] for g in got], axis=0) / 80.0)
    v.extend(np.mean([g["range_hist"] for g in got], axis=0) / max(n_mean, 1.0))
    v.extend(np.mean([g["pred_frac"] for g in got], axis=0))
    v.extend([float(np.mean([g["margin_mean"] for g in got])),
              float(np.mean([g["margin_std"] for g in got])),
              float(np.mean([g["entropy_mean"] for g in got]))])
    v.extend([float(np.std([g["sign_pred_px"] for g in got], ddof=1)) / 100.0 if len(got) > 1 else 0.0,
              float(np.std([g["truck_pred_px"] for g in got], ddof=1)) / 100.0 if len(got) > 1 else 0.0])
    return np.asarray(v, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser(description="方向二十九 阶段0/1：序列级误报标签与早期特征")
    ap.add_argument("--root", default=None)
    ap.add_argument("--frames", type=int, default=0, help="调试：只跑前 N 帧（会破坏标签，仅冒烟）")
    args = ap.parse_args()
    C.exp_root(args.root)
    C.stage_banner("方向二十九 阶段0/1：高误报序列标签与早期特征", {"k": K})

    prereg, prereg_sha = C.freeze_prereg("v29", [
        "# 预注册：方向二十九 高误报场景的序列级早期预警",
        "",
        "假设：高误报序列在早期帧（k<=%d）即可识别。" % K,
        "标签：序列全序列空白帧 traffic-sign 误报密度；分位阈值 %.2f 只在 train 序列上确定并冻结，"
        % float(D29["label"]["quartile"]) + "val 序列用同一阈值打标。",
        "特征：前 k 帧聚合统计（回波计数、强度直方图、距离分布、V2b 各类预测像素数与 margin 统计），"
        "代码断言全部特征帧序号 <k，不使用任何真值标签做特征。",
        "唯一主终点：LOSO AUROC（序列块 bootstrap 10000 次、ddof=1）。",
        "判据：AUROC>=%.2f 且 95%% CI 下界>%.1f，且经 Holm 校正优于全部基线。" % (D29["gates"]["auroc"], D29["gates"]["ci_lower"]),
        "功效降级：序列总数 <%d 或正类 <%d 时按先导证据口径报告，不出定量结论、不补数据追阳性。"
        % (D29["power"]["min_sequences"], D29["power"]["min_positives"]),
        "k 敏感性只用于解释；正文 k in {5,10,20} 与 k<=10 冲突，按更严格的 k<=10 执行并登记。",
        "只做监测预警，不改 V2b 输出、不抑制误报、不访问 test。",
    ])
    C.log("预注册冻结：%s" % os.path.basename(prereg))

    train_ids = C.frame_ids("dense_fog", "train")
    val_ids = C.frame_ids("dense_fog", "val")
    all_ids = train_ids + val_ids
    split_of = {fid: "train" for fid in train_ids}
    split_of.update({fid: "val" for fid in val_ids})
    if args.frames:
        all_ids = all_ids[: int(args.frames)]

    import torch
    dev = C.device()
    model, wsha, v4cfg, A = C.load_v2b(dev)
    C.log("冻结 V2b 权重 SHA256=%s（与 v4 config 记录一致）" % wsha[:16])

    per_frame = {}
    for i, fid in enumerate(sorted(all_ids)):
        rv = C.read_rv("dense_fog", fid)
        logits = C.forward_frame(model, C.model_input(rv), dev)
        st = frame_stats(rv, logits)
        st["seq"] = C.seq_of(fid)
        st["frame_no"] = C.frame_no(fid)
        st["split"] = split_of[fid]
        per_frame[fid] = st
        if (i + 1) % 50 == 0:
            C.log("  前向 %d/%d 帧" % (i + 1, len(all_ids)))

    # 逐序列汇总：标签用全序列（帧数最多 43，无需抽样）
    # 序列归属：官方划分是帧级的且部分序列跨 train/val；这里按"出现在 train 帧即算 train 序列"
    # 判定（阈值只用 train 序列，避免用 val-only 序列定分位），并在 build.json 记录重叠数。
    seqs = {}
    for fid, st in per_frame.items():
        s = seqs.setdefault(st["seq"], {"frames": [], "splits": set()})
        s["frames"].append(fid)
        s["splits"].add(st["split"])
    n_overlap = sum(1 for s in seqs.values() if len(s["splits"]) > 1)
    table = []
    for seq, info in seqs.items():
        fids = sorted(info["frames"], key=lambda f: per_frame[f]["frame_no"])
        split = "train" if "train" in info["splits"] else "val"
        blank_sign = [per_frame[f]["sign_pred_px"] for f in fids if per_frame[f]["sign_gt_px"] == 0]
        blank_truck = [per_frame[f]["truck_pred_px"] for f in fids if per_frame[f]["truck_gt_px"] == 0]
        n_blank = len(blank_sign)
        density = float(np.mean(blank_sign)) if n_blank else 0.0
        ranks = {f: i for i, f in enumerate(fids)}
        used = fids[:K]
        if any(ranks[f] >= K for f in used):
            raise RuntimeError("早期特征帧越界（序号 >= k）：%s" % seq)
        table.append({"seq": seq, "split": split, "n_frames": len(fids),
                      "n_blank_sign_frames": n_blank,
                      "sign_fp_px_total": int(np.sum(blank_sign)),
                      "sign_fp_density": density,
                      "n_blank_truck_frames": len(blank_truck),
                      "truck_fp_px_total": int(np.sum(blank_truck)),
                      "truck_fp_density": float(np.mean(blank_truck)) if blank_truck else 0.0,
                      "first_k_frames": [int(per_frame[f]["frame_no"]) for f in used]})

    tr = [t for t in table if t["split"] == "train"]
    va = [t for t in table if t["split"] == "val"]
    dens_tr = np.array([t["sign_fp_density"] for t in tr], dtype=np.float64)
    thr = float(np.quantile(dens_tr, float(D29["label"]["quartile"]))) if len(dens_tr) else float("nan")
    for t in table:
        t["label"] = int(t["sign_fp_density"] > thr)

    feats, feats_k1, feats_k5, labels, groups = [], [], [], [], []
    for seq, info in seqs.items():
        fids = sorted(info["frames"], key=lambda f: per_frame[f]["frame_no"])
        feats.append(seq_features([per_frame[f] for f in fids[:K]]))
        feats_k1.append(seq_features([per_frame[f] for f in fids[:1]]))
        feats_k5.append(seq_features([per_frame[f] for f in fids[:min(5, K)]]))
        labels.append(int(next(t["label"] for t in table if t["seq"] == seq)))
        groups.append(seq)
    X = np.stack(feats)
    X1 = np.stack(feats_k1)
    X5 = np.stack(feats_k5)
    y = np.asarray(labels, dtype=np.int64)
    names = feature_names()
    if len(names) != X.shape[1]:
        raise RuntimeError("特征名数量 %d 与特征维 %d 不一致" % (len(names), X.shape[1]))

    n_seq = len(groups)
    n_pos = int(y.sum())
    pilot = (n_seq < int(D29["power"]["min_sequences"]) or n_pos < int(D29["power"]["min_positives"]))

    C.write_csv(os.path.join(C.out_path("d29"), "seq_table.csv"), table,
                ["seq", "split", "n_frames", "n_blank_sign_frames", "sign_fp_px_total",
                 "sign_fp_density", "n_blank_truck_frames", "truck_fp_px_total",
                 "truck_fp_density", "label"])
    np.savez_compressed(os.path.join(C.out_path("d29"), "features.npz"),
                        X=X, X1=X1, X5=X5, y=y, groups=np.array(groups),
                        feature_names=np.array(names), k=np.int64(K), k5=np.int64(min(5, K)))
    build = {
        "direction": "29", "stage": "stage0_1_build",
        "k": K, "n_sequences": n_seq, "n_positive": n_pos,
        "threshold": thr, "threshold_source": "train sequences only",
        "threshold_quantile": float(D29["label"]["quartile"]),
        "train_density": {"mean": float(dens_tr.mean()) if len(dens_tr) else None,
                          "p75": thr,
                          "n_train_seq": len(tr), "n_val_seq": len(va),
                          "n_sequences_in_both": n_overlap},
        "pilot_mode": bool(pilot),
        "power_gate": D29["power"],
        "feature_dim": int(X.shape[1]), "feature_names": names,
        "v2b_weight_sha256": wsha,
        "v2b_split_sha256_expected": v4cfg["split"]["sha256"],
        "split_manifest_sha256": C.sha256(C.split_json("dense_fog")),
        "counts": {"frames_forwarded": len(per_frame)},
        "prereg_sha256": prereg_sha,
        "test_access": "forbidden",
        "device": C.device_report(),
    }
    C.jdump(os.path.join(C.out_path("d29"), "build.json"), build)
    C.log("序列=%d（train %d / val %d），正类=%d，阈值密度=%.3f 像素/空白帧，pilot=%s" %
          (n_seq, len(tr), len(va), n_pos, thr, pilot))
    C.log("下一步：python s66b_seqfp_train.py")


if __name__ == "__main__":
    main()
