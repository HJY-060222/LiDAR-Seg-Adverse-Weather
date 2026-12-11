# -*- coding: utf-8 -*-
"""方向二十八 阶段0（标签审计与停止门槛）：s65a_wads_label_audit.py

只做两件事：
  1) 确认 WADS 的 accumulated_snow(111) 标注存在性、逐序列点/帧支持；
  2) 强制执行落雪(110)与积雪(111)分离：落雪点既不进积雪监督、也不进负样本。
预注册停止门槛：积雪标注不足 10 个序列或不足 30 万点 -> 直接停止并记录。

红线：只统计 train/val 帧；每序列的 test 帧永不打开。
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C           # noqa: E402

D28 = C.CFG["d28"]
ACC = int(D28["label_ids"]["accumulated_snow"])
FALL = int(D28["label_ids"]["falling_snow"])


def wads_sequences():
    root = os.path.join(C.exp_root(), "01_data", "WADS")
    seqs = [d for d in sorted(os.listdir(root)) if d.isdigit()]
    return [s for s in seqs if os.path.exists(os.path.join(C.exp_root(), "02_processed", "splits",
                                                            "wads_%s_split.json" % s))]


def main():
    ap = argparse.ArgumentParser(description="方向二十八 阶段0：WADS 积雪标签审计")
    ap.add_argument("--root", default=None)
    ap.add_argument("--quick", action="store_true", help="只扫前 3 帧/序列（冒烟）")
    args = ap.parse_args()
    C.exp_root(args.root)
    C.stage_banner("方向二十八 阶段0：WADS 积雪覆盖标签审计")

    prereg, prereg_sha = C.freeze_prereg("v28", [
        "# 预注册：方向二十八 WADS 积雪覆盖表面分割",
        "",
        "假设：积雪覆盖表面在 range/intensity/局部几何上可分，LOSO 下 IoU 显著超过启发式基线。",
        "标签：accumulated_snow=111 为正；falling_snow=110 既不进正样本也不进负样本；unlabeled=0 不进损失。",
        "停止门槛：积雪标注 < %d 个序列或 < %d 点时直接停止，不扩类、不换口径。"
        % (D28["stop_gate"]["min_sequences"], D28["stop_gate"]["min_points"]),
        "唯一主终点：LOSO 积雪 IoU（序列块 bootstrap 10000 次，ddof=1）；辅助 F2 与 PR-AUC 必须与自然正例率同报。",
        "Go：LOSO 均值 IoU 相对最优基线配对提升 >= %.2f 且 95%% CI 下界>0。"
        % D28["gates"]["iou_gain"],
        "训练预算：每序列等间隔抽样 %d 帧（非按难度挑选），epochs=%d，种子 42/123/2024。"
        % (D28["train"]["frames_per_seq"], D28["train"]["epochs"]),
        "阴性：不显著即如实记录，不扩类、不换口径。红线：只读 train/val。",
    ])

    seqs = wads_sequences()
    C.log("WADS 序列：%s" % ",".join(seqs))
    per_seq = []
    for seq in seqs:
        weather = "wads_%s" % seq
        frames = sorted(set(C.frame_ids(weather, "train", allow_empty=True))
                        | set(C.frame_ids(weather, "val", allow_empty=True)))
        if not frames:
            C.log("  seq %-3s 无 train/val 帧（只有 test），跳过（不读 test）" % seq)
            per_seq.append({"seq": seq, "frames": 0, "frames_with_snow": 0, "points": 0,
                            "acc_snow_points": 0, "falling_snow_points": 0,
                            "unlabeled_points": 0, "acc_rate": None})
            continue
        if args.quick:
            frames = frames[:3]
        n_pts = n_acc = n_fall = n_unlab = 0
        n_frames_acc = 0
        for fid in frames:
            lab = C.raw_labels(weather, fid)
            n_pts += len(lab)
            a = int((lab == ACC).sum())
            n_acc += a
            n_fall += int((lab == FALL).sum())
            n_unlab += int((lab == 0).sum())
            if a > 0:
                n_frames_acc += 1
        per_seq.append({"seq": seq, "frames": len(frames), "frames_with_snow": n_frames_acc,
                        "points": n_pts, "acc_snow_points": n_acc, "falling_snow_points": n_fall,
                        "unlabeled_points": n_unlab,
                        "acc_rate": (n_acc / n_pts) if n_pts else None})
        C.log("  seq %-3s frames=%3d snow_frames=%3d acc=%8d falling=%7d total=%9d (acc %.5f)" %
              (seq, len(frames), n_frames_acc, n_acc, n_fall, n_pts,
               (n_acc / n_pts) if n_pts else 0.0))

    # 投影侧一致性抽检：npz 里的 111 像素数必须 <= 原始 111 点数（winner-point 只可能更少）
    checks = []
    for seq in seqs[:3]:
        weather = "wads_%s" % seq
        frames = sorted(set(C.frame_ids(weather, "train", allow_empty=True))
                        | set(C.frame_ids(weather, "val", allow_empty=True)))[:3]
        for fid in frames:
            lab = C.raw_labels(weather, fid)
            rv = C.read_rv(weather, fid)
            n_raw = int((lab == ACC).sum())
            n_px = int(((rv["label"] == ACC) & rv["mask"]).sum())
            ok = n_px <= n_raw
            checks.append({"seq": seq, "frame_id": fid, "raw_acc": n_raw, "npz_acc_px": n_px, "ok": ok})
            if not ok:
                raise RuntimeError("投影侧积雪像素多于原始点：%s/%s（%d > %d）" % (weather, fid, n_px, n_raw))

    n_seq_acc = sum(1 for r in per_seq if r["acc_snow_points"] > 0)
    total_acc = sum(r["acc_snow_points"] for r in per_seq)
    total_points = sum(r["points"] for r in per_seq)
    stop = (n_seq_acc < int(D28["stop_gate"]["min_sequences"]) or
            total_acc < int(D28["stop_gate"]["min_points"]))

    audit = {
        "direction": "28", "stage": "stage0_label_audit",
        "label_ids": D28["label_ids"],
        "sequences": seqs, "per_sequence": per_seq,
        "n_sequences_with_snow": n_seq_acc, "total_acc_snow_points": total_acc,
        "total_points": total_points,
        "natural_positive_rate": (total_acc / total_points) if total_points else None,
        "stop_gate": D28["stop_gate"], "stopped": bool(stop),
        "projection_checks": checks, "projection_checks_all_ok": all(c["ok"] for c in checks),
        "prereg_sha256": prereg_sha,
        "test_access": "forbidden",
    }
    C.jdump(C.out_path("d28", "label_audit.json"), audit)
    C.write_csv(C.out_path("d28", "per_sequence.csv"), per_seq,
                ["seq", "frames", "frames_with_snow", "points", "acc_snow_points",
                 "falling_snow_points", "unlabeled_points", "acc_rate"])
    C.jdump(C.out_path("d28", "decision.json"),
            {"direction": "28", "stage": "stage0",
             "status": "STOP" if stop else "CONTINUE",
             "reason": ("积雪标注不足门槛：序列 %d (<%d) 或点数 %d (<%d)" %
                        (n_seq_acc, D28["stop_gate"]["min_sequences"], total_acc,
                         D28["stop_gate"]["min_points"])) if stop else "门槛通过，可进入阶段1/2",
             "test_access": "forbidden"})
    C.log("结论：序列=%d 积雪点=%d (自然正例率 %.5f) -> %s" %
          (n_seq_acc, total_acc, (total_acc / total_points) if total_points else 0.0,
           "STOP" if stop else "CONTINUE"))
    if stop:
        return
    C.log("下一步：python s65b_snowcover_train.py")


if __name__ == "__main__":
    main()
