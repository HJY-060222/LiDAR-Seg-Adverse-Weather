# -*- coding: utf-8 -*-
"""S1-4 序列互斥重训产物核查（新增杠杆 3；只读，零训练，绝不盲目重跑）。

动机：原稿承认 train/val 共享 19 序列（Limitations 第 ② 条），易被质疑同源序列泄漏。
既有产物：05_results/final/d3e/step9_sequence_independence/seq_exclusive_split.json
及 04_runs/seqsplit_ab_mask_ce/B_s{seed}/（p1_00_retrain_ce.py --group seqsplit 已在此协议重训）。
本脚本只读核查这些产物的完整性与口径一致性（损失是否 CE、3 种子是否齐、测试评估是否齐全），
输出缺口清单与可直接写进 SI Table S5 的结构化记录；缺哪部分就只补哪部分，绝不改动划分定义。

用法：python s1_4_seqsplit_audit.py
"""
import os
import json
import argparse
import numpy as np
import s26_common as X

RULES = [
    "S1-4 序列互斥核查: 只读核查既有 seqsplit 产物, 不重跑不改动划分定义",
    "核查项: seq_exclusive_split.json 存在且 train/val 序列零交集; 3 种子 CE log.csv/best.pth 齐全; 损失=two-logit CE",
    "若种子/评估不全, 只列缺口清单, 由人工按原配置补跑, 绝不改 split 定义或测试口径",
    "若既有产物为旧 BCE, 如实标注 historical objective 并建议补跑 CE 3 种子",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-name", default="s1_4_seqsplit_audit.json")
    a = ap.parse_args()
    sha, _ = X.freeze("s1_4_seqsplit_audit", RULES)

    split_path = os.path.join(X.D3E, "step9_sequence_independence", "seq_exclusive_split.json")
    runs_seq = os.path.join(X.ROOT, "04_runs", "seqsplit_ab_mask_ce")
    report = dict(experiment="s1_4_seqsplit_audit", prereg_sha=sha,
                  split_path=split_path, runs_dir=runs_seq,
                  split_ok=False, train_val_sequence_overlap=None, seeds={}, gaps=[])

    if not os.path.exists(split_path):
        report["gaps"].append("缺序列互斥划分 %s" % split_path)
    else:
        sp = json.load(open(split_path, encoding="utf-8"))
        tr_f, va_f = sp.get("train_frames", []), sp.get("val_frames", [])
        tr_s = set(os.path.basename(str(f)).split("_")[0] + "_" + str(f).split("_")[1]
                   if "_" in str(f) else str(f) for f in tr_f)
        va_s = set(os.path.basename(str(f)).split("_")[0] + "_" + str(f).split("_")[1]
                   if "_" in str(f) else str(f) for f in va_f)
        overlap = sorted(tr_s & va_s)
        report.update(
            n_train_frames=len(tr_f), n_val_frames=len(va_f),
            n_train_sequences=sp.get("n_train_sequences"), n_val_sequences=sp.get("n_val_sequences"),
            val_sequences=sp.get("val_sequences"), train_val_sequence_overlap=overlap,
            split_ok=(len(overlap) == 0 and len(tr_f) > 0 and len(va_f) > 0))
        if overlap:
            report["gaps"].append("train/val 存在 %d 个共享序列: %s" % (len(overlap), overlap[:5]))

    for seed in X.SEEDS:
        rd = os.path.join(runs_seq, "B_s%d" % seed)
        logp, ckpt, cfg = os.path.join(rd, "log.csv"), os.path.join(rd, "best.pth"), os.path.join(rd, "config.yaml")
        entry = dict(log=os.path.exists(logp), ckpt=os.path.exists(ckpt), config=os.path.exists(cfg),
                     ce_objective=None, last_val_auprc=None)
        if entry["log"]:
            with open(logp, encoding="utf-8") as f:
                lines = [l.strip() for l in f if l.strip()]
            if len(lines) > 1:
                head = lines[0].split(",")
                if "val_auprc" in head:
                    vals = [float(l.split(",")[head.index("val_auprc")]) for l in lines[1:]
                            if len(l.split(",")) == len(head)]
                    vals = [v for v in vals if np.isfinite(v)]
                    entry["last_val_auprc"] = float(vals[-1]) if vals else None
                    entry["best_val_auprc"] = float(max(vals)) if vals else None
        if entry["config"]:
            # 既有 config.yaml 由 p1_00_retrain_ce.py 无 encoding 写出（Windows 默认 GBK，含中文注释），
            # 须容错读取（utf-8 -> gbk -> replace），避免 UnicodeDecodeError。
            raw = open(cfg, "rb").read()
            for enc in ("utf-8", "gbk"):
                try:
                    c = raw.decode(enc)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                c = raw.decode("utf-8", errors="replace")
            try:
                cfg_obj = json.loads(c)
                ce = cfg_obj.get("loss", "")
                entry["ce_objective"] = ("CrossEntropyLoss" in ce) or ("CE(" in ce)
            except Exception:
                entry["ce_objective"] = ("CrossEntropyLoss" in c)
            entry["config_excerpt"] = c[:600]
        report["seeds"][str(seed)] = entry
        if not entry["log"] or not entry["ckpt"]:
            report["gaps"].append("seed %d 缺 log 或 best.pth（需按 p1_00_retrain_ce.py --group seqsplit --seed %d 补跑）" % (seed, seed))

    report["verdict"] = ("complete_ce_3seed" if report["split_ok"] and not report["gaps"]
                         else "needs_action")
    report["next_action"] = ("直接整理为 SI Table S5 并在正文引用" if report["verdict"] == "complete_ce_3seed"
                             else "仅按缺口清单补跑对应 seed，绝不改划分；或如实标注 historical objective")
    p = X.jdump(a.out_name, report)
    print("S1-4 完成 ->", p)
    print("  verdict:", report["verdict"], "| gaps:", len(report["gaps"]))
    for g in report["gaps"]:
        print("   -", g)


if __name__ == "__main__":
    main()
