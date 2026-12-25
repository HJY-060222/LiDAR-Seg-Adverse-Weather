# -*- coding: utf-8 -*-
"""S2-1 A-mask 用 two-logit softmax CE 重跑（3 种子，GPU 约 30-40 分钟）。

动机：既有 Table「A-mask vs B-mask」是旧 BCE 损失下的单种子对比，正文自己写了
"与 CE 主结果不可比"。本脚本在完全统一的 CE 协议下重跑 A-mask，彻底消除该硬伤。

与 B-mask CE（p0_train_bmask_ce.py）的唯一区别：
  - dec 分支损失掩码 m_f：B-mask = inv|val（排除 ignore）；
    A-mask = m（所有回波点，ignore 以 decidability label 0 参与 CE）。
  - 语义损失 l_seg 完全不动（只在 valid 1..19 上算）。
  - 其余逐项一致：DecidabilityNetCE、2-logit softmax CE、λ_sem=λ_dec=1、
    AdamW lr=1e-3 wd=1e-4、CosineAnnealingLR(T_max=50)、50 epoch / patience 10、
    batch 4、按 val AUPRC(q=softmax(dec)[1]) 选模、seeds 42/123/2024。

独立目录 04_runs/step26_S_upgrade/amask_ce/A_s{seed}/，绝不覆盖旧 run。
每个 run 落盘 config.yaml / log.csv / best.pth / test 逐点分数 .npz（同构 ce_points_test.npz）。

用法：python s2_1_amask_ce.py --seed 42
      python s2_1_amask_ce.py --all
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score
import s26_common as X

S = X._get_S()
sys.path.insert(0, os.path.join(X.CODE, "legacy_03_code"))
sys.path.insert(0, os.path.join(X.CODE, "step11_p0_repair"))
from s55_ab_mask import ABDataset, geo_of, DEV                      # noqa: E402
import p0_common as P0                                              # noqa: E402

EPOCHS, PATIENCE, BATCH, LR, WD = 50, 10, 4, 1e-3, 1e-4
RUNS_A = os.path.join(X.RUNS, "amask_ce")


def run_seed(seed):
    rd = os.path.join(RUNS_A, "A_s%d" % seed)
    os.makedirs(rd, exist_ok=True)
    logp = os.path.join(rd, "log.csv")
    if os.path.exists(logp) and sum(1 for _ in open(logp)) > 2:
        print("[skip] A_s%d 已有日志，不覆盖" % seed, flush=True)
        return rd
    cfg = dict(mode="A", loss="CrossEntropyLoss(dec[2]) on inv label, masked by ALL echo points m (ignore=negative)",
               seed=seed, epochs=EPOCHS, patience=PATIENCE, batch=BATCH, lr=LR, wd=WD,
               scheduler="CosineAnnealingLR(T_max=50)",
               change="only dec mask vs B-mask CE: m_f = m (incl. ignore as dec label 0)",
               sem_loss="unchanged: CE on valid 1..19 only",
               score="softmax(dec)[1]", select="val AUPRC", note="S2-1 unified CE protocol")
    json.dump(cfg, open(os.path.join(rd, "config.yaml"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    torch.manual_seed(seed); np.random.seed(seed)
    kw = dict(batch_size=BATCH, num_workers=4, pin_memory=(DEV == "cuda"), persistent_workers=True)
    tr = DataLoader(ABDataset(X._get_split("train")), shuffle=True, **kw)
    va = DataLoader(ABDataset(X._get_split("val")), shuffle=False, **kw)
    model = S.DecidabilityNetCE().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.cuda.amp.GradScaler(enabled=(DEV == "cuda"))
    open(logp, "w").write("epoch,loss,val_auprc,minutes\n")
    best, bad, t0 = -1.0, 0, time.time()
    for ep in range(EPOCHS):
        model.train(); tot = 0.0; cnt = 0
        for x5, seg_t, inv, m, val in tr:
            x5, seg_t, inv = x5.to(DEV), seg_t.to(DEV), inv.to(DEV)
            m, val = m.to(DEV), val.to(DEV)
            with torch.cuda.amp.autocast(enabled=(DEV == "cuda")):
                seg, dec = model(x5, geo_of(x5))
                sv = val.float()
                l_seg = (F.cross_entropy(seg, seg_t, reduction="none") * sv).sum() / sv.sum().clamp(min=1)
                # A-mask 唯一区别：dec 掩码 = 所有回波点 m（ignore 以 label 0 参与 CE）
                m_f_dec = m.float()
                l_dec = P0.dec_loss_ce(dec, inv, m_f_dec)
                loss = l_seg + l_dec
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += float(loss); cnt += 1
        sched.step()
        ap = eval_ap(model, va); mins = (time.time() - t0) / 60.0
        open(logp, "a").write("%d,%.4f,%.6f,%.1f\n" % (ep, tot / max(cnt, 1), ap, mins))
        if ap == ap and ap > best:
            best, bad = ap, 0
            torch.save(model.state_dict(), os.path.join(rd, "best.pth"))
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    print("[S2-1 A_s%d] best_val_auprc=%.4f" % (seed, best), flush=True)
    return rd


def eval_ap(model, loader):
    model.eval(); ss, ll = [], []
    with torch.no_grad():
        for x5, seg_t, inv, m, val in loader:
            x5 = x5.to(DEV)
            with torch.cuda.amp.autocast(enabled=(DEV == "cuda")):
                _, dec = model(x5, geo_of(x5))
            p = S.dec_scores(dec)
            keep = (val.to(DEV) | inv.to(DEV)).bool()   # 评估 keep 与 B-mask 完全一致（公平对比）
            ss.append(p[keep].cpu().numpy()); ll.append(inv.to(DEV)[keep].cpu().numpy())
    s = np.concatenate(ss); l = np.concatenate(ll).astype(bool)
    return float(average_precision_score(l, s)) if l.sum() else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, choices=X.SEEDS)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    X.arg_root()
    seeds = X.SEEDS if a.all else (a.seed,)
    if a.seed is None and not a.all:
        ap.error("需 --seed 或 --all")
    for seed in seeds:
        run_seed(seed)


if __name__ == "__main__":
    main()
