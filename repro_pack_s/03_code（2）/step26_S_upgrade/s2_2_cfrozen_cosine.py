# -*- coding: utf-8 -*-
"""S2-2 LiteUNet C-frozen 补统一 cosine scheduler（3 种子，GPU 约 15-20 分钟）。

动机：既有 C-frozen（04_runs/frozen_head_ce）训练时没有 cosine scheduler，而 B-mask 与
S-semantic-only 都有，给审稿人现成攻击点"C-frozen 的 AUPRC 低会不会只是没开 cosine"。
本脚本在完全一致的协议下给 C-frozen 补上 CosineAnnealingLR(T_max=50)，消除该混淆。

协议（与 B-mask CE 逐项对齐，唯一变化=补 cosine）：
  - 冻结 SemanticOnly 骨干（04_runs/semantic_only/s{seed}/best.pth）与语义头全部参数；
  - 只训 1,602 参数 FrozenDecHead（22->64->2, 1x1），CE(dec, inv) masked by valid|invalid；
  - AdamW lr=1e-3 wd=1e-4、CosineAnnealingLR(T_max=50)、50ep/patience10/batch4、
    按 val AUPRC(q=softmax(dec)[1]) 选模、seeds 42/123/2024。
  - 语义 logits 逐点一致断言：冻结骨干的语义 argmax 与独立加载的 semantic-only 参考
    在同一 val 帧集上逐点 max diff == 0（证明冻结头不伤语义输出）。

独立目录 04_runs/step26_S_upgrade/cfrozen_cosine/s{seed}/，不覆盖旧 run。
用法：python s2_2_cfrozen_cosine.py --all  或  --seed 42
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
from s55_ab_mask import ABDataset, geo_of, DEV                      # noqa: E402

EPOCHS, PATIENCE, BATCH, LR, WD = 50, 10, 4, 1e-3, 1e-4
RUNS_C = os.path.join(X.RUNS, "cfrozen_cosine")


def _load_backbone(seed, dev):
    from d3e_s1_semantic_only import SemanticOnly
    m = SemanticOnly().to(dev)
    p = os.path.join(S.RUNS_SEM, "s%d" % seed, "best.pth")
    if not os.path.exists(p):
        raise FileNotFoundError("缺语义单模型 backbone %s" % p)
    m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
    m.eval()
    for q in m.parameters():
        q.requires_grad_(False)
    return m


def _geo(x5):
    r = torch.expm1(x5[:, 0].float() * np.log(81.0)).clamp(min=0.0)
    dens = F.avg_pool2d((x5[:, 3:4] > 0).float(), 3, 1, 1)
    return torch.cat([r.unsqueeze(1), dens], 1)


def assert_semantic_identical(seed, bb, frames, dev):
    """冻结骨干的语义 logits 与独立加载的 semantic-only 参考逐点一致。"""
    ref = _load_backbone(seed, dev)
    ds = ABDataset(frames[:4])
    loader = DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=0)
    diffs = []
    with torch.no_grad():
        for x5, *_ in loader:
            x5 = x5.to(dev)
            a, _ = bb.seg(x5)
            b, _ = ref.seg(x5)
            diffs.append(float((a.float() - b.float()).abs().max().item()))
    md = max(diffs) if diffs else 0.0
    assert md == 0.0, "语义 logits 逐点不一致: max diff = %g" % md
    return md


def run_seed(seed):
    rd = os.path.join(RUNS_C, "s%d" % seed)
    os.makedirs(rd, exist_ok=True)
    logp = os.path.join(rd, "log.csv")
    if os.path.exists(logp) and sum(1 for _ in open(logp)) > 2:
        print("[skip] cfrozen_cosine s%d 已有日志，不覆盖" % seed, flush=True)
        return rd
    cfg = dict(mode="C", seed=seed, epochs=EPOCHS, patience=PATIENCE, batch=BATCH, lr=LR, wd=WD,
               scheduler="CosineAnnealingLR(T_max=50)  # S2-2 唯一新增",
               backbone=os.path.join(S.RUNS_SEM, "s%d" % seed), head_params=1602,
               loss="CrossEntropyLoss(dec[2]) on invalid, masked by valid|invalid",
               score="softmax(dec)[1]", select="val AUPRC",
               note="与 B-mask CE 唯一区别=冻结语义骨干+只训 head; 补 cosine 消除 scheduler 混淆")
    json.dump(cfg, open(os.path.join(rd, "config.yaml"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bb = _load_backbone(seed, dev)
    snow = json.load(open(os.path.join(X.SPLITS, "snow_split.json"), encoding="utf-8"))
    tr_f, va_f = [str(x) for x in snow["train"]], [str(x) for x in snow["val"]]
    md = assert_semantic_identical(seed, bb, va_f, dev)
    head = S.FrozenDecHead().to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)   # S2-2 唯一新增
    kw = dict(batch_size=BATCH, num_workers=4, pin_memory=(dev.type == "cuda"), persistent_workers=True)
    tr = DataLoader(ABDataset(tr_f), shuffle=True, **kw)
    va = DataLoader(ABDataset(va_f), shuffle=False, **kw)
    open(logp, "w").write("epoch,loss,val_auprc,minutes\n")
    best, bad, t0 = -1.0, 0, time.time()
    for ep in range(EPOCHS):
        head.train(); tot = 0.0; n = 0
        for x5, seg_t, inv, m, val in tr:
            x5, inv, val = x5.to(dev), inv.to(dev), val.to(dev)
            with torch.no_grad():
                seg, _ = bb.seg(x5)
            dec = head(seg.float(), _geo(x5))
            mf = (inv + val).clamp(0, 1).float()
            loss = (F.cross_entropy(dec, inv.long(), reduction="none") * mf).sum() / mf.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss); n += 1
        sched.step()
        head.eval(); ss, ll = [], []
        with torch.no_grad():
            for x5, seg_t, inv, m, val in va:
                x5 = x5.to(dev)
                seg, _ = bb.seg(x5)
                dec = head(seg.float(), _geo(x5))
                p = torch.softmax(dec.float(), 1)[:, 1]
                keep = (val.to(dev) | inv.to(dev)).bool()
                ss.append(p[keep].cpu().numpy()); ll.append(inv.to(dev)[keep].cpu().numpy())
        s = np.concatenate(ss); l = np.concatenate(ll).astype(bool)
        ap = float(average_precision_score(l, s)) if l.sum() else float("nan")
        mins = (time.time() - t0) / 60.0
        open(logp, "a").write("%d,%.4f,%.6f,%.1f\n" % (ep, tot / max(n, 1), ap, mins))
        if ap == ap and ap > best:
            best, bad = ap, 0
            torch.save(head.state_dict(), os.path.join(rd, "head.pth"))
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    json.dump(dict(seed=seed, best_val_auprc=best, semantic_logits_max_diff=md),
              open(os.path.join(rd, "summary.json"), "w", encoding="utf-8"), indent=1)
    print("[S2-2 cfrozen_cosine s%d] best_val_auprc=%.4f | sem_max_diff=%g" % (seed, best, md), flush=True)
    return rd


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
