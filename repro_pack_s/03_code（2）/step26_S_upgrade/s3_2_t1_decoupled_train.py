# -*- coding: utf-8 -*-
"""S3-2 T1 冻结解耦头训练（S 级主推荐系统，3 种子，GPU 挂机为主）。

T1 = new_Spre（ResASPPNet width48, KITTI 预训练 + snow 微调语义主干
04_runs/l1_backbone/S_pre_s{seed}/best.pth）完全冻结语义主干与语义头，
在其 seg logits 之上独立训练一个 decidability head（与既有 DecidabilityNet.dec
逐层相同：cat(20 seg logits, 2 geo) -> Conv22-64-2 1x1），不反向传播进语义主干。

协议（与 S2/B-mask CE 逐项对齐，统一 cosine）：
  - 只训 head 参数（1,602）；CE(dec, inv) masked by valid|invalid；
  - AdamW lr=1e-3 wd=1e-4、CosineAnnealingLR(T_max=50)、50ep/patience10/batch4、
    按 val AUPRC(q=softmax(dec)[1]) 选模、seeds 42/123/2024。
  - 语义不变性断言：T1 的语义预测与 T2(new_Spre) 逐点 max diff == 0.0
    （由 s3_3_t2t3_export.py 在导出时强断言，本脚本冻结骨干即为此保证）。

独立目录 04_runs/step26_S_upgrade/T1_s{seed}/（best.pth 仅含 head 权重，
另存 head_config.json 记录 backbone 路径与 SHA-256），不覆盖 any 既有 run。

用法：python s3_2_t1_decoupled_train.py --all  或  --seed 42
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
sys.path.insert(0, os.path.join(X.CODE, "step22_l1_backbone"))
from l1_model import StrongSemanticOnly                          # noqa: E402
from l1_data import L1Dataset                                     # noqa: E402
import l1_common as L                                             # noqa: E402

EPOCHS, PATIENCE, BATCH, LR, WD, WIDTH = 50, 10, 4, 1e-3, 1e-4, 48
RUNS_T1 = os.path.join(X.RUNS, "T1_decoupled")


def geometric(x5):
    """与 l1_common.geo_of / p0_common._geo 完全一致的两通道几何特征。"""
    r = torch.expm1(x5[:, 0].float() * np.log(81.0)).clamp(min=0.0)
    dens = F.avg_pool2d((x5[:, 3:4] > 0).float(), 3, 1, 1)
    return torch.cat([r.unsqueeze(1), dens], 1)


def load_frozen_backbone(seed, dev):
    p = os.path.join(X.L1_RUNS, "S_pre_s%d" % seed, "best.pth")
    if not os.path.exists(p):
        raise FileNotFoundError("缺 new_Spre 主干 %s；请先跑 step22_l1_backbone 的 S_pre 微调" % p)
    m = StrongSemanticOnly(width=WIDTH).to(dev)
    try:
        sd = torch.load(p, map_location=dev, weights_only=True)
    except TypeError:
        sd = torch.load(p, map_location=dev)
    m.load_state_dict(sd, strict=True)
    m.eval()
    for q in m.parameters():
        q.requires_grad_(False)
    return m, p, X.sha256_file(p)


def seg_logits(backbone, x5, dev, amp_dtype):
    x5c = L.to_channels_last(x5, dev)
    with torch.no_grad():
        with torch.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
            return backbone(x5c, None).float()


def run_seed(seed):
    rd = os.path.join(RUNS_T1, "T1_s%d" % seed)
    os.makedirs(rd, exist_ok=True)
    logp = os.path.join(rd, "log.csv")
    if os.path.exists(logp) and sum(1 for _ in open(logp)) > 2:
        print("[skip] T1_s%d 已有日志，不覆盖" % seed, flush=True)
        return rd
    dev, amp_dtype, use_scaler, info = L.configure_gpu(prefer_bf16=True)
    bb, bb_path, bb_sha = load_frozen_backbone(seed, dev)
    head = S.FrozenDecHead().to(dev)
    n_head = int(sum(p.numel() for p in head.parameters()))
    n_backbone = int(sum(p.numel() for p in bb.parameters()))
    cfg = dict(seed=seed, head="FrozenDecHead(22->64->2, 1x1)", head_params=n_head,
               backbone="new_Spre StrongSemanticOnly(width48)", backbone_params=n_backbone,
               backbone_ckpt=bb_path, backbone_sha256=bb_sha,
               param_ratio=float(n_head / max(n_backbone + n_head, 1)),
               epochs=EPOCHS, patience=PATIENCE, batch=BATCH, lr=LR, wd=WD,
               scheduler="CosineAnnealingLR(T_max=50)",
               loss="CrossEntropyLoss(dec[2]) on invalid, masked by valid|invalid",
               score="softmax(dec)[1]", select="val AUPRC", gpu=info,
               note="S3-2 T1: 冻结语义主干只训 dec head; 语义 logits 逐点不变")
    json.dump(cfg, open(os.path.join(rd, "config.yaml"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    snow = json.load(open(os.path.join(X.SPLITS, "snow_split.json"), encoding="utf-8"))
    tr_f, va_f = [str(x) for x in snow["train"]], [str(x) for x in snow["val"]]
    kw = L.loader_kwargs(dev, BATCH, workers=4)
    tr = DataLoader(L1Dataset(tr_f), shuffle=True, **kw)
    va = DataLoader(L1Dataset(va_f), shuffle=False, **kw)
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    open(logp, "w").write("epoch,loss,val_auprc,minutes\n")
    best, bad, t0 = -1.0, 0, time.time()
    for ep in range(EPOCHS):
        head.train(); tot = 0.0; n = 0
        for x5, seg_t, inv, m, val in tr:
            x5, inv, val = x5.to(dev), inv.to(dev), val.to(dev)
            seg = seg_logits(bb, x5, dev, amp_dtype)
            geo = geometric(x5)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
                dec = head(seg, geo)
            mf = (inv + val).clamp(0, 1).float()
            loss = (F.cross_entropy(dec.float(), inv.long(), reduction="none") * mf).sum() / mf.sum().clamp(min=1)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += float(loss); n += 1
        sched.step()
        head.eval(); ss, ll = [], []
        with torch.no_grad():
            for x5, seg_t, inv, m, val in va:
                x5 = x5.to(dev)
                seg = seg_logits(bb, x5, dev, amp_dtype)
                dec = head(seg, geometric(x5))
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
    json.dump(dict(seed=seed, best_val_auprc=best, head_params=n_head, param_ratio=cfg["param_ratio"]),
              open(os.path.join(rd, "summary.json"), "w", encoding="utf-8"), indent=1)
    print("[S3-2 T1_s%d] best_val_auprc=%.4f | head_params=%d (%.4f%%)"
          % (seed, best, n_head, 100 * cfg["param_ratio"]), flush=True)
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
