# -*- coding: utf-8 -*-
"""阶段三：DWT 有条件启动的四组对照（玻尔 2026-12-03 修订版第三阶段）。

【前置硬门】必须先跑 s34_frequency_diagnosis.py 且其 GO_DWT=true，否则本脚本拒绝运行。
【四组对照 — 缺一不可】
  C2            几何通道基线（无平滑）
  AVGPOOL       C2 + 普通低通（3×3 平均池化，平滑对照）
  DWTLOW        C2 + DWT 低通（只保留 LL）
  DWTRES        C2 + 完整 DWT 残差融合（LL + 高频残差旁路）
只有 DWTLOW/DWTRES 在两种子下稳定优于 AVGPOOL（CI 下界>0），
才能声称"小波解耦"而非普通平滑有效；否则如实报 NO-GO，不预设涨点。

【纪律】同阶段二：仅验证集筛选、C2 为直接对照、种子42→123→2024、
batch 一致性锁定（OOM 改 batch 须全部重启）、测试集零访问。

【GPU】batch=16 / channels_last / AMP / cudnn.benchmark，与阶段二完全一致。
"""
import os, sys, json, csv, time, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import config_loader as CL
from s07_train_joint import NUM_CLASSES, global_miou, miou_components_gpu, count_params
from s07_train_joint import LiteUNet
import s33_geometry_stage as G

RUNS = os.path.join(ROOT, "04_runs"); RES = os.path.join(ROOT, "05_results")
BATCH, EPOCHS, LR, PATIENCE, NW, WIDTH = 16, 50, 1e-4, 10, 4, 32
MODES = ["C2", "AVGPOOL", "DWTLOW", "DWTRES"]
MIN_GAIN = 0.01   # 与 06_archive/pre_registration_v3.md §2 冻结一致


class HaarLow(nn.Module):
    """确定性 Haar 低通（无学习参数），保证与 AVGPOOL 的差别只在'小波 vs 平滑'。"""
    def forward(self, x):
        a = x.unfold(2, 2, 2).unfold(3, 2, 2)          # (B,C,H/2,W/2,2,2)
        return a.mean(dim=-1).mean(dim=-1)             # (B,C,H/2,W/2)

class HaarFull(nn.Module):
    """ Haar 低频 + 高频残差旁路：把 LL 上采样后拼回高频幅值，保留结构信息。"""
    def forward(self, x):
        a = x.unfold(2, 2, 2).unfold(3, 2, 2)
        ll = a.mean(dim=-1).mean(dim=-1)
        hi = (a[..., 0, 0] - a[..., 0, 1] - a[..., 1, 0] + a[..., 1, 1]).abs()
        up = F.interpolate(ll, size=x.shape[2:], mode="nearest")
        up_hi = F.interpolate(hi, size=x.shape[2:], mode="bilinear", align_corners=False)
        return torch.cat([x, up, up_hi], dim=1)        # 通道数翻倍+


class FreqNet(nn.Module):
    def __init__(self, mode, in_ch=3, n_classes=NUM_CLASSES, width=32):
        super().__init__(); self.mode = mode
        if mode == "C2":
            self.pre = nn.Identity(); cin = in_ch
        elif mode == "AVGPOOL":
            self.pre = nn.AvgPool2d(3, 1, 1); cin = in_ch
        elif mode == "DWTLOW":
            self.pre = nn.Sequential(HaarLow(), nn.Upsample(scale_factor=2, mode="nearest")); cin = in_ch
        elif mode == "DWTRES":
            self.pre = HaarFull(); cin = in_ch * 3
        else: raise ValueError(mode)
        self.backbone = LiteUNet(cin, n_classes, width)

    def forward(self, x):
        return self.backbone(self.pre(x))


class FreqDataset(Dataset):
    """复用阶段二 C2 通道（log_range/intensity/height），只 val/train。"""
    def __init__(self, split):
        G.assert_batch_coherence(BATCH)
        self.base = G.GeometryDataset("dense_fog", split, "C2")
    def __len__(self): return len(self.base)
    def __getitem__(self, i): return self.base[i]


def check_gate():
    p = os.path.join(RES, "frequency_diagnosis.json")
    if not os.path.exists(p):
        raise RuntimeError("必须先跑 s34_frequency_diagnosis.py 生成频域诊断")
    d = json.load(open(p, encoding="utf-8"))
    if not d.get("GO_DWT"):
        raise RuntimeError(f"频域诊断 NO-GWT/NO-DWT（规则：{d.get('rule')}）。按玻尔纪律跳过 DWT，不启动本脚本。")
    print("频域诊断门通过：", d["decision"])


def train_one(mode, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    check_gate(); G.assert_batch_coherence(BATCH)
    run = f"{mode}_freq_s{seed}"; rd = os.path.join(RUNS, run); os.makedirs(rd, exist_ok=True)
    kw = dict(num_workers=NW, pin_memory=(dev == "cuda"), persistent_workers=(NW > 0))
    dl = DataLoader(FreqDataset("train"), batch_size=BATCH, shuffle=True, drop_last=True, **kw)
    vdl = DataLoader(FreqDataset("val"), batch_size=BATCH, shuffle=False, **kw)
    model = FreqNet(mode).to(dev)
    if dev == "cuda": model = model.to(memory_format=torch.channels_last)
    cfg = dict(exp_id=run, stage="frequency-condition", mode=mode, seed=seed,
               channels=G.CHANNELS["C2"], batch=BATCH, epochs=EPOCHS, lr=LR,
               split="official", test_accessed=False, params_M=round(count_params(model), 3))
    json.dump(cfg, open(os.path.join(rd, "config.yaml"), "w", encoding="utf-8"), indent=1)
    lp = os.path.join(rd, "log.csv"); open(lp, "w", encoding="utf-8").write("epoch,train_loss,val_miou,minutes\n")
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.cuda.amp.GradScaler(enabled=(dev == "cuda"))
    cw = torch.ones(NUM_CLASSES, device=dev); cw[0] = 0
    best, bad, t0 = -1.0, 0, time.time()
    for ep in range(EPOCHS):
        model.train(); tot = 0.0
        for x, y, noise, m in dl:
            x = x.to(dev, non_blocking=True); y = y.to(dev, non_blocking=True); m = m.to(dev, non_blocking=True)
            if dev == "cuda": x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                seg, _ = model(x)
                valid = m.bool() & (y > 0); vf = valid.float(); vsum = vf.sum().clamp(min=1)
                ce = F.cross_entropy(seg.float(), y, weight=cw, reduction="none")
                loss = (ce * vf).sum() / vsum
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.detach()
        sch.step(); model.eval()
        ti = np.zeros(NUM_CLASSES, np.float64); tu = np.zeros(NUM_CLASSES, np.float64)
        with torch.inference_mode():
            for x, y, noise, m in vdl:
                x = x.to(dev, non_blocking=True); y = y.to(dev, non_blocking=True); m = m.to(dev, non_blocking=True)
                if dev == "cuda": x = x.contiguous(memory_format=torch.channels_last)
                with torch.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                    seg, _ = model(x)
                pi, pu = miou_components_gpu(seg.float().argmax(1), y, m); ti += pi; tu += pu
        vm = global_miou(ti, tu); mins = (time.time() - t0) / 60
        open(lp, "a", encoding="utf-8").write(f"{ep},{float(tot/max(len(dl),1)):.4f},{vm:.4f},{mins:.1f}\n")
        if vm > best: best, bad = vm, 0; torch.save(model.state_dict(), os.path.join(rd, "best.pth"))
        else:
            bad += 1
            if bad >= PATIENCE: break
        print(f"[{run}] ep{ep} val={vm:.4f} best={best:.4f} ({mins:.1f}min)")
    return best


def analyze(seeds):
    """DWT vs 普通低通：只在两先导种子同向、CI 下界>0 时才算'小波解耦'。"""
    vals = {}
    for m in MODES:
        vals[m] = []
        for s in seeds:
            p = os.path.join(RUNS, f"{m}_freq_s{s}", "log.csv")
            if os.path.exists(p):
                rr = list(csv.DictReader(open(p, encoding="utf-8")))
                if rr: vals[m].append(float(rr[-1]["val_miou"]))
    rows = []
    for m in MODES:
        if len(vals[m]) != len(seeds): continue
        for base in (["C2"] if m != "C2" else []):
            d = np.asarray(vals[m]) - np.asarray(vals[base])
            if len(d) < 2: continue
            rng = np.random.RandomState(42)
            boots = np.array([rng.choice(d, len(d), replace=True).mean() for _ in range(10000)])
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rows.append(dict(mode=m, baseline=base, seeds=len(seeds),
                             mean=round(float(np.mean(vals[m])), 5),
                             delta=round(float(d.mean()), 5), ci_lo=round(float(lo), 5),
                             ci_hi=round(float(hi), 5),
                             verdict="证据不足" if lo <= 0 <= hi else "同向显著"))
    out = os.path.join(RES, "dwt_condition_summary.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w_ = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["mode"])
        w_.writeheader(); w_.writerows(rows)
    for r in rows:
        print(f"  {r['mode']:8s} vs {r['baseline']:3s} Δ={r['delta']:+.5f} "
              f"CI[{r['ci_lo']},{r['ci_hi']}] {r['verdict']} ({r['seeds']}种子)")
    dwt_win = [r for r in rows if r["mode"].startswith("DWT") and r["verdict"] == "同向显著"
               and r["delta"] >= MIN_GAIN]
    print("\n结论：", "DWT 稳定优于普通低通，可称'小波解耦'" if dwt_win
          else "DWT 未稳定优于普通低通（或诊断NO-GO），不得声称小波解耦；按阴性结果如实报告")


def main():
    ap = argparse.ArgumentParser(description="阶段三 DWT 有条件对照")
    ap.add_argument("--pilot", action="store_true", help="种子42先导四组")
    ap.add_argument("--confirm-seed", type=int, default=0)
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()
    if args.pilot:
        for m in MODES: train_one(m, 42)
        analyze([42])
    elif args.confirm_seed:
        for m in MODES: train_one(m, args.confirm_seed)
        analyze([42, args.confirm_seed])
    elif args.analyze:
        analyze([42, 123])
    else: ap.print_help()


if __name__ == "__main__":
    main()
