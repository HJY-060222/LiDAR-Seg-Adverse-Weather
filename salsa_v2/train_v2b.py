# -*- coding: utf-8 -*-
"""V2b 独立训练入口：CE + 0.5*L_lovasz，Seed42 单臂验证。

严格按 GPT《V2b Lovász Seed42 验证》指令：
- 复用 seed42 已归档 init_full_s42_v2.pth（校验 SHA256），严禁重新初始化或加载 best；
- 网络/输入/调度/选模全部冻结，与 full_v2 严格对齐；唯一新增变量是 L_lovasz；
- 输出隔离到 --out-dir（默认 outputs/v2b_seed42），严禁覆盖 seed42_v2/；
- 训练 CSV 记录指令 1.3 要求的全部列。
"""
import os
import sys
import csv
import time
import json
import argparse
import hashlib

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
RAW = os.environ.get("STF_RAW_ROOT", os.path.join(ROOT, "01_data", "SemanticSTF"))

from models.salsa_full import SalsaNextLite
from data import ShapeRangeViewDataset, collate_shape
from train import epoch_batches, iter_batches, build_dataset, build_loader, confusion_from_logits, global_miou, frame_miou
from lovasz import lovasz_softmax_present

# 三种子初始化权重与双哈希常量（GPT 指令 0.1.1，已与磁盘实测逐位核对 2026-12-08）
# init_file_sha256  = init 文件字节 SHA256
# shared_init_sha256 = 权重张量 SHA256（train_v2.py 逐字口径）
SEED_SHA = {
    42:   dict(file="0984255e7fd71cd86118806fa46dfd92694d2f3716d686a84702a4076fa64419",
               tensor="7037cdfa8bf3c6c55fe5a7adfad71f6557d605c28390854294feafc401a00cbb"),
    123:  dict(file="bbb56e49f97a09a2de756a4d79eb2d2b1822bb6f5bc0d44458672710b65e7470",
               tensor="d53b0722a5386ff8056dda1ca10f5556cbcb0e177ce1fa450a0c6663249042cd"),
    2024: dict(file="84ba2ae83603ee10d169386caa0a056128823c6dc6dba9d45cc274bc19e8eaa0",
               tensor="757c053180fde48016b1da70262cc4f88f6cadeff9375007f23a3e1f3ef327fc"),
}
VALID_SEEDS = tuple(SEED_SHA.keys())


def init_path_for(seed):
    return os.path.join(OUT, f"seed{seed}_v2", f"init_full_s{seed}_v2.pth")


def out_dir_for(seed):
    return os.path.join(OUT, f"v2b_seed{seed}")

CSV_HEADER = ["epoch", "ce", "l_lovasz", "lam_lovasz", "train_loss", "val_global_miou",
              "val_frame_miou", "peak_alloc_MiB", "peak_reserved_MiB", "minutes"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_sha(sd):
    """与 train_v2.py:71-73 逐字一致的逐张量哈希口径（b'|' 分隔、key 后 b':'）。"""
    blob = b"|".join(
        k.encode() + b":" + v.detach().cpu().numpy().tobytes()
        for k, v in sorted(sd.items()) if hasattr(v, "detach")
    )
    return hashlib.sha256(blob).hexdigest()


def train_one_lovasz_arm(seed, weather, batch, epochs, patience, lr, wd, out_dir, device, lam_lovasz, log_every=1):
    if seed not in VALID_SEEDS:
        raise ValueError(f"[ABORT] unsupported seed {seed}; expected {VALID_SEEDS}")
    # 输出目录必须含 seed{S}，严禁写进 v2b_seed42/ 或其他种子目录
    tag = f"seed{seed}"
    if tag not in os.path.basename(os.path.normpath(out_dir)):
        raise ValueError(f"[ABORT] out_dir must contain '{tag}': {out_dir}")
    # 防覆盖：已有 best/summary/csv 的产物目录直接拒绝（红线：seed42_v2/v2b_seed42 只读）
    exist = [os.path.join(out_dir, f) for f in (
        f"best_full_lovasz_v2b_s{seed}.pth", f"fit_lovasz_summary_s{seed}_v2b.json",
        f"train_full_lovasz_v2b_s{seed}.csv")]
    if any(os.path.isfile(p) for p in exist):
        raise FileExistsError(f"[ABORT] existing V2b outputs for seed {seed} would be overwritten: {exist}")
    os.makedirs(out_dir, exist_ok=True)
    INIT_FILE = init_path_for(seed)
    expect = SEED_SHA[seed]
    if not os.path.isfile(INIT_FILE):
        raise FileNotFoundError(INIT_FILE)
    init_sha = sha256(INIT_FILE)
    if init_sha != expect["file"]:
        raise RuntimeError(f"[ABORT] init file SHA mismatch: {init_sha} != {expect['file']}")
    sd_init = torch.load(INIT_FILE, map_location="cpu", weights_only=True)
    shared_sha = tensor_sha(sd_init)
    if shared_sha != expect["tensor"]:
        raise RuntimeError(f"[ABORT] shared init SHA mismatch: {shared_sha} != {expect['tensor']}")
    print(f"[V2b seed {seed}] init OK file={init_sha[:16]} tensor={shared_sha[:16]} out={out_dir}", flush=True)

    need_xyz = False  # V2b 不用 xyz/geometry/support/pair
    tr_ds = build_dataset(ROOT, weather, "train", need_xyz, batch, seed, RAW)
    n_train = len(tr_ds)
    n_batches = len(epoch_batches(n_train, batch, seed, 0))
    vl = build_loader(ROOT, weather, "val", need_xyz, batch, seed, RAW)
    torch.manual_seed(seed)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = SalsaNextLite().to(device)
    model.load_state_dict(sd_init, strict=True)  # 显式加载同一份初始化
    n_params = sum(p.numel() for p in model.parameters())
    if n_params != 475060:
        raise RuntimeError(f"[ABORT] param count {n_params} != 475060")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    cls_w = torch.ones(20, device=device)
    cls_w[0] = 0.0

    log_path = os.path.join(out_dir, f"train_full_lovasz_v2b_s{seed}.csv")
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(CSV_HEADER)

    best, bad, t0 = -1.0, 0, time.time()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for ep in range(epochs):
        model.train()
        tot = ce_tot = lov_tot = 0.0
        batches = epoch_batches(n_train, batch, seed, ep)
        for x, y, m, meta in iter_batches(tr_ds, batches):
            x, y, m = x.to(device), y.to(device), m.to(device)
            valid = m & (y > 0) & (y < 20)
            vf = valid.float()
            with torch.autocast(device_type="cuda", enabled=(device == "cuda")):
                logits, _ = model(x)
                logits_f = logits.float()
                # CE 分项：与 train.py:208-211 逐字一致
                ce = (F.cross_entropy(logits_f, y, weight=cls_w, reduction="none") * vf).sum() \
                    / vf.sum().clamp(min=1.0)
            # Lovász：独立 FP32 路径（autocast disabled）
            with torch.autocast(device_type="cuda", enabled=False):
                lov = lovasz_softmax_present(logits_f, y, valid)
            loss = ce + lam_lovasz * lov
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += float(loss.detach()); ce_tot += float(ce.detach()); lov_tot += float(lov.detach())
        sched.step()
        model.eval()
        cm = np.zeros((20, 20), dtype=np.float64)
        cm_frames = []
        with torch.no_grad():
            for x, y, m, _ in vl:
                x, y, m = x.to(device).float(), y.to(device), m.to(device)
                logits, _ = model(x)
                p = logits.argmax(1).cpu().numpy(); yt = y.cpu().numpy(); mk = m.cpu().numpy()
                pv = p.reshape(-1); tv = yt.reshape(-1); mv = mk.reshape(-1) & (tv > 0) & (tv < 20)
                c = np.bincount(pv[mv] * 20 + tv[mv], minlength=400).reshape(20, 20).astype(np.float64)
                cm += c; cm_frames.append(c)
        gm, _, _ = global_miou(cm)
        fm = frame_miou(cm_frames)
        mins = (time.time() - t0) / 60.0
        if device == "cuda" and torch.cuda.is_available():
            peak_alloc = torch.cuda.max_memory_allocated() / 1024.0 ** 2
            peak_reserved = torch.cuda.max_memory_reserved() / 1024.0 ** 2
        else:
            peak_alloc = peak_reserved = 0.0
        nb = max(n_batches, 1)
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ep, f"{ce_tot/nb:.5f}", f"{lov_tot/nb:.5f}", f"{lam_lovasz:.4f}",
                                    f"{tot/nb:.5f}", f"{gm:.6f}", f"{fm:.6f}",
                                    f"{peak_alloc:.1f}", f"{peak_reserved:.1f}", f"{mins:.2f}"])
        if ep % log_every == 0:
            print(f"[full_lovasz_v2b s{seed}] ep{ep} ce={ce_tot/nb:.4f} lov={lov_tot/nb:.4f} "
                  f"gMiou={gm:.6f} ({mins:.1f}min)", flush=True)
        if gm > best:
            best, bad = gm, 0
            torch.save(model.state_dict(), os.path.join(out_dir, f"best_full_lovasz_v2b_s{seed}.pth"))
        else:
            bad += 1
            if bad >= patience:
                print(f"[early stop] ep{ep} best={best:.6f}", flush=True)
                break

    summary = dict(seed=seed, weather=weather, variant="full_lovasz_v2b", lam_lovasz=lam_lovasz,
                   best_val_miou=best, init_file=INIT_FILE, init_file_sha256=init_sha,
                   shared_init_sha256=shared_sha, params=n_params,
                   protocol=dict(model="SalsaNextLite 475060 params, no shape_head",
                                 input="[range,intensity] 2ch", loss="CE + 0.5*Lovasz present-only FP32",
                                 optim="AdamW lr=1e-3 wd=1e-4", sched="CosineAnnealingLR T_max=50",
                                 epochs=epochs, patience=patience, batch=batch, amp="GradScaler",
                                 shuffle="per-epoch randperm seed*1000+ep", drop_last=True,
                                 selection="val_global_miou", test_access="forbidden"),
                   seconds=(time.time() - t0), log=log_path, output=out_dir)
    sp = os.path.join(out_dir, f"fit_lovasz_summary_s{seed}_v2b.json")
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(dict(seed=seed, best=best, seconds=summary["seconds"], output=sp),
                     ensure_ascii=False, indent=2))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--weather", default="dense_fog")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--lam-lovasz", type=float, default=0.5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", default="")
    a = ap.parse_args()
    if a.seed not in VALID_SEEDS:
        raise SystemExit(f"[ABORT] unsupported seed {a.seed}; expected {VALID_SEEDS}")
    if not a.out_dir:
        a.out_dir = out_dir_for(a.seed)   # --seed S -> outputs/v2b_seed{S}/
    dev = a.device if torch.cuda.is_available() else "cpu"
    return train_one_lovasz_arm(a.seed, a.weather, a.batch, a.epochs, a.patience,
                                a.lr, a.wd, a.out_dir, dev, a.lam_lovasz)


if __name__ == "__main__":
    raise SystemExit(main())
