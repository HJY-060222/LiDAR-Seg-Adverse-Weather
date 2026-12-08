# -*- coding: utf-8 -*-
"""V2b 闭环消融训练：λ 敏感性 + present-only vs 全类 Lovász。

严格复用 train_v2b.py 的冻结协议（初始化双哈希门控、网络、输入、优化器、
调度、选模、AMP、每轮重洗、drop_last），唯一变量是：
  - --lam-lovasz  λ ∈ {0, 0.25, 0.5, 1.0}
  - --scope       present（只监督真值出现的类）| all（监督 1..19 全部类）

红线：
  - 只写 outputs/ablation_v2b/<variant>_s<seed>/，目录名必须含 variant 与 seed；
  - 严禁写入 v2b_seed*/、seed*_v2/、v2b_final_test/ 等冻结目录；
  - 严禁覆盖任何已存在产物；不碰 test；val 仅用于选模（与历史一致）。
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
from train import epoch_batches, iter_batches, build_dataset, build_loader, global_miou, frame_miou
from lovasz import lovasz_softmax_present, lovasz_softmax_allclass
from train_v2b import SEED_SHA, init_path_for, sha256, tensor_sha, CSV_HEADER, VALID_SEEDS

ABL_ROOT = os.path.join(OUT, "ablation_v2b")
FROZEN_DIR_TOKENS = ("v2b_seed", "seed42_v2", "seed123_v2", "seed2024_v2",
                     "v2b_final_test", "v2b_summary", "v2b_bench", "final_test_d19")


def safe_out_dir(variant, seed):
    """生成并校验消融输出目录：必须位于 ABL_ROOT 下且含 variant+seed，且不含冻结目录名。"""
    d = os.path.join(ABL_ROOT, f"{variant}_s{seed}")
    norm = os.path.normpath(d)
    if os.path.commonpath([os.path.abspath(norm), os.path.abspath(ABL_ROOT)]) != os.path.abspath(ABL_ROOT):
        raise ValueError(f"[ABORT] out dir escapes ablation root: {d}")
    low = norm.replace("\\", "/").lower()
    for tok in FROZEN_DIR_TOKENS:
        if tok.lower() in low:
            raise ValueError(f"[ABORT] out dir points to frozen asset '{tok}': {d}")
    if f"{variant}" not in os.path.basename(norm) or f"s{seed}" not in os.path.basename(norm):
        raise ValueError(f"[ABORT] out dir must contain variant and seed: {d}")
    return d


def loss_fn(scope):
    if scope == "present":
        return lovasz_softmax_present
    if scope == "all":
        return lovasz_softmax_allclass
    raise ValueError(f"unknown scope {scope}")


def variant_name(scope, lam):
    # 稳定、可复现的变体名；lambda 用整数千分位，避免浮点字符串
    return f"{scope}_l{int(round(lam * 1000)):04d}"


def train_ablation(seed, weather, batch, epochs, patience, lr, wd, device,
                   scope, lam, log_every=1):
    if seed not in VALID_SEEDS:
        raise ValueError(f"[ABORT] unsupported seed {seed}; expected {VALID_SEEDS}")
    if lam < 0:
        raise ValueError("[ABORT] lam must be >= 0")
    variant = variant_name(scope, lam)
    out_dir = safe_out_dir(variant, seed)
    # 防覆盖：任何已存在产物都拒绝（重跑必须人工清理，绝不静默覆盖）
    guard = [f"best_{variant}_s{seed}.pth", f"fit_{variant}_s{seed}.json",
             f"train_{variant}_s{seed}.csv"]
    exist = [os.path.join(out_dir, f) for f in guard]
    if any(os.path.isfile(p) for p in exist):
        raise FileExistsError(f"[ABORT] existing ablation outputs: {exist}")
    os.makedirs(out_dir, exist_ok=True)
    # 初始化双哈希门控（与 train_v2b 完全一致）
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
    print(f"[ABL {variant} s{seed}] init OK file={init_sha[:16]} tensor={shared_sha[:16]} out={out_dir}", flush=True)

    need_xyz = False
    tr_ds = build_dataset(ROOT, weather, "train", need_xyz, batch, seed, RAW)
    n_train = len(tr_ds)
    n_batches = len(epoch_batches(n_train, batch, seed, 0))
    vl = build_loader(ROOT, weather, "val", need_xyz, batch, seed, RAW)
    torch.manual_seed(seed)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = SalsaNextLite().to(device)
    model.load_state_dict(sd_init, strict=True)
    n_params = sum(p.numel() for p in model.parameters())
    if n_params != 475060:
        raise RuntimeError(f"[ABORT] param count {n_params} != 475060")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    cls_w = torch.ones(20, device=device)
    cls_w[0] = 0.0
    lovasz = loss_fn(scope)

    log_path = os.path.join(out_dir, guard[2])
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
                ce = (F.cross_entropy(logits_f, y, weight=cls_w, reduction="none") * vf).sum() \
                    / vf.sum().clamp(min=1.0)
            with torch.autocast(device_type="cuda", enabled=False):
                lov = lovasz(logits_f, y, valid) if lam > 0 else logits_f.sum() * 0.0
            loss = ce + lam * lov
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
            csv.writer(f).writerow([ep, f"{ce_tot/nb:.5f}", f"{lov_tot/nb:.5f}", f"{lam:.4f}",
                                    f"{tot/nb:.5f}", f"{gm:.6f}", f"{fm:.6f}",
                                    f"{peak_alloc:.1f}", f"{peak_reserved:.1f}", f"{mins:.2f}"])
        if ep % log_every == 0:
            print(f"[ABL {variant} s{seed}] ep{ep} ce={ce_tot/nb:.4f} lov={lov_tot/nb:.4f} "
                  f"gMiou={gm:.6f} ({mins:.1f}min)", flush=True)
        if gm > best:
            best, bad = gm, 0
            torch.save(model.state_dict(), os.path.join(out_dir, guard[0]))
        else:
            bad += 1
            if bad >= patience:
                print(f"[early stop] ep{ep} best={best:.6f}", flush=True)
                break

    summary = dict(seed=seed, weather=weather, variant=variant, scope=scope, lam_lovasz=lam,
                   best_val_miou=best, init_file=INIT_FILE, init_file_sha256=init_sha,
                   shared_init_sha256=shared_sha, params=n_params,
                   protocol=dict(model="SalsaNextLite 475060 params, no shape_head",
                                 input="[range,intensity] 2ch", loss=f"CE + {lam}*Lovasz {scope} FP32",
                                 optim="AdamW lr=1e-3 wd=1e-4", sched="CosineAnnealingLR T_max=50",
                                 epochs=epochs, patience=patience, batch=batch, amp="GradScaler",
                                 shuffle="per-epoch randperm seed*1000+ep", drop_last=True,
                                 selection="val_global_miou", test_access="forbidden",
                                 reusable_init_sha=expect),
                   seconds=(time.time() - t0), log=log_path, output=out_dir)
    sp = os.path.join(out_dir, guard[1])
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(dict(seed=seed, variant=variant, best=best, seconds=summary["seconds"], output=sp),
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
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--scope", choices=("present", "all"), default="present")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = a.device if torch.cuda.is_available() else "cpu"
    return train_ablation(a.seed, a.weather, a.batch, a.epochs, a.patience,
                          a.lr, a.wd, dev, a.scope, a.lam)


if __name__ == "__main__":
    raise SystemExit(main())
