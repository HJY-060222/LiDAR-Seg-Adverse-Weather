# -*- coding: utf-8 -*-
"""V3 任务3：原作者 Lovász-all（1..19 全有效类）Seed42 单臂训练。

完全对齐 V2b Seed42 协议（train_v2b.py 逐字复用），唯一变量是损失：
  L = L_ce + 0.5 * L_lovasz_all（FP32，遍历 1..19 全部有效类，分母固定19）。
复用共享初始化 init_full_s42_v2.pth 双 SHA 门控；输出隔离到 v3_pilot_s42/lovasz_all/。

不碰 test、不覆盖 v2b_seed42/。
"""
import os
import sys
import csv
import time
import json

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
from lovasz import lovasz_softmax_allclass
from train_v2b import SEED_SHA, init_path_for, sha256, tensor_sha, CSV_HEADER

SEED = 42
LAM = 0.5
V3 = os.path.join(OUT, "v3_pilot_s42", "lovasz_all")


def train():
    os.makedirs(V3, exist_ok=True)
    guard = ["best_full_lovasz_all_s42.pth", "fit_lovasz_all_s42.json", "train_full_lovasz_all_s42.csv"]
    if any(os.path.isfile(os.path.join(V3, f)) for f in guard):
        raise FileExistsError(f"[ABORT] existing Lovász-all outputs would be overwritten in {V3}")
    # 初始化双 SHA 门控（与 train_v2b 完全一致）
    INIT_FILE = init_path_for(SEED)
    expect = SEED_SHA[SEED]
    init_sha = sha256(INIT_FILE)
    if init_sha != expect["file"]:
        raise RuntimeError(f"[ABORT] init file SHA mismatch: {init_sha} != {expect['file']}")
    sd_init = torch.load(INIT_FILE, map_location="cpu", weights_only=True)
    shared_sha = tensor_sha(sd_init)
    if shared_sha != expect["tensor"]:
        raise RuntimeError(f"[ABORT] shared init SHA mismatch: {shared_sha} != {expect['tensor']}")
    print(f"[Lovász-all s42] init OK file={init_sha[:16]} tensor={shared_sha[:16]}", flush=True)

    weather, batch, epochs, patience, lr, wd = "dense_fog", 8, 50, 10, 1e-3, 1e-4
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    need_xyz = False
    tr_ds = build_dataset(ROOT, weather, "train", need_xyz, batch, SEED, RAW)
    n_train = len(tr_ds)
    n_batches = len(epoch_batches(n_train, batch, SEED, 0))
    vl = build_loader(ROOT, weather, "val", need_xyz, batch, SEED, RAW)
    torch.manual_seed(SEED)
    if dev == "cuda":
        torch.cuda.manual_seed_all(SEED)

    model = SalsaNextLite().to(dev)
    model.load_state_dict(sd_init, strict=True)
    n_params = sum(p.numel() for p in model.parameters())
    if n_params != 475060:
        raise RuntimeError(f"[ABORT] param count {n_params} != 475060")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))
    cls_w = torch.ones(20, device=dev); cls_w[0] = 0.0

    log_path = os.path.join(V3, guard[2])
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(CSV_HEADER)
    best, bad, t0 = -1.0, 0, time.time()
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for ep in range(epochs):
        model.train()
        tot = ce_tot = lov_tot = 0.0
        for x, y, m, meta in iter_batches(tr_ds, epoch_batches(n_train, batch, SEED, ep)):
            x, y, m = x.to(dev), y.to(dev), m.to(dev)
            valid = m & (y > 0) & (y < 20)
            vf = valid.float()
            with torch.autocast(device_type="cuda", enabled=(dev == "cuda")):
                logits, _ = model(x)
                logits_f = logits.float()
                ce = (F.cross_entropy(logits_f, y, weight=cls_w, reduction="none") * vf).sum() \
                    / vf.sum().clamp(min=1.0)
            with torch.autocast(device_type="cuda", enabled=False):
                lov = lovasz_softmax_allclass(logits_f, y, valid)
            loss = ce + LAM * lov
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += float(loss.detach()); ce_tot += float(ce.detach()); lov_tot += float(lov.detach())
        sched.step()
        model.eval()
        cm = np.zeros((20, 20), dtype=np.float64); cm_frames = []
        with torch.no_grad():
            for x, y, m, _ in vl:
                x, y, m = x.to(dev).float(), y.to(dev), m.to(dev)
                logits, _ = model(x)
                p = logits.argmax(1).cpu().numpy(); yt = y.cpu().numpy(); mk = m.cpu().numpy()
                pv = p.reshape(-1); tv = yt.reshape(-1); mv = mk.reshape(-1) & (tv > 0) & (tv < 20)
                c = np.bincount(pv[mv] * 20 + tv[mv], minlength=400).reshape(20, 20).astype(np.float64)
                cm += c; cm_frames.append(c)
        gm, _, _ = global_miou(cm); fm = frame_miou(cm_frames)
        mins = (time.time() - t0) / 60.0
        peak_alloc = torch.cuda.max_memory_allocated() / 1024.0 ** 2 if dev == "cuda" else 0.0
        peak_reserved = torch.cuda.max_memory_reserved() / 1024.0 ** 2 if dev == "cuda" else 0.0
        nb = max(n_batches, 1)
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ep, f"{ce_tot/nb:.5f}", f"{lov_tot/nb:.5f}", f"{LAM:.4f}",
                                    f"{tot/nb:.5f}", f"{gm:.6f}", f"{fm:.6f}",
                                    f"{peak_alloc:.1f}", f"{peak_reserved:.1f}", f"{mins:.2f}"])
        if ep % 1 == 0:
            print(f"[Lovász-all s42] ep{ep} ce={ce_tot/nb:.4f} lov={lov_tot/nb:.4f} gMiou={gm:.6f} ({mins:.1f}min)", flush=True)
        if gm > best:
            best, bad = gm, 0
            torch.save(model.state_dict(), os.path.join(V3, guard[0]))
        else:
            bad += 1
            if bad >= patience:
                print(f"[early stop] ep{ep} best={best:.6f}", flush=True)
                break
    summary = dict(seed=SEED, weather=weather, variant="full_lovasz_all_s42",
                   loss="CE + 0.5*Lovasz-all (classes 1..19, denom fixed 19, FP32)",
                   best_val_miou=best, init_file=INIT_FILE, init_file_sha256=init_sha,
                   shared_init_sha256=shared_sha, params=n_params,
                   protocol=dict(model="SalsaNextLite 475060 params, no shape_head",
                                 input="[range,intensity] 2ch", optim="AdamW lr=1e-3 wd=1e-4",
                                 sched="CosineAnnealingLR T_max=50", epochs=epochs, patience=patience,
                                 batch=batch, amp="GradScaler", shuffle="per-epoch randperm seed*1000+ep",
                                 drop_last=True, selection="val_global_miou", test_access="forbidden",
                                 only_variable_vs_v2b="loss function: Lovasz-all instead of Lovasz-present"),
                   seconds=(time.time() - t0), log=log_path, output=V3)
    with open(os.path.join(V3, guard[1]), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(dict(variant="full_lovasz_all_s42", best=best, seconds=summary["seconds"], output=V3),
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(train())
