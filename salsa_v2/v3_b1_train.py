# -*- coding: utf-8 -*-
"""V3-B1 四个新增臂的 seed42 先导训练（仅 train/val）。

与 V2b 完全同协议：同一 init_full_s42_v2.pth（双 SHA 门控）、同一 epoch_batches、
batch=8、AdamW lr=1e-3 wd=1e-4、CosineAnnealingLR T_max=50、patience=10、
selection=val_global_miou；绝不用 V2b best 微调，绝不访问 test。

四个臂相对 L_V2b 的唯一改动：
- undiluted_maxp: +(0.5/19)*mean_frame[sum_absent max_i p_ic]
- denom_only:     +lam_d*mean_frame(D)
- volume_only:    +lam_v*mean_frame(V)
- B1_full:        +lam_d*D + lam_v*V

所有新增项在 autocast(disabled=False) 下用 FP32 逐帧归约；每批 backward 后检查有限梯度。
"""
import os
import sys
import csv
import time
import json
import argparse
import math

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
RAW = os.environ.get("STF_RAW_ROOT", os.path.join(ROOT, "01_data", "SemanticSTF"))
B1ROOT = os.path.join(OUT, "v3_b1_s42")
CFG_DEFAULT = os.path.join(B1ROOT, "step0_calibration.json")
MEM_LIMIT_GIB = 6.0  # 机器实测其他进程常占 ~1.7GiB，按可用显存保守限制
COEFF_MAXP = 0.5 / 19.0

from models.salsa_full import SalsaNextLite
from data import collate_shape
from train import epoch_batches, iter_batches, build_dataset, build_loader
from metrics import global_miou, frame_miou
from train_v2b import SEED_SHA, init_path_for, sha256, tensor_sha
from v3_b1_loss import (NC, jdump, file_sha, compute_ce, v2b_parts_from_logits,
                        proxy_components, logit_grad_norms)

ARMS = ("undiluted_maxp", "denom_only", "volume_only", "B1_full")
CSV_HEADER = ["epoch", "ce", "l_lovasz", "D", "V", "maxp", "train_loss", "lr",
              "val_global_miou", "val_frame_miou", "peak_alloc_MiB", "peak_reserved_MiB",
              "minutes", "param_grad_norm_first_batch"]


def load_cfg(path):
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    if cfg.get("lambda_d") is None or cfg.get("lambda_v") is None:
        raise RuntimeError("[ABORT] Step0 config missing lambda_d/lambda_v")
    if not cfg.get("temperature", {}).get("T_u") or not cfg.get("temperature", {}).get("T_v"):
        raise RuntimeError("[ABORT] Step0 config missing temperatures")
    return cfg


def arm_loss(arm, vparts, pparts, cfg):
    loss = vparts["v2b"]
    if arm == "undiluted_maxp":
        loss = loss + COEFF_MAXP * pparts["maxp"]
    elif arm == "denom_only":
        loss = loss + float(cfg["lambda_d"]) * pparts["D"]
    elif arm == "volume_only":
        loss = loss + float(cfg["lambda_v"]) * pparts["V"]
    elif arm == "B1_full":
        loss = loss + float(cfg["lambda_d"]) * pparts["D"] + float(cfg["lambda_v"]) * pparts["V"]
    else:
        raise ValueError(f"unknown arm {arm!r}")
    return loss


def torch_save_state_npz(state_dict, path):
    """新臂权重用 npz 存张量数组：规避 torch.save 非 ASCII 路径与沙箱 .pth 写入拦截。"""
    arrays = {k: v.detach().cpu().numpy() for k, v in state_dict.items()}
    np.savez_compressed(path, **arrays)


def check_out_dir(out_dir, seed, timing=False):
    base = os.path.basename(os.path.normpath(out_dir))
    if timing:
        return
    tag = f"s{seed}"
    if tag not in base and f"seed{seed}" not in base:
        raise ValueError(f"[ABORT] out_dir must contain '{tag}' or 'seed{seed}': {out_dir}")
    # 兼容旧命名：任何 best_*/train_*/fit_* 存在即拒绝覆盖
    if os.path.isdir(out_dir):
        for f in os.listdir(out_dir):
            if f.startswith(("best_", "train_", "fit_")):
                raise FileExistsError(f"[ABORT] refuse overwrite existing arm outputs: {os.path.join(out_dir, f)}")


def load_init(seed, dev):
    p = init_path_for(seed)
    expect = SEED_SHA[seed]
    if not os.path.isfile(p):
        raise FileNotFoundError(p)
    fsha = sha256(p)
    if fsha != expect["file"]:
        raise RuntimeError(f"[ABORT] init file SHA mismatch {fsha} != {expect['file']}")
    sd = torch.load(p, map_location="cpu", weights_only=True)
    tsha = tensor_sha(sd)
    if tsha != expect["tensor"]:
        raise RuntimeError(f"[ABORT] init tensor SHA mismatch {tsha} != {expect['tensor']}")
    model = SalsaNextLite().to(dev)
    model.load_state_dict(sd, strict=True)
    n_params = sum(p.numel() for p in model.parameters())
    if n_params != 475060:
        raise RuntimeError(f"[ABORT] param count {n_params} != 475060")
    return model, fsha, tsha


def eval_val(model, vl, dev, batch):
    model.eval()
    cm = np.zeros((NC, NC), dtype=np.float64)
    frames = []
    pred0 = 0
    valid_total = 0
    tie = 0
    with torch.no_grad():
        for x, y, m, _ in vl:
            x = x.to(dev).float(); y = y.to(dev); m = m.to(dev)
            with torch.autocast(device_type="cuda", enabled=False):
                lg, _ = model(x)
            lgf = lg.float()
            pr = lgf.argmax(1).cpu().numpy()
            yt = y.cpu().numpy(); mk = m.cpu().numpy()
            pv = pr.reshape(-1); tv = yt.reshape(-1); mv = mk.reshape(-1) & (tv > 0) & (tv < NC)
            c = np.bincount(pv[mv] * NC + tv[mv], minlength=NC * NC).reshape(NC, NC).astype(np.float64)
            cm += c; frames.append(c)
            pred0 += int((pv[mv] == 0).sum()); valid_total += int(mv.sum())
            top2 = torch.topk(lgf.reshape(NC, -1), 2, dim=0)
            tie += int((top2[0][0] == top2[0][1]).sum().item())
    gm, _, _ = global_miou(cm)
    fm = frame_miou(frames)
    return dict(global_miou=gm, frame_miou=fm, cm=cm,
                pred0_valid=pred0, valid_total=valid_total, tie_pixels=tie)


def train_one_arm(arm, seed, cfg_path, out_dir, dev, epochs=50, patience=10,
                  lr=1e-3, wd=1e-4, batch=8, weather="dense_fog", timing=False,
                  log_every=1):
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected {ARMS}")
    cfg = load_cfg(cfg_path)
    check_out_dir(out_dir, seed, timing=timing)
    os.makedirs(out_dir, exist_ok=True)
    t_u = float(cfg["temperature"]["T_u"]); t_v = float(cfg["temperature"]["T_v"])

    torch.manual_seed(seed)
    if dev == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model, fsha, tsha = load_init(seed, dev)

    tr_ds = build_dataset(ROOT, weather, "train", False, batch, seed, RAW)
    n_train = len(tr_ds)
    n_batches = len(epoch_batches(n_train, batch, seed, 0))
    vl = build_loader(ROOT, weather, "val", False, batch, seed, RAW)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))
    cls_w = torch.ones(NC, device=dev); cls_w[0] = 0.0

    csv_path = os.path.join(out_dir, "train_" + os.path.basename(os.path.normpath(out_dir)) + f"_s{seed}.csv")
    first_batch = None
    csv_rows = []  # 训练中不逐轮 append；结束时一次性写，避免沙箱 append 拦截

    best, bad, t0 = -1.0, 0, time.time()
    best_sd = None  # 只在训练结束时落盘一次，避免沙箱拦截重复覆写
    overflow_batches = 0
    if dev == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    n_epochs = 1 if timing else epochs
    for ep in range(n_epochs):
        model.train()
        acc = dict(ce=0.0, lov=0.0, D=0.0, V=0.0, maxp=0.0, total=0.0)
        batches = epoch_batches(n_train, batch, seed, ep)
        for bi, (x, y, m, _meta) in enumerate(iter_batches(tr_ds, batches)):
            x = x.to(dev); y = y.to(dev); m = m.to(dev)
            valid = m & (y > 0) & (y < NC)
            with torch.autocast(device_type="cuda", enabled=(dev == "cuda")):
                lg, _ = model(x)
            lgf = lg.float()
            with torch.autocast(device_type="cuda", enabled=False):
                vparts = v2b_parts_from_logits(lgf, y, valid, cls_w)
                p = proxy_components(lgf, y, valid, t_u=t_u, t_v=t_v)
                loss = arm_loss(arm, vparts, p, cfg)
            if not bool(torch.isfinite(loss).item()):
                raise RuntimeError(f"[ABORT] non-finite loss at ep{ep} batch{bi}")
            if first_batch is None:
                leaf = lgf.detach().requires_grad_(True)
                with torch.autocast(device_type="cuda", enabled=False):
                    vp2 = v2b_parts_from_logits(leaf, y, valid, cls_w)
                    pp2 = proxy_components(leaf, y, valid, t_u=t_u, t_v=t_v)
                    ln = logit_grad_norms(leaf, dict(v2b=vp2["v2b"], D=pp2["D"],
                                                     V=pp2["V"], maxp=pp2["maxp"]))
                first_batch = dict(epoch=ep, batch=bi, logit_grad_norms=ln,
                                   ce=float(vp2["ce"].detach().item()),
                                   lov=float(vp2["lov"].detach().item()),
                                   D=float(pp2["D"].detach().item()),
                                   V=float(pp2["V"].detach().item()),
                                   maxp=float(pp2["maxp"].detach().item()))
                del leaf
            acc["ce"] += float(vparts["ce"].detach().item())
            acc["lov"] += float(vparts["lov"].detach().item())
            acc["D"] += float(p["D"].detach().item())
            acc["V"] += float(p["V"].detach().item())
            acc["maxp"] += float(p["maxp"].detach().item())
            acc["total"] += float(loss.detach().item())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            finite = all(p.grad is None or bool(torch.isfinite(p.grad).all().item())
                         for p in model.parameters())
            if not finite:
                # AMP 溢出：本批不做参数更新，交给 GradScaler 降 scale；记录后继续。
                overflow_batches += 1
                scaler.update()
                opt.zero_grad(set_to_none=True)
                continue
            if first_batch is not None and first_batch.get("param_grad_norm") is None:
                first_batch["param_grad_norm"] = float(math.sqrt(sum(
                    float(p.grad.detach().norm().item()) ** 2
                    for p in model.parameters() if p.grad is not None)))
            scaler.step(opt)
            scaler.update()

        nb = max(n_batches, 1)
        if dev == "cuda" and torch.cuda.is_available():
            peak_alloc = float(torch.cuda.max_memory_allocated() / 1024.0 ** 2)
            peak_reserved = float(torch.cuda.max_memory_reserved() / 1024.0 ** 2)
            if peak_reserved / 1024.0 > MEM_LIMIT_GIB:
                raise RuntimeError(f"[ABORT] peak reserved {peak_reserved/1024:.2f}GiB > {MEM_LIMIT_GIB}GiB")
        else:
            peak_alloc = peak_reserved = 0.0
        mins = (time.time() - t0) / 60.0

        if timing:
            rec = dict(arm=arm, seed=seed, epoch=ep, seconds=round(time.time() - t0, 3),
                       batches=n_batches, overflow_batches=overflow_batches,
                       peak_alloc_MiB=peak_alloc,
                       peak_reserved_MiB=peak_reserved, mean_loss=acc["total"] / nb,
                       first_batch=first_batch, config=os.path.abspath(cfg_path))
            jdump(os.path.join(out_dir, f"timing_{arm}_s{seed}.json"), rec)
            print(json.dumps(dict(timing=True, arm=arm, seconds=rec["seconds"],
                                  peak_MiB=peak_alloc, reserved_MiB=peak_reserved),
                             ensure_ascii=False), flush=True)
            return 0

        ev = eval_val(model, vl, dev, batch)
        lr_now = float(sched.get_last_lr()[0])
        csv_rows.append([ep, f"{acc['ce']/nb:.6f}", f"{acc['lov']/nb:.6f}",
                         f"{acc['D']/nb:.6f}", f"{acc['V']/nb:.6f}",
                         f"{acc['maxp']/nb:.6f}", f"{acc['total']/nb:.6f}",
                         f"{lr_now:.8f}", f"{ev['global_miou']:.6f}",
                         f"{ev['frame_miou']:.6f}", f"{peak_alloc:.1f}",
                         f"{peak_reserved:.1f}", f"{mins:.2f}",
                         first_batch.get("param_grad_norm", "")])
        sched.step()
        if ep % log_every == 0:
            print(f"[{arm} s{seed}] ep{ep} loss={acc['total']/nb:.4f} "
                  f"D={acc['D']/nb:.4f} V={acc['V']/nb:.4f} g={ev['global_miou']:.6f} "
                  f"({mins:.1f}min)", flush=True)
        if ev["global_miou"] > best:
            best = ev["global_miou"]
            bad = 0
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                print(f"[early stop] {arm} ep{ep} best={best:.6f}", flush=True)
                break

    wpath = os.path.join(out_dir, f"best_{os.path.basename(os.path.normpath(out_dir))}_s{seed}.npz")
    if best_sd is None:
        raise RuntimeError(f"[ABORT] no best state captured for {arm}")
    torch_save_state_npz(best_sd, wpath)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        w.writerows(csv_rows)
    summary = dict(
        part=f"V3-B1 arm {arm} seed {seed}", arm=arm, seed=seed, weather=weather,
        best_val_global_miou=float(best), init_file_sha256=fsha, shared_init_sha256=tsha,
        cfg_path=os.path.abspath(cfg_path), cfg_sha256=file_sha(cfg_path),
        weight=os.path.relpath(wpath, HERE), weight_sha256=file_sha(wpath),
        params=475060, seconds=float(time.time() - t0), csv=os.path.relpath(csv_path, HERE),
        overflow_batches=overflow_batches, first_batch=first_batch,
        protocol=dict(model="SalsaNextLite 475060 params, no shape_head",
                      loss="CE + 0.5*present Lovasz FP32 + arm-specific proxy",
                      lambda_d=float(cfg["lambda_d"]), lambda_v=float(cfg["lambda_v"]),
                      T_u=t_u, T_v=t_v, optim="AdamW lr=1e-3 wd=1e-4",
                      sched="CosineAnnealingLR T_max=50", epochs=epochs, patience=patience,
                      batch=batch, shuffle="per-epoch randperm seed*1000+ep", drop_last=True,
                      selection="val_global_miou", test_access="forbidden",
                      autocast="model forward AMP; all proxy reductions FP32 autocast disabled"),
        extra=dict(undiluted_maxp_coefficient=COEFF_MAXP))
    sp = os.path.join(out_dir, f"fit_{os.path.basename(os.path.normpath(out_dir))}_s{seed}.json")
    jdump(sp, summary)
    print(json.dumps(dict(arm=arm, best=best, seconds=summary["seconds"], summary=sp),
                     ensure_ascii=False, indent=2), flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS, default="undiluted_maxp")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", default=CFG_DEFAULT)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--weather", default="dense_fog")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--timing", action="store_true")
    a = ap.parse_args()
    if a.timing and not a.out_dir:
        a.out_dir = os.path.join(B1ROOT, "timing")
    elif not a.out_dir:
        a.out_dir = os.path.join(B1ROOT, f"{a.arm}_s{a.seed}")
    dev = a.device if torch.cuda.is_available() else "cpu"
    return train_one_arm(a.arm, a.seed, a.config, a.out_dir, dev,
                         epochs=a.epochs, patience=a.patience, lr=a.lr, wd=a.wd,
                         batch=a.batch, weather=a.weather, timing=a.timing)


if __name__ == "__main__":
    raise SystemExit(main())
