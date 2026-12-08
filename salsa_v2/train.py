# -*- coding: utf-8 -*-
"""公平双臂训练：full 与 shape 使用同一帧序、同一初始化共有层、独立优化器。

- CE：原 SALSA masked CE（cls_w[0]=0，valid=raw_mask & y>0 & y<20）
- L_pair：三对双向 softplus(0.5 + logit_B - logit_A)，FP32，仅 support 且真值为对应类，
  每对每方向至多 256 点；缺方向跳过；先方向均值再对内等权，再对有效对平均。
- λ：前 5 轮从 0 线性升到 0.10，之后固定。
"""
import os
import csv
import json
import time
import numpy as np
import torch
import torch.nn.functional as F

from models.salsa_full import SalsaNextLite
from models.salsa_shape import SalsaShape
from models.local_shape import ShapeHead
from data import ShapeRangeViewDataset, collate_shape
from metrics import confusion_from_logits, global_miou, frame_miou, per_class_iou, pair_confusions

PAIRS = [(16, 15), (19, 15), (19, 18)]
SUPPORT_IDS = (15, 16, 18, 19)
# 固定的每方向样本数列顺序，表头与写入共用，避免错位
SAMPLE_KEYS = [f"{a}to{b}" for a, b in PAIRS] + [f"{b}to{a}" for a, b in PAIRS]


def lambda_at(epoch, ramp=5, max_lam=0.10):
    return float(max_lam) * min(1.0, (epoch + 1) / float(ramp))


def iter_batches(ds, batches):
    """按给定索引批次序列产出 (x,y,m,meta)，与 DataLoader(shuffle=False) 等价。"""
    for idx in batches:
        yield collate_shape([ds[i] for i in idx])


def build_dataset(exp_root, weather, split, need_xyz, batch, seed, raw_root=None):
    """仅构造数据集；帧序由 epoch_batches() 每轮独立生成，不再固定 Subset。"""
    return ShapeRangeViewDataset(exp_root, weather, split, raw_root=raw_root, need_xyz=need_xyz)


def epoch_batches(n_frames, batch, seed, epoch):
    """V2 修复1：每轮重打乱 + 丢弃尾批，返回该轮 batch 索引列表的列表。

    - 独立 CPU generator：`epoch_seed = seed * 1000 + epoch`，两臂传同一 seed/epoch
      → 逐批逐帧完全一致。
    - 丢弃不足 batch 的尾批：`usable = (n_frames // batch) * batch`（403//8=50→400 帧，
      不再有 3 帧残余 batch 更新 BatchNorm）。
    - 与 pair_loss 的 `rng = Generator(seed+9999)` 完全隔离。
    """
    usable = (int(n_frames) // int(batch)) * int(batch)
    if usable <= 0:
        return []
    gen = torch.Generator().manual_seed(int(seed) * 1000 + int(epoch))
    order = torch.randperm(int(n_frames), generator=gen).tolist()[:usable]
    return [order[i:i + int(batch)] for i in range(0, usable, int(batch))]


def build_loader(exp_root, weather, split, need_xyz, batch, seed, raw_root=None):
    """仅用于 val（固定顺序、batch 遍历）；train 在 train_one_arm 内走 epoch_batches。"""
    if split == "train":
        raise ValueError("use epoch_batches() for train split in V2")
    ds = ShapeRangeViewDataset(exp_root, weather, split, raw_root=raw_root, need_xyz=need_xyz)
    from torch.utils.data import DataLoader
    return DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0,
                      collate_fn=collate_shape, pin_memory=False)


def pair_loss(logits, y, support, rng, max_n=256):
    """返回 (L_pair, stats)；logits 已在 FP32 下传入。"""
    B, _, H, W = logits.shape
    valid = (y > 0) & (y < 20) & support
    total, stats = 0.0, {"samples": {}, "active_pairs": 0}
    for a, b in PAIRS:
        dirs = []
        for src, dst in ((a, b), (b, a)):
            mask = valid & (y == src)
            idx = torch.nonzero(mask, as_tuple=False)
            n = idx.shape[0]
            if n == 0:
                stats["samples"][f"{src}->{dst}"] = 0
                continue
            if n > max_n:
                perm = torch.randperm(n, generator=rng)[:max_n]
                idx = idx[perm]
                n = max_n
            stats["samples"][f"{src}->{dst}"] = int(n)
            # idx 为 (n,3)=(b,h,w)，reshape(-1) 后是 1D，必须展平成线性索引，
            # 直接 [idx] 会取成坐标值本身（实测 [[0,1,2],...]）而非 logit。
            flat = idx[:, 0] * (H * W) + idx[:, 1] * W + idx[:, 2]
            la = logits[:, src].reshape(-1)[flat]
            lb = logits[:, dst].reshape(-1)[flat]
            dirs.append(F.softplus(0.5 + lb - la).mean())
        if len(dirs) == 2:
            total = total + 0.5 * (dirs[0] + dirs[1])
            stats["active_pairs"] += 1
    n_active = max(stats["active_pairs"], 1)
    stats["active_pairs"] = stats["active_pairs"]
    return total / n_active, stats


# 变体配置：是/否用 shape 前向、是/否用 L_pair、是/否 ramp λ。
# 玻尔消融：full_pair=full+同一排序损失；shape_ce=shape+仅 CE。
VARIANT_CFG = {
    "full":     dict(use_shape=False, use_pair=False, ramp=False),
    "shape":    dict(use_shape=True,  use_pair=True,  ramp=True),
    "full_pair":dict(use_shape=False, use_pair=True,  ramp=True),
    "shape_ce": dict(use_shape=True,  use_pair=False, ramp=False),
}


def train_one_arm(variant, exp_root, weather, seed, epochs, batch, patience, lr,
                  wd, out_dir, device, raw_root=None, init_from=None, log_every=1):
    """variant in VARIANT_CFG；返回 best val mIoU。所有变体共用初始化/帧序/RNG 协议。"""
    if variant not in VARIANT_CFG:
        raise ValueError(f"unknown variant {variant!r}; expected one of {list(VARIANT_CFG)}")
    cfg = VARIANT_CFG[variant]
    # full_pair 虽用 full 前向，但算 L_pair 需要 support→需要 xyz；故三者都需 xyz
    need_xyz = cfg["use_shape"] or cfg["use_pair"]
    tr_ds = build_dataset(exp_root, weather, "train", need_xyz, batch, seed, raw_root)
    n_train = len(tr_ds)
    n_batches = len(epoch_batches(n_train, batch, seed, 0))
    vl = build_loader(exp_root, weather, "val", need_xyz, batch, seed, raw_root)
    torch.manual_seed(seed)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if cfg["use_shape"]:
        model = SalsaShape(chunk=int(os.environ.get("SHAPE_CHUNK", "4096"))).to(device)
        if init_from is not None:
            sd = torch.load(init_from, map_location=device, weights_only=True)
            model.backbone.load_state_dict(sd, strict=True)
    else:
        model = SalsaNextLite().to(device)
        if init_from is not None:
            # 显式加载同一份初始化，不靠"同 seed 构造碰巧一致"
            sd = torch.load(init_from, map_location=device, weights_only=True)
            model.load_state_dict(sd, strict=True)
    # full_pair 用独立几何计算器产生与 shape 臂同规则的 support
    # （compute_geometry 的 support 仅依赖 n_in/n_out 与 raw_mask，不受 MLP 权重影响）；
    # 该 helper 不进优化器、不参与梯度，仅提供布尔掩码。
    geo_head = None
    if cfg["use_pair"] and not cfg["use_shape"]:
        geo_head = ShapeHead(chunk=int(os.environ.get("SHAPE_CHUNK", "4096"))).eval().to(device)

    def compute_support_full(xyz_b, x_b, m_b):
        batches, _ = geo_head.compute_geometry(xyz_b, x_b[:, 0], x_b[:, 1], m_b)
        sup = torch.zeros_like(m_b, dtype=torch.bool)
        for b, (ii, oo, ni, no, sp, cl) in enumerate(batches):
            sup[b].reshape(-1)[cl[sp]] = True
        return sup

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    cls_w = torch.ones(20, device=device)
    cls_w[0] = 0.0
    rng = torch.Generator(device="cpu").manual_seed(seed + 9999)
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"train_{variant}_s{seed}.csv")
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        # GPT 指令 1.5：CSV 需保存 lr 真实值、逐轮耗时与峰值训练显存
        w.writerow(["epoch", "ce", "l_pair", "lambda", "lr", "train_loss", "val_global_miou",
                    "val_frame_miou", "support_centers", "active_pairs",
                    "residual_abs_mean", "residual_p50", "residual_p95", "residual_p99",
                    "residual_max", "residual_constant_bias",
                    *[f"samples_{k}" for k in SAMPLE_KEYS], "minutes", "peak_mem_mib"])

    best, bad, t0 = -1.0, 0, time.time()
    for ep in range(epochs):
        model.train()
        tot = ce_tot = pair_tot = 0.0
        sup_tot = 0
        act_tot = 0
        # 任务书 5 节：残差均值/幅度分位数、每对每方向样本数
        res_abs_sum = 0.0
        res_q = {"p50": [], "p95": [], "p99": [], "max": []}
        res_const = 0
        samp_sum = {f"{a}to{b}": 0 for a, b in PAIRS for _ in (0, 1)}
        samp_sum.update({f"{b}to{a}": 0 for a, b in PAIRS})
        lam = lambda_at(ep) if cfg["ramp"] else 0.0
        batches = epoch_batches(n_train, batch, seed, ep)
        for x, y, m, meta in iter_batches(tr_ds, batches):
            x, y, m = x.to(device), y.to(device), m.to(device)
            xyz = meta.get("xyz")
            if xyz is not None:
                xyz = xyz.to(device)
                rng_img = x[:, 0]
                it_img = x[:, 1]
                raw_mask = m
            with torch.autocast(device_type="cuda", enabled=(device == "cuda")):
                if cfg["use_shape"]:
                    logits, st = model(x, xyz, rng_img, it_img, raw_mask, return_stats=True)
                    support = st.get("support_map")
                    sup_tot += int(st.get("support_centers", 0))
                    res_abs_sum += float(st.get("residual_abs_mean", 0.0))
                    for kk in res_q:
                        res_q[kk].append(float(st.get("residual_abs_quantiles", {}).get(kk, 0.0)))
                    res_const += int(bool(st.get("residual_constant_bias", False)))
                else:
                    logits, _ = model(x)
                    support = compute_support_full(xyz, x, m) if geo_head is not None else None
                    if support is not None:
                        sup_tot += int(support.sum())
                valid = m & (y > 0) & (y < 20)
                vf = valid.float()
                ce = (F.cross_entropy(logits.float(), y, weight=cls_w, reduction="none") * vf).sum() \
                    / vf.sum().clamp(min=1.0)
                lp = torch.zeros((), device=device)
                if cfg["use_pair"] and support is not None and lam > 0:
                    lp, ps = pair_loss(logits.float(), y, support, rng)
                    act_tot += int(ps["active_pairs"])
                    for sk, sv in ps["samples"].items():
                        key = sk.replace("->", "to")  # pair_loss 用 "16->15"，列名用 "16to15"
                        if key in samp_sum:
                            samp_sum[key] += int(sv)
                loss = ce + lam * lp
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += float(loss.detach())
            ce_tot += float(ce.detach())
            pair_tot += float(lp.detach())

        # 玻尔启动后检查：首轮损失变体必须符合设计，异常立即停止（不等 50 轮）
        if ep == 0:
            mean_lp = pair_tot / max(n_batches, 1)
            if variant in ("full_pair", "full_pair_v2") and mean_lp <= 0:
                raise RuntimeError(
                    f"[ABORT] {variant} 首轮 L_pair={mean_lp:.6f} 应为 >0；排序损失未生效，立即停止")
            if variant == "shape_ce" and abs(mean_lp) > 1e-12:
                raise RuntimeError(
                    f"[ABORT] shape_ce 首轮 L_pair={mean_lp:.6f} 应为 0；不应有排序损失，立即停止")

        sched.step()
        model.eval()
        cm = np.zeros((20, 20), dtype=np.float64)
        cm_frames = []
        with torch.no_grad():
            for x, y, m, meta in vl:
                x, y, m = x.to(device), y.to(device), m.to(device)
                if cfg["use_shape"]:
                    xyz = meta["xyz"].to(device)
                    logits, _ = model(x, xyz, x[:, 0], x[:, 1], m)
                else:
                    logits, _ = model(x)
                cm += confusion_from_logits(logits, y, m)
                cm_frames.append(confusion_from_logits(logits, y, m))
        gm, _, _ = global_miou(cm)
        fm = frame_miou(cm_frames)
        mins = (time.time() - t0) / 60.0
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            nb = max(n_batches, 1)
            lr_now = float(opt.param_groups[0]["lr"])
            peak_mib = (torch.cuda.max_memory_allocated() / 1024.0 ** 2) if device == "cuda" and torch.cuda.is_available() else 0.0
            w.writerow([ep, f"{ce_tot/nb:.5f}", f"{pair_tot/nb:.5f}",
                        f"{lam:.4f}", f"{lr_now:.8f}", f"{tot/nb:.5f}", f"{gm:.6f}", f"{fm:.6f}",
                        sup_tot, act_tot,
                        f"{res_abs_sum/nb:.6f}",
                        f"{(sum(res_q['p50'])/len(res_q['p50'])) if res_q['p50'] else 0.0:.6f}",
                        f"{(sum(res_q['p95'])/len(res_q['p95'])) if res_q['p95'] else 0.0:.6f}",
                        f"{(sum(res_q['p99'])/len(res_q['p99'])) if res_q['p99'] else 0.0:.6f}",
                        f"{(max(res_q['max']) if res_q['max'] else 0.0):.6f}",
                        res_const,
                        *[samp_sum.get(k, 0) for k in SAMPLE_KEYS],
                        f"{mins:.2f}", f"{peak_mib:.1f}"])
        if ep % log_every == 0:
            print(f"[{variant} s{seed}] ep{ep} loss={tot/max(n_batches,1):.4f} "
                  f"gMiou={gm:.6f} fMiou={fm:.6f} lam={lam:.3f} ({mins:.1f}min)", flush=True)
        if gm > best:
            best = gm
            bad = 0
            torch.save(model.state_dict(), os.path.join(out_dir, f"best_{variant}_s{seed}.pth"))
        else:
            bad += 1
            if bad >= patience:
                print(f"[{variant} s{seed}] early stop at ep{ep}", flush=True)
                break
    return best, log_path
