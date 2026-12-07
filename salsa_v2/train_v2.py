# -*- coding: utf-8 -*-
"""V2 双臂训练入口：seed42 先行（stage1），门控通过后补 123/2024（stage2）。

- 变体 full_v2 / full_pair_v2 复用 VARIANT_CFG 的 full / full_pair 配置；
  权重文件名单独带 _v2，绝不覆盖 salsa_shape_v1 产物。
- 两臂共享同一 init_full_s{seed}_v2.pth，strict 加载 + SHA256 + 逐张量一致。
- 每轮 batch 由 train.epoch_batches 生成（seed*1000+ep 重洗 + drop_last）。
- 全程只 dense_fog train/val；data.py 硬拒 test。
"""
import os
import sys
import json
import hashlib
import argparse
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
RAW = os.environ.get("STF_RAW_ROOT", os.path.join(ROOT, "01_data", "SemanticSTF"))

from models.salsa_full import SalsaNextLite
from train import train_one_arm, epoch_batches


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def train_seed(seed, weather, batch, epochs, patience, lr, wd, device):
    out_sd = os.path.join(OUT, f"seed{seed}_v2")
    os.makedirs(out_sd, exist_ok=True)
    # 恢复保护：若两臂权重与 summary 都在且训练轮数达标，直接跳过（不覆盖已完成结果）
    sp_done = os.path.join(out_sd, f"fit_pair_summary_s{seed}_v2.json")
    w_f = os.path.join(out_sd, f"best_full_v2_s{seed}.pth")
    w_p = os.path.join(out_sd, f"best_full_pair_v2_s{seed}.pth")
    if os.path.isfile(sp_done) and os.path.isfile(w_f) and os.path.isfile(w_p):
        prev = json.load(open(sp_done, encoding="utf-8"))
        if prev.get("protocol", {}).get("epochs") == epochs and prev.get("seed") == seed:
            print(json.dumps(dict(seed=seed, skipped=True, reason="complete prior run",
                                  full=prev.get("full_v2_best_val_miou"),
                                  full_pair=prev.get("full_pair_v2_best_val_miou"),
                                  output=sp_done), ensure_ascii=False, indent=2))
            return 0
    # 有半成品（权重或 CSV）但 summary 不完整 → 先归档再干净重训
    partial = [w_f, w_p, os.path.join(out_sd, f"train_full_v2_s{seed}.csv"),
               os.path.join(out_sd, f"train_full_pair_v2_s{seed}.csv")]
    if any(os.path.isfile(p) for p in partial):
        import shutil
        bak = os.path.join(out_sd, "_interrupted_backup")
        os.makedirs(bak, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        for p in partial:
            if os.path.isfile(p):
                shutil.move(p, os.path.join(bak, f"{stamp}_{os.path.basename(p)}"))
        print(f"[ARCHIVE] partial run moved to {bak} (timestamp {stamp})")
    init = os.path.join(out_sd, f"init_full_s{seed}_v2.pth")
    torch.manual_seed(seed)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.save(SalsaNextLite().state_dict(), init)
    sd = torch.load(init, map_location="cpu", weights_only=True)
    init_hash = hashlib.sha256(
        b"|".join(k.encode() + b":" + v.detach().cpu().numpy().tobytes()
                  for k, v in sorted(sd.items()) if hasattr(v, "detach"))).hexdigest()
    probe = SalsaNextLite()
    probe.load_state_dict(sd, strict=True)
    equal = all(torch.equal(probe.state_dict()[k], sd[k]) for k in sd)

    # 用 full_v2 / full_pair_v2 作为 variant 名，需扩展 VARIANT_CFG 别名
    import train as T
    T.VARIANT_CFG["full_v2"] = dict(use_shape=False, use_pair=False, ramp=False)
    T.VARIANT_CFG["full_pair_v2"] = dict(use_shape=False, use_pair=True, ramp=True)

    t0 = time.time()
    bf, lf = train_one_arm("full_v2", ROOT, weather, seed, epochs, batch,
                           patience, lr, wd, out_sd, device, init_from=init)
    bp, lp = train_one_arm("full_pair_v2", ROOT, weather, seed, epochs, batch,
                           patience, lr, wd, out_sd, device, raw_root=RAW, init_from=init)
    summary = dict(
        seed=seed, weather=weather, split="train/val",
        full_v2_best_val_miou=bf, full_pair_v2_best_val_miou=bp,
        delta_pair_minus_full=bp - bf,
        full_v2_log=lf, full_pair_v2_log=lp,
        init_checkpoint=init, init_file_sha256=sha256(init), shared_init_sha256=init_hash,
        shared_tensors_equal_at_init=bool(equal),
        batches_per_epoch=len(epoch_batches(403, batch, seed, 0)),
        drop_last_tail_dropped=(403 % batch),
        protocol=dict(model="SalsaNextLite 475060 params, no shape_head",
                      input="[range,intensity] 2ch", ce="masked CE y20->0",
                      pair="3 pairs bidirectional FP32 margin0.5 max256/dir",
                      lam="0->0.10 over first 5 epochs", optim="AdamW lr=1e-3 wd=1e-4",
                      sched="CosineAnnealingLR T_max=50", epochs=epochs, patience=patience,
                      batch=batch, amp="GradScaler(cuda)",
                      shuffle="per-epoch randperm seed*1000+ep", drop_last=True,
                      selection="val_global_miou", test_access="forbidden"),
        seconds=round(time.time() - t0, 1))
    sp = os.path.join(out_sd, f"fit_pair_summary_s{seed}_v2.json")
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(dict(seed=seed, full=bf, full_pair=bp, delta=bp - bf,
                          shared_equal=bool(equal), seconds=summary["seconds"],
                          output=sp), ensure_ascii=False, indent=2))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--weather", default="dense_fog")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = "cuda" if a.device == "cuda" and torch.cuda.is_available() else "cpu"
    return train_seed(a.seed, a.weather, a.batch, a.epochs, a.patience, a.lr, a.wd, dev)


if __name__ == "__main__":
    raise SystemExit(main())
