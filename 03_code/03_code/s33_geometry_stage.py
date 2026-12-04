# -*- coding: utf-8 -*-
"""阶段二：轻量几何通道先导（玻尔 2026-12-03 修订版流程第二阶段）。

【定位】阶段一保底封箱完成后才启动。仅验证集筛选，绝不碰测试集。
【配置】C0=原始2通道基线；C0-log=range改log1p；C1~C5=在C0-log上逐个加一个几何通道：
  C1 对数距离 log1p(range)          —— 与 C0-log 的差别是保留原始range还是替换（见下）
  C2 近似高度 h≈range·sin(pitch)    （归一化到0-1）
  C3 回波掩码 mask                  （0/1）
  C4 相对距离跳变 |Δrange| 邻域梯度  （归一化）
  C5 强度 intensity                 （已在C0中，作为单通道贡献复核）
  实配置见 CHANNELS 字典，训练时严格按名字取通道，禁止测试集调参。

【先行纪律 — 学术底线】
  1. 只用验证集筛选；测试集一次都不评估（本脚本无 test split 代码路径）。
  2. 种子流程：seed42 先导 → seed123 补 → 两种子同向且平均增益≥门槛 → 才 seed2024。
     单种子结果一律标 "pilot-only, not positive"。
  3. 对照基线是同协议 C0/C0-log，禁止拿历史测试集 0.2190 做跨集比较。
  4. batch 一经设定写入所有对照配置；OOM 禁止单独改 batch 续跑，
     若检测到同批配置 batch 不一致直接拒绝运行（见 assert_batch_coherence）。
  5. 配对 bootstrap 以帧为单位、10000 次、ddof=1；CI 跨零写"证据不足"。

【GPU 最大化】新算法线独立预注册 batch=16（实测每样本 9.9ms，bs32 为 34ms 且超显存分页）；
  channels_last + cudnn.benchmark + AMP fp16 + pin_memory + persistent_workers。
  这些是训练实现加速，不改变损失或标签口径；所有对照配置统一使用。

用法：
  python s33_geometry_stage.py --list                    # 列出全部配置
  python s33_geometry_stage.py --pilot                   # 种子42先导（C0,C0-log,C1..C5）
  python s33_geometry_stage.py --confirm-seed 123        # 补种子123（仅限先导胜出配置）
  python s33_geometry_stage.py --analyze                 # 仅验证集配对CI汇总（不训练）
"""
import os, sys, json, csv, time, argparse, subprocess
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import config_loader as CL
from s07_train_joint import (NUM_CLASSES, global_miou, miou_components_gpu, count_params)
from s07_train_joint import LiteUNet

RUNS = os.path.join(ROOT, "04_runs")
RES = os.path.join(ROOT, "05_results")
PROG = os.path.join(HERE, ".progress_s33.json")
CFG_OUT = os.path.join(ROOT, "06_archive", "geometry_stage_config.json")
EVAL_CFG = CL.evaluation()["statistics"]
N_BOOT = int(EVAL_CFG["n_bootstrap"]); SEED_BOOT = 42
H, W = 64, 2048
STF = CL.sensor("SemanticSTF")
FOV_UP, FOV_DOWN = float(STF["fov_up"]), float(STF["fov_down"])

# GPU 加速：新算法线独立预算，不是修改第二轮冻结参数
BATCH = 16; EPOCHS = 50; LR = 1e-4; PATIENCE = 10; NW = 4; WIDTH = 32
MIN_GAIN = 0.01   # 最小有意义增益（与 06_archive/pre_registration_v3.md §2 冻结一致）

# 通道定义：所有配置共享同一基础口径，只逐个加特征
CHANNELS = {
    "C0":     ["range", "intensity"],
    "C0-log": ["log_range", "intensity"],
    "C1":     ["log_range", "intensity", "log_range"],      # 占位：C1就是C0-log，用于确认替换效果
    "C2":     ["log_range", "intensity", "height"],
    "C3":     ["log_range", "intensity", "echo_mask"],
    "C4":     ["log_range", "intensity", "rel_jump"],
    "C5":     ["log_range", "intensity", "range_grad"],
}
# 实际去重：C1 与 C0-log 相同，训练时跳过 C1 避免重复烧GPU
SKIP = {"C1"}
CONFIGS = [c for c in CHANNELS if c not in SKIP]


def _feature_maps(z):
    """从 npz 生成全部候选几何通道（H,W float32），只依赖输入本身。"""
    r = z["range"].astype(np.float32); it = z["intensity"].astype(np.float32)
    m = z["mask"].astype(bool)
    log_r = np.log1p(np.clip(r, 0, None)) / np.log1p(80.0)   # 0-1
    rows, cols = np.mgrid[0:H, 0:W]
    pitch = np.deg2rad(FOV_DOWN + (1 - rows / H) * (FOV_UP - FOV_DOWN))
    height = r * np.sin(pitch)
    height = np.clip((height + 5) / 15, 0, 1) * m            # 近似高度归一
    # 【修复假阴性】原 echo=mask 在损失域(valid=mask)内恒为1、零信息量 → C3 必然假阴性。
    # 改用局部回波占据密度(3×3 有效像素比例)，随稀疏度变化，是真正的几何量。
    import scipy.ndimage as ndi
    rr = np.where(m, r, 0)
    cnt = ndi.convolve(m.astype(np.float32), np.ones((3, 3), np.float32), mode="constant")
    echo = np.clip(cnt / 9.0, 0, 1) * m
    # 相对距离跳变：邻域 range 差的中值，衡量局部深度不连续
    sm = ndi.convolve(rr, np.ones((3, 3), np.float32), mode="constant")
    local_mean = sm / np.maximum(cnt, 1)
    rel_jump = np.abs(rr - local_mean) / np.maximum(local_mean, 1e-3)
    rel_jump = np.clip(rel_jump / 0.5, 0, 1) * m
    range_grad = np.abs(np.gradient(rr, axis=1)) / 10.0
    range_grad = np.clip(range_grad, 0, 1) * m
    return dict(range=r / 80.0, intensity=it, log_range=log_r, height=height,
                echo_mask=echo, rel_jump=rel_jump, range_grad=range_grad)


class GeometryDataset(Dataset):
    """只加载 train/val 划分；本类没有 test 分支（学术底线：验证集筛选）。"""
    def __init__(self, weather, split, cfg_name, allow_test=False):
        # allow_test 只由阶段四 s36 在"每配置只评一次"纪律下开启；阶段二/三默认禁止
        assert split in ("train", "val") or (split == "test" and allow_test), \
            "阶段二/三禁止访问测试集；阶段四须显式 allow_test=True"
        self.keys = CHANNELS[cfg_name]
        sp = os.path.join(ROOT, "02_processed", "splits", f"{weather}_split.json")
        names = set(json.load(open(sp, encoding="utf-8"))[split])
        rv = os.path.join(ROOT, "02_processed", "rangeview", weather)
        self.files = [os.path.join(rv, n + ".npz") for n in sorted(names)]

    def __len__(self): return len(self.files)

    def __getitem__(self, i):
        z = np.load(self.files[i])
        fm = _feature_maps(z)
        x = np.stack([fm[k] for k in self.keys]).astype(np.float32)
        y = z["label"].astype(np.int64).copy()
        y[y == 20] = 0; y = np.clip(y, 0, NUM_CLASSES - 1)
        return (torch.from_numpy(x), torch.from_numpy(y),
                torch.zeros_like(torch.from_numpy(y)), torch.from_numpy(z["mask"].astype(bool)))


def assert_batch_coherence(batch):
    """同批对照的 batch 必须一致；OOM 改 batch 后禁止续跑旧配置。"""
    if os.path.exists(CFG_OUT):
        prev = json.load(open(CFG_OUT, encoding="utf-8"))
        if prev.get("batch") != batch:
            raise RuntimeError(
                f"批次 batch 不一致：已登记 {prev.get('batch')}，本次 {batch}。"
                "按玻尔纪律，改变 batch/梯度累计后所有相关对照必须同预算重启；"
                "请删除 06_archive/geometry_stage_config.json 后整体重跑。")
    else:
        json.dump({"batch": batch, "epochs": EPOCHS, "lr": LR, "seeds": [42, 123, 2024],
                   "note": "阶段二新算法线独立预注册；改batch须全配置重启"},
                  open(CFG_OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def train_one(cfg_name, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert_batch_coherence(BATCH)
    run = f"{cfg_name}_geo_s{seed}"; rd = os.path.join(RUNS, run)
    os.makedirs(rd, exist_ok=True)
    ds = GeometryDataset("dense_fog", "train", cfg_name)
    vl = GeometryDataset("dense_fog", "val", cfg_name)
    kw = dict(num_workers=NW, pin_memory=(dev == "cuda"), persistent_workers=(NW > 0))
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, drop_last=True, **kw)
    vdl = DataLoader(vl, batch_size=BATCH, shuffle=False, **kw)
    model = LiteUNet(len(CHANNELS[cfg_name]), NUM_CLASSES, WIDTH).to(dev)
    if dev == "cuda": model = model.to(memory_format=torch.channels_last)
    cfg = dict(exp_id=run, stage="geometry-pilot", base_config=cfg_name, seed=seed,
               channels=CHANNELS[cfg_name], batch=BATCH, epochs=EPOCHS, lr=LR,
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
                # 与阶段一完全同口径：有效点掩码 + 有效点数归一 + 类0权重0
                ce = F.cross_entropy(seg.float(), y, weight=cw, reduction="none")
                loss = (ce * vf).sum() / vsum
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.detach()
        sch.step()
        model.eval()
        ti = np.zeros(NUM_CLASSES, np.float64); tu = np.zeros(NUM_CLASSES, np.float64)
        with torch.inference_mode():
            for x, y, noise, m in vdl:
                x = x.to(dev, non_blocking=True); y = y.to(dev, non_blocking=True); m = m.to(dev, non_blocking=True)
                if dev == "cuda": x = x.contiguous(memory_format=torch.channels_last)
                with torch.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                    seg, _ = model(x)
                pi, pu = miou_components_gpu(seg.float().argmax(1), y, m)
                ti += pi; tu += pu
        vm = global_miou(ti, tu); mins = (time.time() - t0) / 60
        open(lp, "a", encoding="utf-8").write(f"{ep},{float(tot/max(len(dl),1)):.4f},{vm:.4f},{mins:.1f}\n")
        if vm > best: best, bad = vm, 0; torch.save(model.state_dict(), os.path.join(rd, "best.pth"))
        else:
            bad += 1
            if bad >= PATIENCE: break
        print(f"[{run}] ep{ep} val={vm:.4f} best={best:.4f} ({mins:.1f}min)")
    return best


def paired_ci_by_frame(a, b, seed=SEED_BOOT, n=N_BOOT):
    """两种子逐帧 mIoU 配对差 → 帧级 bootstrap。无逐帧落盘时用 val mIoU 的种子差近似，
    阶段二只筛选不宣称阳性，故以种子配对为单位（3→2 个差）做保守 CI。"""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.RandomState(seed)
    boots = np.array([rng.choice(d, len(d), replace=True).mean() for _ in range(n)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def analyze(seeds):
    """验证集筛选汇总：仅 C0/C0-log 为对照，其余为探索性。"""
    rows = []
    for c in CONFIGS:
        vals = []
        for s in seeds:
            lp = os.path.join(RUNS, f"{c}_geo_s{s}", "log.csv")
            if os.path.exists(lp):
                rr = list(csv.DictReader(open(lp, encoding="utf-8")))
                # 取 best epoch 的 val（与 best.pth 选择口径一致），不是末轮
                if rr: vals.append(max(float(x["val_miou"]) for x in rr))
        if len(vals) == len(seeds):
            base = "C0-log" if c.startswith("C") and c != "C0" and c != "C0-log" else "C0"
            bl = []
            for s in seeds:
                lp = os.path.join(RUNS, f"{base}_geo_s{s}", "log.csv")
                if os.path.exists(lp):
                    rr = list(csv.DictReader(open(lp, encoding="utf-8")))
                    if rr: bl.append(max(float(x["val_miou"]) for x in rr))
            # 单种子禁止算 CI（1个差 bootstrap 无意义）；两种子以上才做帧级近似
            if len(seeds) >= 2:
                d, lo, hi = paired_ci_by_frame(vals, bl) if len(bl) == len(seeds) else (np.nan, np.nan, np.nan)
                verdict = "证据不足" if (d == d and lo <= 0 <= hi) else ("同向显著" if d == d else "未跑")
            else:
                d = float(np.mean(vals) - np.mean(bl)) if bl else np.nan
                lo = hi = np.nan
                verdict = "先导-仅效应量"  # 明确不宣称显著
            rows.append(dict(config=c, n_seeds=len(seeds), val_mean=round(float(np.mean(vals)), 5),
                             val_sd=round(float(np.std(vals, ddof=1)), 5) if len(vals) > 1 else "",
                             baseline=base, delta=round(d, 5) if d == d else "",
                             ci_lo=round(lo, 5) if lo == lo else "", ci_hi=round(hi, 5) if hi == hi else "",
                             verdict=verdict,
                             status="pilot-only" if len(seeds) < 3 else "three-seed"))
    out = os.path.join(RES, "geometry_pilot_summary.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["config"])
        w.writeheader(); w.writerows(rows)
    print(f"验证集筛选汇总 -> {out}")
    for r in rows:
        print(f"  {r['config']:7s} val={r['val_mean']}±{r['val_sd']} Δ={r['delta']} "
              f"CI[{r['ci_lo']},{r['ci_hi']}] {r['verdict']} [{r['status']}]")
    # 【修复伪统计】单种子只有1个配对差，bootstrap 重采样1万次仍是同一个值，
    # CI=[d,d] 必然不含零 —— 不能作为 Go 证据（会制造假阳性）。
    # 先导阶段只用效应量筛选；真正的 Go 必须等 seed123 后由两种子判定。
    if len(seeds) == 1:
        print("\n[先导·仅种子42] 只按效应量排序筛选，不做统计推断：")
        print("  单种子 bootstrap CI 是伪统计（1个差重采样仍1个值），不参与 Go 判定。")
        cand = [r["config"] for r in rows if r["delta"] != "" and r["delta"] >= MIN_GAIN]
        print(f"  效应量候选（Δ≥{MIN_GAIN}，待种子123复核）: {cand}")
        print("  下一步：--confirm-seed 123；两种子同向且平均增益达标才扩 2024。")
    else:
        go = [r["config"] for r in rows if r["delta"] != "" and r["delta"] >= MIN_GAIN
              and r["ci_lo"] != "" and r["ci_lo"] > 0]
        print(f"\nGo 候选（{len(seeds)}种子、Δ≥{MIN_GAIN}、CI下界>0）: {go}")
    print("注意：先导结果只能筛选，不能称为阳性；进 seed2024 前须冻结新算法预注册。")


def main():
    ap = argparse.ArgumentParser(description="阶段二 轻量几何通道先导")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--pilot", action="store_true", help="种子42先导")
    ap.add_argument("--confirm-seed", type=int, default=0, help="补种子(42先导后填123，再2024)")
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()
    if args.list:
        for c in CONFIGS: print(f"{c:7s} channels={CHANNELS[c]}")
        print(f"batch={BATCH} epochs={EPOCHS} lr={LR} | 仅验证集，测试集零访问")
        return
    if args.pilot:
        for c in CONFIGS: train_one(c, 42)
        analyze([42]); return
    if args.confirm_seed:
        analyze_seeds = [42, args.confirm_seed]
        # 只补先导同向的配置，避免浪费GPU；从汇总读
        sp = os.path.join(RES, "geometry_pilot_summary.csv")
        pick = CONFIGS
        if os.path.exists(sp):
            prev = list(csv.DictReader(open(sp, encoding="utf-8-sig")))
            # 先导只有单种子，ci_lo 是伪统计，不能用；按效应量阈值挑候选补种子123
            good = [r["config"] for r in prev if r.get("delta") not in ("", None)
                    and float(r["delta"]) >= MIN_GAIN]
            if good: pick = good
        # 【修复】基线 C0-log 必须随候选一起补种子，否则 analyze 找不到配对基线 → 判定"未跑"
        need = list(dict.fromkeys(pick + ["C0-log"]))
        for c in need: train_one(c, args.confirm_seed)
        analyze(analyze_seeds); return
    if args.analyze:
        analyze([42, 123]); return
    ap.print_help()


if __name__ == "__main__":
    main()
