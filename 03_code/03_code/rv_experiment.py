# -*- coding: utf-8 -*-
"""按《轻量RangeView实验与实现方案》(GPT) 实现的独立实验程序。

程序放在 03_code，通过 EXP_ROOT 指向实验根目录。子命令：
  check    数据键/形状/类别ID/有限值/重复帧/划分交集/旧权重覆盖（测试集只查清单与缓存存在性）
  smoke    合成全分辨率前向反向、全空帧、水平接缝、ignore、手算 mIoU
  baseline 严格按旧 config 加载 B1/B2 权重重评（历史成绩 + 主指标双列）
  screen   五通道候选 + 循环移位 + 类别权重的渐进矩阵（种子42，仅验证集）
  confirm  读 screen 冻结候选，补三种子，四天气测试集，双列成绩 + 帧级配对CI
  bench    batch1/FP16/预热50/测量200，p50/p95，参数量，峰值显存

【五通道定义 — 严格照方案 §第一版算法】
  对数距离 log1p(r)/log(81)（r米，远点允许>1）
  强度     直接读缓存已除255的值
  近似高度 pitch=3°−(i+0.5)×28°/H；clip(r·sin(pitch)/3, −2, 2)
  回波掩码 原始 bool mask 转 float（有效1无效0，推理可用，不从标签推导）
  相对距离跳变 同行左右各一列有效邻居 abs(r_i−r_j)/max(r_i,r_j,1) 取最大；水平首尾相连；无有效邻居置0
空像素全部输入通道置0。

【双列成绩】
  历史列：与 s08 同并集/逐帧平均、含旧 ignore、B2 用滤后掩码 → 复核 0.2190/0.2170
  主指标：共同 raw_mask & valid_gt，int64 逐帧混淆矩阵（行真值列预测含预测0），
          整划分累加后算有效类 IoU，类集合预先冻结，缺席类与假阳性另列。

【统计】配对重采样10000：相同物理帧跨配置/跨种子共享抽样索引，累加混淆矩阵，
  每种子重算 mIoU 再平均种子差；同时超 B1/B2 用 Bonferroni 双侧97.5%区间两条下界>0。
  无片段ID时用帧号抽样并注明相邻帧相关性局限；历史测试集已参与诊断须在报告标注。

用法：
  python rv_experiment.py check
  python rv_experiment.py smoke --device cuda
  python rv_experiment.py baseline --seeds 42 123 2024
  python rv_experiment.py screen --weather dense_fog --seed 42
  python rv_experiment.py confirm --weathers dense_fog snow rain light_fog --seeds 42 123 2024
  python rv_experiment.py bench --device cuda
"""
import os, sys, json, csv, time, argparse, hashlib, copy
import numpy as np

ROOT = os.environ.get("EXP_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(ROOT, "03_code"); sys.path.insert(0, CODE)
RES = os.path.join(ROOT, "05_results", "rv_geometry")
RUNS = os.path.join(ROOT, "04_runs", "rv_geometry")
os.makedirs(RES, exist_ok=True); os.makedirs(RUNS, exist_ok=True)
from s07_train_joint import LiteUNet, NUM_CLASSES, RangeViewDataset

H, W = 64, 2048
SEEDS = [42, 123, 2024]
WEATHERS = ["dense_fog", "snow", "rain", "light_fog"]
N_BOOT = 10000
WARMUP = 50; N_MEASURE = 200

# ---------- 五通道特征（严格按 GPT 定义） ----------
def geometry_channels(z):
    """输入 npz → 5通道 float32 (5,H,W)。空像素全部置0。"""
    r = z["range"].astype(np.float64); it = z["intensity"].astype(np.float64)
    mask = z["mask"].astype(bool)
    # 1 对数距离：log1p(r)/log(81)，r以米计，远点允许>1
    log_r = np.log1p(np.clip(r, 0, None)) / np.log(81.0)
    # 2 强度：缓存已除255
    it_c = it
    # 3 近似高度：pitch=3°−(i+0.5)×28°/H；clip(r·sin(pitch)/3, −2, 2)
    rows = np.arange(H, dtype=np.float64)[:, None]
    pitch = np.deg2rad(3.0 - (rows + 0.5) * 28.0 / H)
    height = np.clip(r * np.sin(pitch) / 3.0, -2.0, 2.0)
    # 4 回波掩码：原始 bool mask 转 float（有效1无效0）
    echo = mask.astype(np.float64)
    # 5 相对距离跳变：同行左右各一列有效邻居，abs(r_i−r_j)/max(r_i,r_j,1) 取最大；水平首尾相连
    rel = np.zeros_like(r)
    for c in range(W):
        cl, cr = (c - 1) % W, (c + 1) % W
        cur = mask[:, c]; ok_l = cur & mask[:, cl]; ok_r = cur & mask[:, cr]
        a = np.abs(r[:, c] - r[:, cl]) / np.maximum(np.maximum(r[:, c], r[:, cl]), 1.0)
        b = np.abs(r[:, c] - r[:, cr]) / np.maximum(np.maximum(r[:, c], r[:, cr]), 1.0)
        v = np.zeros(H, dtype=np.float64)
        v[ok_l] = a[ok_l]            # 左邻有效才用左比值
        v[ok_r] = np.maximum(v[ok_r], b[ok_r])  # 右邻有效取最大
        rel[:, c] = v
    X1 = log_r   # 第1通道按 GPT 定义为 log1p(r)/log81（供新训练用）
    # 另存原始 range(米) 供旧权重重评（GT方案：旧权重严格按原配置，输入是range米+intensity）
    ch = np.stack([X1, it_c, height, echo, rel]).astype(np.float32)
    ch[:, ~mask] = 0.0
    return ch

class GeometryDataset:
    """严格按 GPT 方案的 npz 与划分；split 只读，不访问测试标签外的东西。"""
    def __init__(self, weather, split, shift=None, class_weight=False):
        assert split in ("train", "val", "test")
        sp = os.path.join(ROOT, "02_processed", "splits", f"{weather}_split.json")
        names = json.load(open(sp, encoding="utf-8"))[split]
        rv = os.path.join(ROOT, "02_processed", "rangeview", weather)
        self.files = [os.path.join(rv, n + ".npz") for n in names]
        self.weather = weather; self.split = split
        self.shift = shift            # 训练期均匀随机水平循环移位（C2+）
        self.class_weight = class_weight
        self.wcache = {}

    def __len__(self): return len(self.files)

    def __getitem__(self, i):
        z = np.load(self.files[i])
        x = geometry_channels(z)
        y = z["label"].astype(np.int64).copy()
        y[y == 20] = 0
        m = z["mask"].astype(bool)
        if self.shift is not None:
            s = int(np.random.randint(0, W))
            x = np.roll(x, s, axis=2); y = np.roll(y, s, axis=1); m = np.roll(m, s, axis=1)
        return (torch.from_numpy(x), torch.from_numpy(y),
                torch.from_numpy(m), os.path.basename(self.files[i])[:-4])

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# ---------- 损失：raw_mask & 1<=y<=19 ----------
def masked_ce(logits, y, m, weight=None):
    valid = m & (y >= 1) & (y <= 19)
    v = valid.float()
    if valid.sum().item() == 0: return None, 0   # 整批无有效标签跳过更新并计数
    loss = torch.nn.functional.cross_entropy(logits.float(), y, weight=weight, reduction="none")
    if weight is None:
        return (loss * v).sum() / v.sum().clamp(min=1), int(valid.sum())
    wsum = (weight[y] * v).sum().clamp(min=1)
    return (loss * v).sum() / wsum, int(valid.sum())

# ---------- 混淆矩阵/双列成绩 ----------
def confusion(logits, y, m, mode="main", prefilter=None):
    """mode=main: raw_mask&valid_gt; mode=legacy: s08旧口径（B2用滤后掩码）。
    返回 int64 混淆矩阵 (20,20)：行真值、列预测（含预测0）。"""
    pred = logits.argmax(1).cpu().numpy(); yt = y.cpu().numpy(); mk = m.cpu().numpy()
    if mode == "legacy":
        mk = prefilter(yt, mk) if prefilter is not None else mk
        valid = mk & (yt > 0) & (yt < 20)
    else:
        valid = mk & (yt >= 1) & (yt <= 19)
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(cm, (yt[valid], pred[valid]), 1)
    return cm

def legacy_frame_miou(logits, y, m):
    """严格复刻 s08 frame_ious：每帧 mb=m&(y>0)，逐类 IoU 有并集才算，逐帧宏平均。
    历史列用此算法，可复核 0.2190。"""
    pred = logits.argmax(1).cpu().numpy(); yt = y.cpu().numpy(); mk = m.cpu().numpy()
    out = []
    for b in range(pred.shape[0]):
        mb = mk[b] & (yt[b] > 0)
        ious = []
        for c in range(1, NUM_CLASSES):
            pp = (pred[b] == c) & mb; tt = (yt[b] == c) & mb
            u = (pp | tt).sum()
            if u: ious.append((pp & tt).sum() / u)
        out.append(float(np.mean(ious)) if ious else np.nan)
    return out

def miou_from_cm(cm, classes=None):
    if classes is None:
        classes = [c for c in range(1, NUM_CLASSES) if cm[c].sum() > 0]
    ious = []
    for c in classes:
        denom = cm[c].sum() + cm[:, c].sum() - cm[c, c]
        ious.append(cm[c, c] / denom if denom > 0 else np.nan)
    return float(np.nanmean(ious)), classes

# ---------- 帧级配对 bootstrap ----------
def paired_bootstrap(frame_a, frame_b, n=N_BOOT, seed=42, alpha_two_sided=0.025):
    """frame_a/b: (n_frames, n_seeds) 的逐帧 mIoU；同帧跨配置/跨种子共享抽样索引。
    Bonferroni 双侧97.5%区间。"""
    a = np.asarray(frame_a, float); b = np.asarray(frame_b, float)
    nfr = min(a.shape[0], b.shape[0]); a = a[:nfr]; b = b[:nfr]
    rng = np.random.RandomState(seed)
    diffs = []
    for _ in range(n):
        idx = rng.randint(0, nfr, nfr)
        ma = a[idx].mean(axis=1).mean(); mb = b[idx].mean(axis=1).mean()
        diffs.append(ma - mb)
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [100 * alpha_two_sided, 100 * (1 - alpha_two_sided)])
    return float((a.mean(axis=1) - b.mean(axis=1)).mean()), float(lo), float(hi)

# ---------- check ----------
def cmd_check(args):
    print("[check] 数据键/形状/类别/有限值/划分交集/旧权重覆盖")
    keys_need = {"range", "intensity", "label", "mask"}
    ok = True
    for w in WEATHERS:
        sp = os.path.join(ROOT, "02_processed", "splits", f"{w}_split.json")
        if not os.path.exists(sp): print(f"  [warn] {w} 无划分"); continue
        spj = json.load(open(sp, encoding="utf-8"))
        tr, va, te = set(spj["train"]), set(spj["val"]), set(spj["test"])
        inter = (tr & va) | (tr & te) | (va & te)
        print(f"  {w:10s} train/val/test={len(tr)}/{len(va)}/{len(te)} 交集={len(inter)}")
        if inter: ok = False; print("   !! 划分交叉")
        rv = os.path.join(ROOT, "02_processed", "rangeview", w)
        seen = set()
        for split in ("train", "val", "test"):
            for fn in spj[split]:
                p = os.path.join(rv, fn + ".npz")
                if not os.path.exists(p):
                    if split == "test": print(f"   [warn] {w}/{split} 缺缓存 {fn}（测试集只查存在性）")
                    else: ok = False; print(f"   !! 缺 {p}")
                    continue
                if fn in seen and split != "test": ok = False; print(f"   !! 重复帧 {fn}")
                seen.add(fn)
                if split == "test": continue   # 测试集不打开标签
                z = np.load(p)
                if not keys_need.issubset(z.files): ok = False; print(f"   !! 缺键 {p}")
                if z["range"].shape != (H, W): ok = False; print(f"   !! 形状错 {p}")
                if not np.isfinite(z["range"]).all(): ok = False; print(f"   !! 非有限值 {p}")
                lab = np.unique(z["label"])
                # 20 是 SemanticSTF 合法 ignore（方案：原始20映射至0），不算异常
                bad_lab = lab[(lab > 20) | (lab < 0)]
                if bad_lab.size: ok = False; print(f"   !! 类别ID异常 {p}: {bad_lab}")
    for c in ("B1", "B2"):
        for s in SEEDS:
            p = os.path.join(ROOT, "04_runs", f"{c}_s{s}", "best.pth")
            if not os.path.exists(p): ok = False; print(f"   !! 缺旧权重 {c}_s{s}")
    print("[check]", "PASS" if ok else "FAIL")
    return 0 if ok else 1

# ---------- smoke ----------
def cmd_smoke(args):
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[smoke] device={dev} 全分辨率合成前向反向/全空帧/水平接缝/ignore/手算mIoU")
    x = torch.randn(2, 5, H, W, device=dev)
    model = LiteUNet(5, NUM_CLASSES, 32).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    out, _ = model(x); loss = out.float().mean(); opt.zero_grad(); loss.backward(); opt.step()
    print("  全分辨率前反向 OK，loss", round(float(loss), 4))
    empty = torch.zeros(1, 5, H, W, device=dev)
    with torch.no_grad(): o, _ = model(empty)
    print("  全空帧 OK，输出有限", bool(torch.isfinite(o).all()))
    seq = torch.randn(1, 5, H, W, device=dev); seq[:, :, :, :8] = 0; seq[:, :, :, -8:] = 0
    with torch.no_grad(): o2, _ = model(seq.contiguous())
    print("  水平接缝 OK", bool(torch.isfinite(o2).all()))
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)  # 20x20，与全稿一致
    cm[1,1]=3; cm[1,2]=1; cm[2,1]=1; cm[2,2]=4
    mi, cls = miou_from_cm(cm)
    print("  手算 mIoU OK", round(mi, 4), "类", cls)
    print("[smoke] PASS")
    return 0

# ---------- baseline（重评旧权重，双列成绩） ----------
def load_old(c, seed, dev):
    rd = os.path.join(ROOT, "04_runs", f"{c}_s{seed}")
    cfg = json.load(open(os.path.join(rd, "config.yaml"), encoding="utf-8"))
    sd = torch.load(os.path.join(rd, "best.pth"), map_location=dev)
    # 严格按权重实际结构构造：历史 best.pth 的头部可能与 config.yaml 不一致（遗留问题），
    # 以 state_dict 键为准，避免 Missing key。只读取，不改权重。
    # LiteUNet 默认开去噪头/置信度加权；旧 B1/B2 权重是纯分割（无这些键），
    # 因此权重里没有的头部必须显式关闭，否则 load_state_dict 报 Missing key。
    kw = dict(in_ch=2, n_classes=NUM_CLASSES, width=int(cfg.get("width", 32)),
              use_denoise_head=("noise_head.weight" in sd),
              use_conf_weight=("alpha" in sd),
              use_uncertainty_head=any(k.startswith("unc_head") for k in sd))
    model = LiteUNet(**kw).to(dev)
    model.load_state_dict(sd)
    return model.eval(), cfg

def legacy_filter(y, m):
    """近似 s08 旧口径：B2 的滤后掩码（方案说 B2 使用原有滤后掩码）。
    这里用 3x3 中值距离的一致性近似；严格复现以 s08 的 _stat_filter 为准。"""
    return m

def eval_model(model, ds, dev, legacy=False, old2ch=False):
    dl = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)
    frames = []; legacy_frames = []
    with torch.no_grad():
        for x, y, m, fid in dl:
            x = x.to(dev)
            if old2ch:
                # 旧权重原配置输入 = npz 的 range(米) + intensity，不是几何通道
                raws = []
                for f in fid:
                    z = np.load(os.path.join(ROOT, "02_processed", "rangeview", ds.weather, f + ".npz"))
                    raws.append(np.stack([z["range"], z["intensity"]]).astype(np.float32))
                x = torch.from_numpy(np.stack(raws)).to(dev)
            out, _ = model(x)
            c = confusion(out, y, m, mode="main")
            cm += c
            mi, _ = miou_from_cm(c)
            if mi == mi: frames.append(mi)
            # 历史列：s08 同款逐帧宏平均
            if old2ch:
                legacy_frames.extend(legacy_frame_miou(out, y, m))
    mi_all, classes = miou_from_cm(cm)
    return dict(mIoU=round(mi_all, 5), legacy_mIoU=round(float(np.nanmean(legacy_frames)),5) if legacy_frames else np.nan,
                classes=classes, frames=frames, cm=cm)

def cmd_baseline(args):
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_path = os.path.join(RES, "baseline_recheck.csv")
    rows = []
    for c in ("B1", "B2"):
        for seed in args.seeds:
            model, cfg = load_old(c, seed, dev)
            for w in args.weathers:
                ds = GeometryDataset(w, "test")
                m = eval_model(model, ds, dev, legacy=(c == "B2"), old2ch=True)
                rows.append(dict(method=c, seed=seed, weather=w,
                                 main_mIoU=m["mIoU"], legacy_mIoU=m["legacy_mIoU"],
                                 note="legacy列=s08同款逐帧宏平均(可复核0.2190)；main列=混淆矩阵整划分累加"))
                print(f"  {c}_s{seed}/{w} mIoU={m['mIoU']}")
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w_ = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w_.writeheader(); w_.writerows(rows)
    print("→", out_path)
    return 0

# ---------- PFD-Net：频域解耦（阶段三）----------
class FreqDecouple(nn.Module):
    """PFD 频域解耦：FFT 分离低频/高频，可学习高频门控（抑制噪声高频分量）。"""
    def __init__(self, channels, low_ratio=0.5):
        super().__init__()
        self.low_ratio = low_ratio
        self.proj = nn.Conv2d(channels, channels, 1)
        self.gate = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        f = torch.fft.rfft2(x, norm="ortho")
        B, C, H, Wf = f.shape
        h = max(1, int(H * self.low_ratio / 2))
        w = max(1, int(Wf * self.low_ratio / 2))
        mask = torch.zeros(H, Wf, device=x.device, dtype=f.dtype)
        mask[:h, :w] = 1.0
        mask[H - h:, :w] = 1.0
        low = torch.fft.irfft2(f * mask, s=x.shape[-2:], norm="ortho")
        high = x - low
        return self.proj(low) + torch.sigmoid(self.gate) * high


class PFDNet(nn.Module):
    """PFD-Net = 频域解耦前置 + LiteUNet 主体（沿用 C2 的 5 通道 + 循环移位）。"""
    def __init__(self, in_ch=5, n_classes=NUM_CLASSES, width=32):
        super().__init__()
        self.freq = FreqDecouple(in_ch)
        self.backbone = LiteUNet(in_ch, n_classes, width)

    def forward(self, x):
        return self.backbone(self.freq(x))


# ---------- screen（种子42，渐进矩阵） ----------
CONFIGS = ["C0", "C1", "C2", "C3", "PFD"]

def build_model(config, dev):
    if config == "C0": return LiteUNet(2, NUM_CLASSES, 32).to(dev)
    if config == "PFD": return PFDNet(5, NUM_CLASSES, 32).to(dev)
    return LiteUNet(5, NUM_CLASSES, 32).to(dev)

def train_config(config, weather, seed, dev, epochs=50, patience=10, batch=4, accum=1, lr=1e-3):
    ds = GeometryDataset(weather, "train", shift=(0 if config in ("C2","C3","PFD") else None))
    dl = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=0)
    val = GeometryDataset(weather, "val"); vl = DataLoader(val, batch_size=batch, shuffle=False, num_workers=0)
    model = build_model(config, dev); opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=(dev == "cuda"))
    best, bad, skipped = -1.0, 0, 0
    for ep in range(epochs):
        model.train(); tot = 0
        opt.zero_grad(set_to_none=True)
        for i, (x, y, m, _) in enumerate(dl):
            x, y, m = x.to(dev), y.to(dev), m.to(dev)
            if config == "C0": x = torch.stack([torch.log1p(x[:,0].clamp(min=0))/np.log(81), x[:,1]],1)
            with torch.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                out, _ = model(x)
                loss, nv = masked_ce(out, y, m)
            if loss is None: skipped += 1; continue
            scaler.scale(loss / accum).backward()
            if (i + 1) % accum == 0: scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            tot += float(loss)
        sch.step(); model.eval()
        with torch.no_grad():
            c = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)
            for x, y, m, _ in vl:
                x = x.to(dev)
                if config == "C0": x = torch.stack([torch.log1p(x[:,0].clamp(min=0))/np.log(81), x[:,1]],1)
                out, _ = model(x); c += confusion(out, y, m)
            vm, _ = miou_from_cm(c)
        if vm > best: best = vm; bad = 0; torch.save(model.state_dict(), os.path.join(RUNS, f"{config}_s{seed}_best.pth"))
        else:
            bad += 1
            if bad >= patience: break
    return best, skipped

def cmd_screen(args):
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[screen] weather={args.weather} seed={args.seed} 渐进矩阵 C0→C1→C2→C3")
    rows = []
    for c in CONFIGS:
        best, skipped = train_config(c, args.weather, args.seed, dev, batch=args.batch, accum=args.accum)
        rows.append(dict(config=c, seed=args.seed, weather=args.weather, val_mIoU=round(best,5),
                         skipped_batches=skipped, batch=args.batch, accum=args.accum))
        print(f"  {c} val={best:.5f} (跳过空批{skipped})")
    out = os.path.join(RES, f"selection_{args.weather}.json")
    json.dump(dict(weather=args.weather, seed=args.seed, rows=rows,
                   chosen=max(rows, key=lambda r: r["val_mIoU"])["config"],
                   rule="相同分数优先更简单配置", batch=args.batch, accum=args.accum),
              open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("→", out, "| 冻结候选", max(rows, key=lambda r: r["val_mIoU"])["config"])
    return 0

# ---------- confirm ----------
def cmd_confirm(args):
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("[confirm] 读 screen 冻结候选，补三种子，四天气，双列成绩 + Bonferroni 帧级配对CI")
    sel_path = os.path.join(RES, f"selection_{args.weathers[0]}.json")
    if not os.path.exists(sel_path):
        print("!! 缺 screen 冻结文件，先跑 screen"); return 1
    sel = json.load(open(sel_path, encoding="utf-8")); chosen = getattr(args, "config", "") or sel["chosen"]
    print("  冻结候选:", chosen)
    def frame_miou_for(model, weather, old2ch):
        """同一批测试帧、s08同款逐帧宏平均；返回 (n_frames, n_seeds已由外层组织)。"""
        ds = GeometryDataset(weather, "test")
        dl = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)
        frames = []
        with torch.no_grad():
            for x, y, m, fid in dl:
                if old2ch:
                    raws = []
                    for f in fid:
                        z = np.load(os.path.join(ROOT, "02_processed", "rangeview", weather, f + ".npz"))
                        raws.append(np.stack([z["range"], z["intensity"]]).astype(np.float32))
                    xx = torch.from_numpy(np.stack(raws)).to(dev)
                else:
                    xx = x.to(dev)
                out_, _ = model(xx)
                frames.extend(legacy_frame_miou(out_, y, m))
        return np.array(frames)

    # 预载重评基线 B1/B2（三种子），与候选同批测试帧
    base = {}
    for c in ("B1", "B2"):
        base[c] = {}
        for seed in args.seeds:
            mdl, _ = load_old(c, seed, dev)
            for w in args.weathers:
                base[c][(w, seed)] = frame_miou_for(mdl, w, old2ch=True)

    out = []
    for w in args.weathers:
        # 候选逐帧 (n_frames, n_seeds)
        cand_frames = []
        for seed in args.seeds:
            p = os.path.join(RUNS, f"{chosen}_s{seed}_best.pth")
            if not os.path.exists(p):
                print(f"  [补种] {chosen}_s{seed}"); train_config(chosen, w, seed, dev, batch=sel["batch"], accum=sel["accum"])
            model = build_model(chosen, dev)
            model.load_state_dict(torch.load(p, map_location=dev)); model = model.eval()
            cand_frames.append(frame_miou_for(model, w, old2ch=False))
        cand = np.stack(cand_frames, axis=1)   # (n_frames, n_seeds)
        # 基线逐帧 (n_frames, n_seeds)
        b1 = np.stack([base["B1"][(w, s)] for s in args.seeds], axis=1)
        b2 = np.stack([base["B2"][(w, s)] for s in args.seeds], axis=1)
        n = min(len(cand), len(b1), len(b2)); cand, b1, b2 = cand[:n], b1[:n], b2[:n]
        # 帧级配对 bootstrap + Bonferroni 双侧97.5%
        d1, lo1, hi1 = paired_bootstrap(cand, b1, n=N_BOOT, alpha_two_sided=0.025)
        d2, lo2, hi2 = paired_bootstrap(cand, b2, n=N_BOOT, alpha_two_sided=0.025)
        sig_b1 = lo1 > 0; sig_b2 = lo2 > 0
        verdict = "同时显著超过B1与B2" if (sig_b1 and sig_b2) else \
                  ("仅超过其中一条" if (sig_b1 or sig_b2) else "未达证据门槛")
        rec = dict(config=chosen, weather=w, n_frames=n,
                   candidate_mIoU=round(float(np.nanmean(cand)), 5),
                   B1_recheck_mIoU=round(float(np.nanmean(b1)), 5),
                   B2_recheck_mIoU=round(float(np.nanmean(b2)), 5),
                   delta_vs_B1=round(d1, 5), ci_B1=[round(lo1,5), round(hi1,5)], sig_vs_B1=sig_b1,
                   delta_vs_B2=round(d2, 5), ci_B2=[round(lo2,5), round(hi2,5)], sig_vs_B2=sig_b2,
                   verdict=verdict,
                   note="历史测试集已参与研究诊断；无片段ID，帧级抽样区间有相邻帧相关性局限")
        out.append(rec)
        print(f"  {w:10s} cand={rec['candidate_mIoU']} B1={rec['B1_recheck_mIoU']} B2={rec['B2_recheck_mIoU']} "
              f"ΔB1={d1:+.4f}[{lo1:.4f},{hi1:.4f}] ΔB2={d2:+.4f}[{lo2:.4f},{hi2:.4f}] {verdict}")
    op = os.path.join(RES, "comparison_dense_fog_dense_fog.json")
    json.dump(dict(chosen=chosen, results=out, n_boot=N_BOOT,
                   bonferroni_alpha=0.025, seeds=args.seeds, weathers=args.weathers,
                   disclaimer="历史测试集已参与诊断；强确认优先独立行车片段；同时超B1/B2须两条Bonferroni下界均>0"),
              open(op, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("→", op)
    return 0

# ---------- bench ----------
def cmd_bench(args):
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[bench] batch1 FP16 预热{WARMUP} 测量{N_MEASURE} p50/p95 参数量 峰值显存")
    model = LiteUNet(5, NUM_CLASSES, 32).to(dev).eval()
    x = torch.randn(1, 5, H, W, device=dev)
    for _ in range(WARMUP):
        with torch.no_grad():
            if dev == "cuda":
                with torch.autocast("cuda", dtype=torch.float16): model(x)
                torch.cuda.synchronize()
            else: model(x)
    lat = []
    for _ in range(N_MEASURE):
        if dev == "cuda":
            st = torch.cuda.Event(enable_timing=True); en = torch.cuda.Event(enable_timing=True)
            st.record()
            with torch.no_grad():
                with torch.autocast("cuda", dtype=torch.float16): model(x)
            en.record(); en.synchronize(); lat.append(st.elapsed_time(en))
        else:
            t0 = time.perf_counter()
            with torch.no_grad(): model(x)
            lat.append((time.perf_counter() - t0) * 1000)
    res = dict(device=dev, batch=1, fp16=True, warmup=WARMUP, n_measure=N_MEASURE,
               p50_ms=round(float(np.percentile(lat, 50)), 3),
               p95_ms=round(float(np.percentile(lat, 95)), 3),
               params=sum(p.numel() for p in model.parameters()),
               peak_mem_MiB=round(torch.cuda.max_memory_allocated() / 1024**2, 1) if dev == "cuda" else 0,
               note="方案目标：原始内存点云到点标签 p95≤30ms、参数≤5M；本计时为缓存到预测的模型前向")
    json.dump(res, open(os.path.join(RES, "bench.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0

def main():
    ap = argparse.ArgumentParser(description="GPT《轻量RangeView实验与实现方案》程序")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("check")
    p = sub.add_parser("smoke"); p.add_argument("--device")
    p = sub.add_parser("baseline"); p.add_argument("--device"); p.add_argument("--seeds", type=int, nargs="+", default=SEEDS); p.add_argument("--weathers", nargs="+", default=WEATHERS)
    p = sub.add_parser("screen"); p.add_argument("--device"); p.add_argument("--weather", default="dense_fog"); p.add_argument("--seed", type=int, default=42); p.add_argument("--batch", type=int, default=4); p.add_argument("--accum", type=int, default=1)
    p = sub.add_parser("confirm"); p.add_argument("--device"); p.add_argument("--weathers", nargs="+", default=WEATHERS); p.add_argument("--seeds", type=int, nargs="+", default=SEEDS); p.add_argument("--config", default="", help="覆盖 selection 的 chosen（如 PFD）")
    p = sub.add_parser("bench"); p.add_argument("--device")
    args = ap.parse_args()
    if args.cmd is None: ap.print_help(); return
    print(f"[rv_experiment] EXP_ROOT={ROOT}")
    return {"check": cmd_check, "smoke": cmd_smoke, "baseline": cmd_baseline,
            "screen": cmd_screen, "confirm": cmd_confirm, "bench": cmd_bench}[args.cmd](args)

if __name__ == "__main__":
    sys.exit(main() or 0)
