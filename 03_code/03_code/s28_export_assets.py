# -*- coding: utf-8 -*-
"""s28 门4 可复用资产导出：核心模型在验证集上保存逐像素预测资产（玻尔 2026-12-03 §七）。

每个 (exp, seed, weather, frame) 落一个 npz 到 05_results/assets/<exp>_s<seed>/<weather>/：
  logits   fp16 (C,H,W)   完整类别 logits（温度缩放/新门控算法的输入）
  pred     uint8 (H,W)     argmax 类别
  gt       uint8 (H,W)     真值（已重映射到训练 id，0=ignore）
  entropy  fp16 (H,W)      预测熵（免费不确定性基线）
  msp      fp16 (H,W)      max softmax prob（免费不确定性基线）
  unc      fp16 (H,W)      副头 log-variance（无副头模型该键不存在）
  range    fp16 (H,W)      距离
  intensity fp16 (H,W)     强度
  mask     bool  (H,W)     有效像素（B2 已含滤波剔除）
  point_idx int32 (H,W)    原始 .bin 点序索引（-1=无效；s02 2026-12-03 新增）
同目录 index.csv：frame_id, weather, split, file —— 帧级 bootstrap 按行抽样。

用途（门5）：Oracle 互补 / 局部可修正率 / 错误分层 / 不确定性三信号对照（s29），
之后任何后处理或门控算法直接用这些资产，不必重新训练网络。

用法：
  python s28_export_assets.py                          # 默认核心矩阵全部，val 划分
  python s28_export_assets.py --exps B1,O1,A8 --seeds 42 --weathers dense_fog
  python s28_export_assets.py --split test             # 需要测试集资产时（谨慎，协议内）
"""
import os, sys, json, csv, time, argparse
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = os.path.join(ROOT, "04_runs")
OUT = os.path.join(ROOT, "05_results", "assets")
sys.path.insert(0, HERE)
import config_loader as CL
from s07_train_joint import RangeViewDataset, NUM_CLASSES
from torch.utils.data import DataLoader

CORE = ["B1", "B2c", "B3", "B5", "O1", "A8", "M01", "A1", "A2", "A3"]

def build_model(exp_id, seed, dev):
    """按 run config.yaml 构造网络（与 s08 同规则，保证口径一致）。"""
    from s07_train_joint import LiteUNet
    run_dir = os.path.join(RUNS, f"{exp_id}_s{seed}")
    cfg = json.load(open(os.path.join(run_dir, "config.yaml"), encoding="utf-8"))
    network = str(cfg.get("network", "lite"))
    width = int(cfg.get("width", 32))
    if "heavy" in network.lower():
        from s17_train_heavy_baseline import HeavyRangeNet
        model = HeavyRangeNet(2, NUM_CLASSES, width)
    elif "salsa" in network.lower():
        from s23_train_method_baseline import SalsaNextLite
        model = SalsaNextLite(2, NUM_CLASSES, width)
    else:
        # 阶段二/三的几何模型 config 里有 channels 字段（3通道）→ 按实际通道数构造；
        # 阶段一模型无此字段 → 2通道（兼容旧规则）
        ch = cfg.get("channels")
        in_ch = len(ch) if ch else 2
        model = LiteUNet(in_ch, NUM_CLASSES, width,
                         use_denoise_head=bool(cfg.get("use_denoise_head", False)),
                         use_conf_weight=bool(cfg.get("use_conf_weight", False)),
                         use_uncertainty_head=bool(cfg.get("use_uncertainty_head", False)))
    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pth"), map_location=dev))
    return model.to(dev).eval(), cfg

@torch.no_grad()
def export_one(exp_id, seed, weather, split, dev, args):
    run_key = f"{exp_id}_s{seed}"
    out_dir = os.path.join(OUT, run_key, weather)
    if os.path.exists(os.path.join(out_dir, "index.csv")) and not args.force:
        print(f"  [skip] {run_key}/{weather} 已存在（--force 重导）")
        return 0
    os.makedirs(out_dir, exist_ok=True)
    model, cfg = build_model(exp_id, seed, dev)
    use_prefilter = bool(cfg.get("prefilter", False))
    # 阶段二/三几何模型（config 带 channels）用 GeometryDataset 生成对应通道；
    # 阶段一模型（无 channels）仍用 RangeViewDataset，保持原口径
    ch = cfg.get("channels")
    if ch:
        import s33_geometry_stage as G
        ds = G.GeometryDataset(weather, split, exp_id, allow_test=(split == "test"))
        ds.keys = ch   # 用该 run 冻结时的确切通道定义
    else:
        ds = RangeViewDataset(weather, split, prefilter=use_prefilter)
    dl = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)
    rows, n = [], 0
    for x, y, noise, m in dl:
        x = x.to(dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
            seg, nout = model(x)
        seg = seg.float().cpu().numpy()
        # 只有不确定性头模型的第二输出才是 log-variance；去噪头(B3)的第二输出是噪声 logits，
        # 不能当 unc 存（否则 s29 会把噪声 logits 当不确定性来比，结论全错）
        has_unc = bool(cfg.get("use_uncertainty_head", False))
        if has_unc and nout is not None and seg.shape[0] == nout.shape[0]:
            unc = nout.squeeze(1).float().cpu().numpy()
        else:
            unc = None
        p = torch.from_numpy(seg).softmax(1).numpy()
        entropy = -(p * np.log(np.clip(p, 1e-9, 1))).sum(1)
        msp = p.max(1)
        pred = p.argmax(1).astype(np.uint8)
        x = x.float().cpu().numpy(); y = y.numpy(); m = m.numpy()
        for b in range(seg.shape[0]):
            idx = len(rows)  # 行号即帧序
            fn = os.path.join(out_dir, f"f{idx:05d}.npz")
            item = dict(
                logits=seg[b].astype(np.float16), pred=pred[b], gt=y[b].astype(np.uint8),
                entropy=entropy[b].astype(np.float16), msp=msp[b].astype(np.float16),
                range=x[b][0].astype(np.float16), intensity=x[b][1].astype(np.float16),
                mask=m[b].astype(bool),
            )
            if unc is not None:
                item["unc"] = unc[b].astype(np.float16)
            # point_idx 直接取原始 npz（新管线必备；旧数据没有则记 -1 全图）
            raw = np.load(ds.files[idx])
            item["point_idx"] = raw["point_idx"].astype(np.int32) if "point_idx" in raw else \
                np.full(y[b].shape, -1, np.int32)
            np.savez_compressed(fn, **item)
            rows.append((os.path.splitext(os.path.basename(ds.files[idx]))[0],
                         weather, split, os.path.basename(fn)))
        n += seg.shape[0]
    with open(os.path.join(out_dir, "index.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["frame_id", "weather", "split", "file"]); w.writerows(rows)
    print(f"  [{run_key}/{weather}] 导出 {len(rows)} 帧 -> {out_dir}")
    return len(rows)

def main():
    ap = argparse.ArgumentParser(description="门4 逐像素资产导出")
    ap.add_argument("--exps", default=",".join(CORE))
    ap.add_argument("--seeds", default="42,123,2024")
    ap.add_argument("--weathers", default="dense_fog,snow,rain,light_fog")
    ap.add_argument("--split", default="val")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    exps = [e.strip() for e in args.exps.split(",") if e.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    weathers = [w.strip() for w in args.weathers.split(",") if w.strip()]
    total = 0
    for e in exps:
        for s in seeds:
            rd = os.path.join(RUNS, f"{e}_s{s}")
            if not os.path.exists(os.path.join(rd, "best.pth")):
                print(f"  [warn] 缺 {rd}/best.pth，跳过"); continue
            for w in weathers:
                total += export_one(e, s, w, args.split, dev, args)
    print(f"\n资产导出完成：{total} 帧 -> {OUT}")

if __name__ == "__main__":
    main()
