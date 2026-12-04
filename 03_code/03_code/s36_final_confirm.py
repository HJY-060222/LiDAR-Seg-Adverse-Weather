# -*- coding: utf-8 -*-
"""阶段四：最终确认（玻尔 2026-12-03 修订版第四阶段）。

【定位】阶段二筛选 + 阶段三诊断完成后，对最终候选做**唯一一次**测试集确认。
【硬纪律】
  1. 最终测试集只评估一次：脚本对每个 (候选,种子,天气) 检查是否已有评估记录，
     已有则拒绝重评（除非 --force-reconfirm 且记入异常台账）。
  2. 官方/序列阻断划分（直接读 02_processed/splits 已封存的官方清单）。
  3. 同协议已发表骨干 PUB1（SALSA）必须作为对照一同报告。
  4. 三种子 42/123/2024；逐帧 mIoU；帧级配对 bootstrap 10000；主要比较 Holm 校正。
  5. 报告参数量、显存峰值、p50/p95 单帧时延。
  6. CI 跨零写"证据不足"；不预先声称 SOTA、不写"SCI 已稳"。

【输入】最终候选来自阶段二/三的 Go 配置（命令行 --candidates 指定，
  默认 C0,C0-log + 阶段二胜出者 + 阶段三 DWT 若 GO）。
【输出】05_results/final_confirm/ 下：
  test_once_manifest.csv     每个组合的唯一评估记录（时间/配置哈希）
  final_confirm_results.csv  三种子 mIoU±SD(ddof=1) + 时延/显存/参数
  final_confirm_stats.json   配对 CI + Holm + 判定（证据不足/显著）
"""
import os, sys, json, csv, time, argparse, hashlib
import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import config_loader as CL
from s07_train_joint import (NUM_CLASSES, miou_components_gpu, global_miou)
import s33_geometry_stage as G

RUNS = os.path.join(ROOT, "04_runs"); RES = os.path.join(ROOT, "05_results")
OUT = os.path.join(RES, "final_confirm")
WEATHERS = ["dense_fog", "snow", "rain", "light_fog"]
SEEDS = [42, 123, 2024]
N_BOOT = int(CL.evaluation()["statistics"]["n_bootstrap"])


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()


def run_dir_for(exp, seed):
    """候选名 → run 目录。几何候选是 s33 训的，目录带 _geo 后缀；
    阶段一/PUB1 候选不带。按顺序探测，避免写死规则出错。"""
    for name in (f"{exp}_geo_s{seed}", f"{exp}_s{seed}"):
        if os.path.exists(os.path.join(RUNS, name, "config.yaml")):
            return name
    raise FileNotFoundError(f"找不到候选 {exp} seed{seed} 的 run 目录（试过 _geo_s/_s 两种）")

def build_model(exp, dev):
    """候选模型构造：LiteUNet(n通道) 或 PUB1=SalsaNextLite。从 run config 读参数。"""
    from s07_train_joint import LiteUNet
    rd = os.path.join(RUNS, exp)
    cfg = json.load(open(os.path.join(rd, "config.yaml"), encoding="utf-8"))
    if "salsa" in str(cfg.get("network", "")).lower():
        from s23_train_method_baseline import SalsaNextLite
        model = SalsaNextLite(2, NUM_CLASSES, int(cfg.get("width", 20)))
    else:
        ch = cfg.get("channels", ["range", "intensity"])
        model = LiteUNet(len(ch), NUM_CLASSES, int(cfg.get("width", 32)))
    model.load_state_dict(torch.load(os.path.join(rd, "best.pth"), map_location=dev))
    return model.to(dev).eval(), cfg


def eval_once(exp, seed, weather, force=False):
    """唯一一次测试评估；已有记录则拒绝。"""
    os.makedirs(OUT, exist_ok=True)
    mf = os.path.join(OUT, "test_once_manifest.csv")
    key = f"{exp}_s{seed}_{weather}"
    if os.path.exists(mf):
        for r in csv.DictReader(open(mf, encoding="utf-8-sig")):
            if r["key"] == key and not force:
                raise RuntimeError(f"{key} 已于 {r['timestamp']} 评估过；测试集每配置只评一次。"
                                   "确需重确认请 --force-reconfirm 并记入异常台账。")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run_name = run_dir_for(exp, seed)      # 自动解析 _geo_s / _s 两种目录
    model, cfg = build_model(run_name, dev)
    ch = cfg.get("channels", ["range", "intensity"])
    if "salsa" in str(cfg.get("network", "")).lower():
        from s07_train_joint import RangeViewDataset
        ds = RangeViewDataset(weather, "test")
    else:
        ds = G.GeometryDataset(weather, "test", exp, allow_test=True) if exp in G.CHANNELS else \
             _naive_geometry_ds(weather, ch)
    dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=(dev == "cuda"))
    frame_miou, lat = [], []
    ti = np.zeros(NUM_CLASSES, np.float64); tu = np.zeros(NUM_CLASSES, np.float64)
    if dev == "cuda": torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.inference_mode():
        for x, y, noise, m in dl:
            x = x.to(dev, non_blocking=True); y = y.to(dev, non_blocking=True); m = m.to(dev, non_blocking=True)
            ts = time.perf_counter()
            seg, _ = model(x)
            torch.cuda.synchronize() if dev == "cuda" else None
            lat.append((time.perf_counter() - ts) / x.shape[0] * 1000)
            pi, pu = miou_components_gpu(seg.argmax(1), y, m)
            ti += pi; tu += pu
            for b in range(seg.shape[0]):
                p, u = miou_components_gpu(seg[b:b+1].argmax(1), y[b:b+1], m[b:b+1])
                v = global_miou(p, u)
                if v == v: frame_miou.append(v)
    total_ms = (time.perf_counter() - t0) * 1000
    peak = torch.cuda.max_memory_allocated() / 1024**2 if dev == "cuda" else 0
    rec = dict(key=key, exp=exp, seed=seed, weather=weather,
               timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
               config_sha256=sha256(os.path.join(RUNS, run_name, "config.yaml")),
               pth_sha256=sha256(os.path.join(RUNS, run_name, "best.pth")),
               split_sha256=sha256(os.path.join(ROOT, "02_processed", "splits", f"{weather}_split.json")),
               mIoU=round(float(global_miou(ti, tu)), 5), n_frames=len(frame_miou),
               p50_ms=round(float(np.percentile(lat, 50)), 2),
               p95_ms=round(float(np.percentile(lat, 95)), 2),
               peak_mem_MiB=round(float(peak)), params_M=cfg.get("params_M", ""),
               total_s=round(total_ms / 1000, 1))
    with open(mf, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rec.keys()))
        if f.tell() == 0: w.writeheader()
        w.writerow(rec)
    fi = os.path.join(OUT, "frame_metrics"); os.makedirs(fi, exist_ok=True)
    np.save(os.path.join(fi, key + ".npy"), np.array(frame_miou, dtype=np.float64))
    print(f"[{key}] mIoU={rec['mIoU']} p50={rec['p50_ms']}ms p95={rec['p95_ms']}ms peak={rec['peak_mem_MiB']}MiB")
    return rec


def _naive_geometry_ds(weather, channels):
    """按需构造非阶段二命名的通道组合（仅最终确认用，口径与 G.GeometryDataset 一致）。"""
    class DS(G.GeometryDataset):
        def __init__(self, w, sp):
            super().__init__(w, sp, "C0", allow_test=(sp == "test"))
            self.keys = channels
            import json as _j
            spf = os.path.join(ROOT, "02_processed", "splits", f"{w}_split.json")
            names = set(_j.load(open(spf, encoding="utf-8"))[sp])
            rv = os.path.join(ROOT, "02_processed", "rangeview", w)
            self.files = [os.path.join(rv, n + ".npz") for n in sorted(names)]
    return DS(weather, "test")


def summarize(candidates):
    mf = os.path.join(OUT, "test_once_manifest.csv")
    if not os.path.exists(mf): print("无评估记录"); return
    rows = list(csv.DictReader(open(mf, encoding="utf-8-sig")))
    by = {}
    for r in rows:
        k = (r["exp"], r["weather"])
        by.setdefault(k, []).append(r)
    out = []
    for (e, w), rr in sorted(by.items()):
        v = [float(x["mIoU"]) for x in rr]
        out.append(dict(exp=e, weather=w, n_seeds=len(v),
                        mIoU_mean=round(float(np.mean(v)), 5),
                        mIoU_sd=round(float(np.std(v, ddof=1)), 5) if len(v) > 1 else "",
                        p50_ms=round(float(np.mean([float(x["p50_ms"]) for x in rr])), 2),
                        p95_ms=round(float(np.mean([float(x["p95_ms"]) for x in rr])), 2),
                        peak_mem_MiB=round(float(np.mean([float(x["peak_mem_MiB"]) for x in rr]))),
                        params_M=rr[0]["params_M"]))
    op = os.path.join(OUT, "final_confirm_results.csv")
    with open(op, "w", newline="", encoding="utf-8-sig") as f:
        w_ = csv.DictWriter(f, fieldnames=list(out[0].keys())); w_.writeheader(); w_.writerows(out)
    # 主要比较：候选 vs C0-log（同验证集筛选确定的参照），帧级 bootstrap + Holm
    # 唯一参照 = C0-log（预注册 §1/§5 冻结的同协议基线）；C0 只是消融配置，不作主参照
    pairs = [(c, "C0-log") for c in candidates if c != "C0-log" and c != "PUB1"]
    if "PUB1" in candidates: pairs.append(("PUB1", "C0-log"))
    stats, pvals = [], []
    fi = os.path.join(OUT, "frame_metrics")
    for a, b in pairs:
        for w in WEATHERS:
            fa = os.path.join(fi, f"{a}_s42_{w}.npy"); fb = os.path.join(fi, f"{b}_s42_{w}.npy")
            if not (os.path.exists(fa) and os.path.exists(fb)): continue
            x, y = np.load(fa), np.load(fb)
            n = min(len(x), len(y)); d = x[:n] - y[:n]
            rng = np.random.RandomState(42)
            boots = np.array([rng.choice(d, len(d), replace=True).mean() for _ in range(N_BOOT)])
            lo, hi = np.percentile(boots, [2.5, 97.5])
            p = float(2 * min((boots <= 0).mean(), (boots >= 0).mean()))
            stats.append(dict(comparison=f"{a}-{b}", weather=w, delta=round(float(d.mean()), 5),
                              ci_lo=round(float(lo), 5), ci_hi=round(float(hi), 5), p_raw=round(p, 6),
                              verdict="证据不足" if lo <= 0 <= hi else "显著"))
            pvals.append(p)
    # Holm
    m = len(pvals); order = np.argsort(pvals); adj = [0.0] * m; run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min((m - rank) * pvals[i], 1.0)); adj[i] = run
    for s, q in zip(stats, adj): s["p_holm"] = round(q, 6)
    sp = os.path.join(OUT, "final_confirm_stats.csv")
    with open(sp, "w", newline="", encoding="utf-8-sig") as f:
        w_ = csv.DictWriter(f, fieldnames=list(stats[0].keys()) if stats else ["comparison"])
        w_.writeheader(); w_.writerows(stats)
    json.dump(dict(seeds=SEEDS, weathers=WEATHERS, n_boot=N_BOOT, holm=True,
                   test_access="once_per_configuration", results=out, statistics=stats,
                   disclaimer="未与同协议公开SOTA做完整对比前，不声称SOTA；CI跨零写证据不足"),
              open(os.path.join(OUT, "final_confirm_stats.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print(f"结果 -> {op}\n统计 -> {sp}（{len(stats)}项，已Holm）")


def main():
    ap = argparse.ArgumentParser(description="阶段四 最终确认")
    ap.add_argument("--candidates", default="C0,C0-log,C2")
    ap.add_argument("--seeds", default="42,123,2024")
    ap.add_argument("--force-reconfirm", action="store_true", help="谨慎：重评测试集须记异常台账")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        summarize([e.strip() for e in args.candidates.split(",")]); return
    cands = [e.strip() for e in args.candidates.split(",") if e.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    for e in cands:
        for s in seeds:
            for w in WEATHERS:
                try: eval_once(e, s, w, force=args.force_reconfirm)
                except RuntimeError as ex: print("[skip]", ex)
    summarize(cands)


if __name__ == "__main__":
    main()
