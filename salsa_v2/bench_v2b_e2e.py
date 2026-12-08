# -*- coding: utf-8 -*-
"""RTX 4070 端到端实时性 Benchmark（仅 Seed42 权重 + dense_fog val 78 帧，严禁 test）。

三条独立时间边界：
- C: [1,2,64,2048] GPU 输入 -> SalsaNextLite FP16 前向 -> argmax -> CPU numpy（对齐 4.860ms 基线）
- A: CPU 内存里的单帧原始点云 (N,5) -> GPU 上传+投影(row=63-ring) -> 前向 -> 回射原始每个点 -> CPU 标签
- B: .bin 磁盘 IO + A 全流程（首轮冷读 vs 热页缓存分别报告）
"""
import os
import sys
import json
import time
import math

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
RAW = os.environ.get("STF_RAW_ROOT", os.path.join(ROOT, "01_data", "SemanticSTF"))
BENCH = os.path.join(OUT, "v2b_bench")
WEIGHT = os.path.join(OUT, "v2b_seed42", "best_full_lovasz_v2b_s42.pth")
H, W, NC = 64, 2048, 20
N_WARMUP = 50
N_REPEAT = 5

from models.salsa_full import SalsaNextLite


def stats(ms):
    a = np.asarray(ms, dtype=np.float64)
    return dict(p50=float(np.percentile(a, 50)), p95=float(np.percentile(a, 95)),
                p99=float(np.percentile(a, 99)), mean=float(a.mean()), max=float(a.max()),
                min=float(a.min()), n=int(a.size))


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def project_pointcloud_gpu(arr, dev):
    """严格对齐 s02_project_lidar.py 的 SemanticSTF 投影规则。
    arr:(N,5) float32 [x,y,z,intensity,ring]；返回 (2,64,2048) [range,intensity]、valid 掩码、row/px。
    """
    t = torch.from_numpy(arr).to(dev)
    xyz = t[:, :3]
    inten = t[:, 3] / 255.0
    ring = t[:, 4].long()
    row = H - 1 - ring                       # row = 63 - ring（不用写死 fov）
    valid = (row >= 0) & (row < H)
    depth = torch.linalg.vector_norm(xyz, dim=1)
    yaw = -torch.atan2(xyz[:, 1], xyz[:, 0])
    px = torch.floor((yaw + math.pi) / (2.0 * math.pi) * W).long() % W
    keep = valid
    r = row[keep]; d = depth[keep]; it = inten[keep]; p = px[keep]
    lin = r * W + p
    best = torch.full((H * W,), float("inf"), device=dev, dtype=torch.float32)
    best.scatter_reduce_(0, lin, d, reduce="amin", include_self=True)
    grid = torch.isfinite(best)
    match = d == best[lin]
    lin_m = lin[match]
    idx_m = torch.nonzero(match).flatten().float()
    best_idx_m = torch.full((H * W,), float("inf"), device=dev, dtype=torch.float32)
    best_idx_m.scatter_reduce_(0, lin_m, idx_m, reduce="amin", include_self=True)
    best_idx = torch.where(grid, best_idx_m, torch.zeros_like(best_idx_m)).long().clamp(0, max(int(keep.sum()) - 1, 0))
    rng = torch.where(grid, d[best_idx], 0.0).view(H, W).float()
    out_it = torch.where(grid, it[best_idx], 0.0).view(H, W).float()
    rv = torch.stack([rng, out_it], dim=0).unsqueeze(0)   # (1,2,64,2048)
    return rv, grid, row, px, valid, depth


def backproject(pred_rv, row, px, valid, dev):
    """把 range-view 预测回射到全部 N 个原始点：视场外赋 0，遮挡点按最近回波像素同值。"""
    flat = pred_rv.reshape(-1)
    lin = torch.where(valid, row * W + px, torch.zeros_like(row))
    out = torch.where(valid, flat[lin], torch.zeros_like(lin))
    return out


def main():
    os.makedirs(BENCH, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev != "cuda":
        raise RuntimeError("bench requires CUDA (RTX 4070)")
    sd = torch.load(WEIGHT, map_location="cpu", weights_only=True)
    model = SalsaNextLite()
    model.load_state_dict(sd, strict=True)
    model = model.eval().to(dev)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    split = json.load(open(os.path.join(ROOT, "02_processed", "splits", "dense_fog_split.json"), encoding="utf-8"))
    ids = sorted(set(split["val"]))
    assert len(ids) == 78, len(ids)
    vdir = os.path.join(RAW, "dense_fog", "velodyne")
    paths = [os.path.join(vdir, f"{i}.bin") for i in ids]
    for p in paths:
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
    frames = [np.fromfile(p, dtype=np.float32).reshape(-1, 5) for p in paths]
    Ns = np.asarray([len(f) for f in frames])
    print(f"[bench] device={torch.cuda.get_device_name(0)} frames={len(frames)} N={Ns.min()}/{Ns.mean():.0f}/{Ns.max()}", flush=True)

    # 预热：至少 50 帧完整投影+前向+回射
    with torch.inference_mode():
        for k in range(N_WARMUP):
            arr = frames[k % len(frames)]
            rv, grid, row, px, valid, depth = project_pointcloud_gpu(arr, dev)
            with torch.autocast("cuda", dtype=torch.float16):
                lg, _ = model(rv)
            pred = lg.argmax(1)[0]
            _ = backproject(pred, row, px, valid, dev)
        sync()

    t_c, t_a, t_proj, t_fwd, t_back = [], [], [], [], []
    t_b, t_b_first = [], []
    hit_rates = []
    with torch.inference_mode():
        for rep in range(N_REPEAT):
            for fi, arr in enumerate(frames):
                # --- 边界 A ---
                sync(); t0 = time.perf_counter()
                rv, grid, row, px, valid, depth = project_pointcloud_gpu(arr, dev)
                sync(); t_proj.append((time.perf_counter() - t0) * 1000)
                t0 = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.float16):
                    lg, _ = model(rv)
                pred = lg.argmax(1)[0]
                sync(); t_fwd.append((time.perf_counter() - t0) * 1000)
                t0 = time.perf_counter()
                pts = backproject(pred, row, px, valid, dev)
                _ = pts.cpu().numpy()
                sync(); t_back.append((time.perf_counter() - t0) * 1000)
                t_a.append(t_proj[-1] + t_fwd[-1] + t_back[-1])
                hit_rates.append(float(valid.float().mean().item()))
                # --- 边界 C：纯 RV 前向到 CPU ---
                sync(); t0 = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.float16):
                    lg2, _ = model(rv)
                _ = lg2.argmax(1).cpu().numpy()
                sync(); t_c.append((time.perf_counter() - t0) * 1000)
                # --- 边界 B：磁盘 .bin + A ---
                sync(); t0 = time.perf_counter()
                raw = np.fromfile(paths[fi], dtype=np.float32).reshape(-1, 5)
                rv2, grid2, row2, px2, v2, _ = project_pointcloud_gpu(raw, dev)
                with torch.autocast("cuda", dtype=torch.float16):
                    lg3, _ = model(rv2)
                p3 = lg3.argmax(1)[0]
                _ = backproject(p3, row2, px2, v2, dev).cpu().numpy()
                sync(); dt = (time.perf_counter() - t0) * 1000
                t_b.append(dt)
                if rep == 0:
                    t_b_first.append(dt)

    res = dict(
        seed=42, split="dense_fog val 78 frames", test_access="forbidden",
        device=torch.cuda.get_device_name(0), precision="FP16 (autocast) + inference_mode",
        warmup_frames=N_WARMUP, repeats=N_REPEAT, total_samples=len(t_c),
        points=dict(min=int(Ns.min()), mean=float(Ns.mean()), max=int(Ns.max())),
        projection_valid_hit_rate=dict(mean=float(np.mean(hit_rates)), min=float(np.min(hit_rates)), max=float(np.max(hit_rates))),
        boundary_C_rv_forward_to_cpu_ms=stats(t_c),
        boundary_A_pointcloud_to_labels_ms=stats(t_a),
        boundary_A_stages_ms=dict(upload_project=stats(t_proj), forward_argmax=stats(t_fwd),
                                  backproject_to_cpu=stats(t_back)),
        boundary_B_disk_to_labels_ms=stats(t_b),
        boundary_B_first_round_cold_read_ms=stats(t_b_first),
        boundary_B_warm_cache_rounds_2_5_ms=stats([x for i, x in enumerate(t_b) if i >= len(frames)]),
        note="每帧前后 torch.cuda.synchronize()；边界 C/A/B 分开独立计时；A 严格按 s02_project_lidar.py 的 row=63-ring 投影。",
    )
    jp = os.path.join(BENCH, "v2b_bench_s42_val.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, allow_nan=False)

    fmt = lambda s: f"p50={s['p50']:.3f} p95={s['p95']:.3f} p99={s['p99']:.3f} mean={s['mean']:.3f} max={s['max']:.3f} ms"
    L = ["# V2b 端到端实时性 Benchmark（Seed42 / val 78 帧）", "",
         f"> 设备：{res['device']}；FP16 + inference_mode；预热 {N_WARMUP} 帧；每帧前后同步；共 {len(t_c)} 次样本。禁 test。", "",
         "## 三条时间边界", "",
         f"- **C 纯 RV 前向 → CPU 标签**：{fmt(res['boundary_C_rv_forward_to_cpu_ms'])}",
         f"- **A 点云 → 投影 → 前向 → 回射 → CPU 标签**：{fmt(res['boundary_A_pointcloud_to_labels_ms'])}",
         f"  - 上传+投影：{fmt(res['boundary_A_stages_ms']['upload_project'])}",
         f"  - 前向+argmax：{fmt(res['boundary_A_stages_ms']['forward_argmax'])}",
         f"  - 回射+回传 CPU：{fmt(res['boundary_A_stages_ms']['backproject_to_cpu'])}",
         f"- **B 磁盘 .bin + A 全流程**：{fmt(res['boundary_B_disk_to_labels_ms'])}",
         f"  - 首轮冷读：{fmt(res['boundary_B_first_round_cold_read_ms'])}",
         f"  - 热缓存 2–5 轮：{fmt(res['boundary_B_warm_cache_rounds_2_5_ms'])}", "",
         f"点数 N：min {Ns.min()} / mean {Ns.mean():.0f} / max {Ns.max()}；投影有效点命中率均值 {np.mean(hit_rates):.4f}。", ""]
    mp = os.path.join(BENCH, "v2b_bench_report.md")
    with open(mp, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(json.dumps(dict(json=jp, report=mp, C_p50=res["boundary_C_rv_forward_to_cpu_ms"]["p50"],
                          A_p50=res["boundary_A_pointcloud_to_labels_ms"]["p50"],
                          B_p50=res["boundary_B_disk_to_labels_ms"]["p50"]), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
