# -*- coding: utf-8 -*-
"""s27 门2核心矩阵统一训练队列（玻尔 2026-12-03「阴性保底稿最小完整实验矩阵」）。

【定位】
  阴性论文封箱前，在新数据管线（s02 重投影 + s03 官方划分）下统一重跑核心配置，
  全部统一：数据划分 / 50 epoch + patience=10 / batch=32 / lr=1e-4 / 三种子 42,123,2024 /
  同一评估脚本（s08）/ 无 KITTI 预训练（消除混杂，保底稿矩阵不带预训练）。
  PUB1(SALSA, s23) 与 CAP10x(s17) 为显存约束例外：batch=8，其余协议一致，台账已登记。

【矩阵】（每个配置 × 3 种子）
  主方向（dense_fog 训练）：
    B1   原始输入纯分割基线            = B1_KW
    B2c  两阶段统计滤波（修正口径）     = B1_KW + prefilter
    B3   学习型点级去噪（真实雪标注）   = denoise_head
    B5   几何点丢弃增强                = B1_KW + aug
    O1   完整旧联合配置                = O1_KW
    A8   去 WADS 变体                  = A8_KW
    M01  无WADS+副头+无加权（新增）    = O1_KW - wads - conf_weight
    A1   有WADS+无副头                 = B1_KW + wads
    A2   有WADS+副头+无加权            = O1_KW - conf_weight
    A3   仿真增强                      = A3_KW
  4×4 跨天气矩阵补充（B1/O1 在 snow/rain/light_fog 上训练）：
    B1snow B1rain B1lightfog / O1snow O1rain O1lightfog
  A7（旧伪标签路线）为抽检项：若 02_processed/pseudolabel 不存在则自动跳过并记日志。

【安全】已存在的 run 目录不 rmtree，自动移至 06_archive/pre_gate2_<时间戳>/，旧结果全程可追溯。
【断点续跑】进度存 .progress_s27.json，中断后重跑同一命令自动从下一个任务继续。

用法：
  python s27_gate2_queue.py              # 跑下一个未完成 job（增量）
  python s27_gate2_queue.py --all        # 顺序跑完全部（夜间挂这个）
  python s27_gate2_queue.py --list       # 只打印任务清单
"""
import os, sys, json, shutil, time, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = os.path.join(ROOT, "04_runs")
PROG = os.path.join(HERE, ".progress_s27.json")
ARCH = os.path.join(ROOT, "06_archive")
sys.path.insert(0, HERE)

from s14_joint_train import (JOBS as _OLD, train_v2, B1_KW, O1_KW, A3_KW, A8_KW,
                             SEEDS, STF_WEATHERS)

WADS_RATIO = 2.0 / 3.0

M01_KW = dict(O1_KW, use_wads=False, use_conf_weight=False)      # 玻尔新增关键消融
A1_KW  = dict(B1_KW, use_wads=True, wads_ratio=WADS_RATIO)       # 有WADS、无副头、无加权
A2_KW  = dict(O1_KW, use_conf_weight=False)                      # 有WADS、有副头、无加权
B3_KW  = dict(use_denoise_head=True, use_conf_weight=False,
              use_pseudo=False, use_wads=False)                  # 学习型去噪（真实雪标注监督）
B2C_KW = dict(B1_KW, prefilter=True)                             # 修正后两阶段统计滤波
B5_KW  = dict(B1_KW, aug=True)                                   # 几何点丢弃（10%均匀像素丢弃）

EVAL_WEATHERS = ["dense_fog", "snow", "rain", "light_fog"]

def build_jobs():
    jobs = []
    core = [("B1", B1_KW), ("B2c", B2C_KW), ("B3", B3_KW), ("B5", B5_KW),
            ("O1", O1_KW), ("A8", A8_KW), ("M01", M01_KW),
            ("A1", A1_KW), ("A2", A2_KW), ("A3", A3_KW)]
    for name, kw in core:
        for seed in SEEDS:
            # 核心矩阵：dense_fog 训练 → 四天气测试（主结果 dense_fog + 跨天气 snow/rain/light_fog）
            jobs.append((name, ["dense_fog"], kw, seed, EVAL_WEATHERS))
    # 4×4 跨天气矩阵：B1/O1 × snow/rain/light_fog 训练 → dense_fog 测试（反向跨天气）
    for w in ("snow", "rain", "light_fog"):
        for seed in SEEDS:
            jobs.append((f"B1{w}", [w], B1_KW, seed, ["dense_fog"]))
        for seed in SEEDS:
            jobs.append((f"O1{w}", [w], O1_KW, seed, ["dense_fog"]))
    return jobs

def write_eval_plan(jobs):
    """落盘评估计划：每个 run 训练完后应评估哪些测试天气（防止跨天气错配）。"""
    plan = {}
    for name, weathers, kw, seed, eval_ws in jobs:
        plan[f"{name}_s{seed}"] = {"train_weathers": weathers, "test_weathers": eval_ws}
    out = os.path.join(ARCH, "gate2_eval_plan.json")
    json.dump(plan, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"评估计划已落盘 → {out}（每个 run 的 test_weathers 已绑定）")
    return out

def archive_existing(run_dir, tag):
    """已存在目录→归档，绝不 rmtree（用户规则：不留备份的反面=不静默销毁证据）。"""
    if not os.path.isdir(run_dir):
        return
    dst_root = os.path.join(ARCH, f"pre_gate2_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(dst_root, exist_ok=True)
    dst = os.path.join(dst_root, os.path.basename(run_dir) + f"_{tag}")
    shutil.move(run_dir, dst)
    print(f"  [归档] {run_dir} -> {dst}")

def load_progress():
    if os.path.exists(PROG):
        return json.load(open(PROG)).get("next", 0)
    return 0

def save_progress(n):
    json.dump({"next": n}, open(PROG, "w"))

def main():
    import argparse
    ap = argparse.ArgumentParser(description="门2核心矩阵训练队列")
    ap.add_argument("--all", action="store_true", help="顺序跑完全部")
    ap.add_argument("--list", action="store_true", help="只打印任务清单")
    args = ap.parse_args()

    jobs = build_jobs()
    if args.list:
        for i, (name, w, kw, seed, ev) in enumerate(jobs):
            print(f"{i:3d}  {name:14s} s{seed:<5d} train={w}  test={ev}")
        print(f"\n共 {len(jobs)} 个 job（另需手动跑 s23 SALSA、s17 CAP10x 三种子）")
        return

    write_eval_plan(jobs)

    nxt = load_progress()
    if not args.all:
        jobs = jobs[nxt:nxt + 1]
        start = nxt
    else:
        start = nxt
        jobs = jobs[nxt:]

    for k, (name, weathers, kw, seed, eval_ws) in enumerate(jobs):
        idx = start + k
        pseudo_ok = not (name == "A7")  # A7 为抽检项，本队列不强制
        if not pseudo_ok:
            print(f"[{idx}] {name}_s{seed} 跳过（A7 伪标签路线为抽检项）")
            save_progress(idx + 1)
            continue
        print(f"\n==== 门2 job {idx+1}（全局第 {idx} 项起）: {name}_s{seed} ====")
        archive_existing(os.path.join(RUNS, f"{name}_s{seed}"), tag=f"job{idx}")
        _t0 = time.time()
        best = train_v2(name, seed, "single", weathers, kw, use_pretrained=False)
        _mins = (time.time() - _t0) / 60
        print(f"[进度 {k+1}/{len(jobs)}] {name}_s{seed} 完成: best_val={best:.4f} 耗时={_mins:.1f}min")
        save_progress(idx + 1)

    print(f"\n==== LiteUNet 矩阵完成。接下来（显存例外 batch=8，台账已登记）：")
    print(f"  python s23_train_method_baseline.py --all   # PUB1 SALSA 三种子")
    print(f"  python s17_train_heavy_baseline.py --all    # CAP10x 容量对照三种子（可选）")

if __name__ == "__main__":
    main()
