# -*- coding: utf-8 -*-
"""s33 门2 批量评估驱动：按 06_archive/gate2_eval_plan.json 对每个 run×test_weather 调 s08。

- 默认跳过已评估配置（s08 自带 --force 守卫），只补未评的；
- 传 --force 强制全部重评（慎用，破坏"每配置只评一次"协议）。
用法：
  python s33_eval_gate2.py            # 增量评估（跳过已评）
  python s33_eval_gate2.py --force    # 全部重评
"""
import os, sys, json, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("EXP_ROOT", os.environ.get("PROJECT_ROOT", os.path.dirname(HERE)))
PLAN = os.path.join(ROOT, "06_archive", "gate2_eval_plan.json")
PY = sys.executable


def main():
    force = "--force" in sys.argv[1:]
    if not os.path.exists(PLAN):
        print(f"缺评估计划: {PLAN}（先跑一次 s27 生成）")
        sys.exit(1)
    plan = json.load(open(PLAN, encoding="utf-8"))
    # 补齐 s23(SALSA)/s17(HEAVY 容量对照)——它们不在 s27 的评估计划里
    for exp in ("SALSA", "HEAVY"):
        for seed in (42, 123, 2024):
            run_name = f"{exp}_s{seed}"
            if os.path.isdir(os.path.join(ROOT, "04_runs", run_name)) and run_name not in plan:
                plan[run_name] = {"train_weathers": ["dense_fog"],
                                  "test_weathers": ["dense_fog", "snow", "rain", "light_fog"]}
    total = sum(len(v["test_weathers"]) for v in plan.values())
    done = 0
    ok = fail = 0
    for run_name, info in plan.items():
        if "_s" not in run_name:
            print(f"[skip] 无法解析 run 名: {run_name}")
            continue
        exp_id, seed = run_name.rsplit("_s", 1)
        try:
            seed = int(seed)
        except ValueError:
            print(f"[skip] seed 非整数: {run_name}")
            continue
        for w in info["test_weathers"]:
            cmd = [PY, os.path.join(HERE, "s08_eval.py"),
                   "--exp_id", exp_id, "--seed", str(seed), "--test_weather", w]
            if force:
                cmd.append("--force")
            done += 1
            print(f"\n[进度 {done}/{total}] [eval] {run_name} -> {w}")
            r = subprocess.run(cmd, cwd=HERE)
            if r.returncode == 0:
                ok += 1
            else:
                fail += 1
                print(f"  [fail] {run_name} {w} exit={r.returncode}")
    print(f"\n评估完成: ok={ok} fail={fail}")
    if fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
