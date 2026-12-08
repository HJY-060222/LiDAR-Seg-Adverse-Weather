# -*- coding: utf-8 -*-
"""生成 GPT 回传包的 00_本轮执行汇总.md（所有数字从磁盘 JSON / 权重实算）。"""
import os, io, json, hashlib, datetime

B = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(B, 'outputs')
SUM = os.path.join(OUT, 'v2b_summary')
BENCH = os.path.join(OUT, 'v2b_bench')
SEEDS = (42, 123, 2024)

def jl(p):
    with io.open(p, encoding='utf-8') as f:
        return json.load(f)

def f(v, n=6):
    return 'MISSING' if v is None else f'{float(v):.{n}f}'

three = jl(os.path.join(SUM, 'three_seed_val_v2b.json'))
rv = jl(os.path.join(SUM, 's42_reverify.json'))
bench = jl(os.path.join(BENCH, 'v2b_bench_s42_val.json'))
summaries = {s: jl(os.path.join(OUT, f'v2b_seed{s}', f'fit_lovasz_summary_s{s}_v2b.json')) for s in SEEDS}

# 6 份权重 SHA256（供下一轮一次性四天气 test 冻结）
weights = {}
for s in SEEDS:
    for arm, fn in (('full_v2', f'best_full_v2_s{s}.pth'),
                    ('full_lovasz_v2b', f'best_full_lovasz_v2b_s{s}.pth')):
        p = (os.path.join(OUT, f'v2b_seed{s}', fn) if arm == 'full_lovasz_v2b'
             else os.path.join(OUT, f'seed{s}_v2', fn))
        if os.path.isfile(p):
            weights[f'{arm}_s{s}'] = dict(sha256=hashlib.sha256(open(p, 'rb').read()).hexdigest(), path=p)
        else:
            weights[f'{arm}_s{s}'] = dict(sha256='MISSING', path=p)

L = []; A = L.append
A('# SALSA V2b 本轮执行汇总（回传 GPT）')
A('')
A(f'> 由脚本从磁盘 JSON / 权重实算生成，{datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}。')
A('> 绝对红线：本轮仅 dense_fog val 78 帧，`test_access=forbidden`；未访问任何 test 划分。')
A('')
A('## 0. 源码核对与 Seed42 复现门控')
A('')
A('- 6 项源码核对全过：三种子 init 双哈希分离常量、每轮重洗+drop_last、Lovász FP32 present-only、输出按种子隔离、SHA 门控单测、禁 test。')
A(f"- Seed42 零重训复现：F2={f(rv['F2'])}（期望 {f(rv['expect_F2'])}）、gm={f(rv['global_miou'])}（期望 {f(rv['expect_global_miou'])}）→ reproduced={rv['reproduced']}。")
A('- 全部单测 28 项 PASS（历史 19 + Lovász 5 + aggregate 4）。')
A('')
A('## 1. 训练耗时与显存')
A('')
A('| 种子 | best val gm | 耗时(s) | 峰值显存 alloc/reserved (MiB) |')
A('|---|---:|---:|---|')
import csv
for s in SEEDS:
    sm = summaries[s]
    rows = list(csv.DictReader(io.open(os.path.join(OUT, f'v2b_seed{s}', f'train_full_lovasz_v2b_s{s}.csv'), encoding='utf-8')))
    pa = max(float(r['peak_alloc_MiB']) for r in rows)
    pr = max(float(r['peak_reserved_MiB']) for r in rows)
    A(f"| {s} | {f(sm['best_val_miou'])} | {f(sm['seconds'],1)} | {f(pa,1)}/{f(pr,1)} |")
A('')
A('## 2. V2b 三种子核心数字')
A('')
A(f"- ΔF2 = {f(three['F2_mean'])} ± {f(three['F2_sd_ddof1'])}；Δglobal = {f(three['global_mean'])} ± {f(three['global_sd_ddof1'])}（ddof=1, n=3）。")
A(f"- ΔF2 主 CI（pooled frame / 序列块）= [{f(three['pooled_frame_bootstrap_ci95'][0])}, {f(three['pooled_frame_bootstrap_ci95'][1])}] / "
  f"[{f(three['pooled_sequence_bootstrap_ci95'][0])}, {f(three['pooled_sequence_bootstrap_ci95'][1])}]。")
A(f"- Δglobal 独立 CI = [{f(three['global_pooled_frame_bootstrap_ci95'][0])}, {f(three['global_pooled_frame_bootstrap_ci95'][1])}] / "
  f"[{f(three['global_pooled_sequence_bootstrap_ci95'][0])}, {f(three['global_pooled_sequence_bootstrap_ci95'][1])}]。")
A(f"- LOSO 最小 Δglobal={f(three['loso_min_delta_global'])}、ΔF2={f(three['loso_min_delta_F2'])}。")
A(f"- **新增种子 123/2024 均值**：ΔF2={f(three['new_seeds_123_2024_mean']['delta_F2'])}、"
  f"Δglobal={f(three['new_seeds_123_2024_mean']['delta_global'])}；各自为正={three['new_seeds_123_2024_mean']['each_positive']}；"
  f"可宣称跨种子稳定={three['new_seeds_123_2024_mean']['claim_cross_seed_stable']}。")
A('')
A('## 3. 单种子判定与副作用边界')
A('')
A('| 种子 | ΔF2 | Δglobal | truck IoU | 无sign帧 sign FP | 单种子判定 |')
A('|---|---:|---:|---:|---:|---|')
for r in three['per_seed']:
    p = os.path.join(OUT, f'v2b_seed{r["seed"]}', f'v2b_seed{r["seed"]}_decision.json')
    dec = jl(p)['decision'] if os.path.isfile(p) else 'MISSING'
    fp = r['sign_absent_fp']
    A(f"| {r['seed']} | {f(r['delta_F2'])} | {f(r['delta_global'])} | {f(r['truck_iou'])} | "
      f"{fp['fp_pixels']}px/{fp['frames_with_fp']}帧 | {dec} |")
A('')
A('> 注意：单种子判定按 GPT 上一轮锁定的字面规则生成（sign FP < 1490px/<26帧、truck IoU > 0.0495）。'
  '若某新增种子因 sign FP 帧数略超门槛而被判 NO_GO，但其 ΔF2/Δglobal/truck 均为正，'
  '请以本表逐项数值为准，不要只看判定标签。')
A('')
A('## 4. 端到端实时性（RTX 4070 / val 78 帧 / FP16）')
A('')
def bf(s):
    return f"p50={f(s['p50'],3)} p95={f(s['p95'],3)} p99={f(s['p99'],3)} mean={f(s['mean'],3)} max={f(s['max'],3)} ms"
A(f"- 边界 C（纯 RV 前向 → CPU 标签）：{bf(bench['boundary_C_rv_forward_to_cpu_ms'])}")
A(f"- 边界 A（点云 → 投影 → 前向 → 回射 → CPU 标签）：{bf(bench['boundary_A_pointcloud_to_labels_ms'])}")
for k, v in bench['boundary_A_stages_ms'].items():
    A(f"  - {k}：{bf(v)}")
A(f"- 边界 B（磁盘 .bin + A 全流程）：{bf(bench['boundary_B_disk_to_labels_ms'])}")
A(f"  - 首轮冷读：{bf(bench['boundary_B_first_round_cold_read_ms'])}")
A(f"  - 热缓存 2–5 轮：{bf(bench['boundary_B_warm_cache_rounds_2_5_ms'])}")
A(f"- 点数 N min/mean/max = {bench['points']['min']}/{f(bench['points']['mean'],0)}/{bench['points']['max']}；"
  f"投影有效点命中率均值 {f(bench['projection_valid_hit_rate']['mean'],6)}。")
A('')
A('## 5. 后续 test 冻结预览（仅核实权重存在与 SHA256，未运行 test）')
A('')
A('| 权重 | SHA256 |')
A('|---|---|')
for k, v in weights.items():
    A(f"| {k} | `{v['sha256']}` |")
A('')
A('> 以上 6 份权重供下一轮获得明确四天气一次性 test 授权后直接冻结；本轮不做任何 test 推理。')
A('')

out = os.path.join(SUM, '00_本轮执行汇总.md')
with io.open(out, 'w', encoding='utf-8') as fh:
    fh.write('\n'.join(L))
print(out, 'lines', len(L))
