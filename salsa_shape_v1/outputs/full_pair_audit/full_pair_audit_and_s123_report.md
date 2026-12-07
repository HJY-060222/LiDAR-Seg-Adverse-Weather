# 方向十九 full_pair 序列集中度核查、源码审计与 Seed 123 验证报告

> 全部数值由脚本读盘实算；生成时间见产物时间戳。红线：未访问 test，未改既有资产，新产物仅写入 `outputs/full_pair_audit/`。

## Part 1 源码与产物回传

- 回传目录：`E:\大三\论文\Scratch_Experiment` → `outputs/full_pair_audit/audit_bundle/`
- 源码文件 19 个（含 .py 行数+SHA-256 见 manifest）
- 单测最近记录：OK

## Part 2 零重训深度复核（Seed 42）

- 协议：78 帧 FP32/batch=1/eval，权重键 full=140, full_pair=140；两者均无 shape_head=False/False
- 2.1 一致性：full=0.299590, full_pair=0.313771, Δ=0.014181；base_consistent=True
  - 任务书字面口径『gt[1:]>0』与历史口径『union>0』均列出。本数据上两者类数相同（gt=17, union=17）且 mIoU 完全一致 (0.299590)，故不存在口径分歧；一致性校验用 union>0 口径。
- 2.3 F1_gt_present: full=0.425062, pair=0.451591, Δ=0.026529, bootstrap95%=[0.012417,0.041722], 帧数 >/==/< = 52/0/26
- 2.3 F2_union_present: full=0.286581, pair=0.304054, Δ=0.017473, bootstrap95%=[0.003806,0.032210], 帧数 >/==/< = 46/0/32
- 2.4 门控：LOO 最小 Δglobal=0.010684 (≥0.005=True)；改善序列数=20；干净组反转=False；→ **ENTER_PART3**
- 排除 traffic-sign：-0.001434 归属 → shape_minus_full / delta_mean_per_class (实测 -0.001430)

## Part 3 Seed 123 验证

- 复评 full=0.292808, full_pair=0.322028, Δ=0.029220
- 3.4 判据：cond1 Δ≥0.005=True, cond2 frame>0=True, cond3 多序列=True → **ENTER_SEED_2024**

## 判读边界

- Part 2 门控决定能否进 Seed 123；Seed 123 的 3.4 判据决定是否补 2024。
- 双圈形状分支（shape/shape_ce）已正式 No-Go，本轮不补种子。
- 若 Seed 123 未通过，不临时改网络重跑，交 GPT 结合 Part 1 源码审阅重评路线。
