# 预注册 S27 A1_safety_gate

- A1 拒识→下游安全效用：零训练，复用既有 T1_points_test.npz 与 ce_points_test.npz（6900443 点/74 序列）
- 阈值沿用 validation 冻结值：T1 tau=0.40，LiteUNet CE tau=0.60；不重新在 test 上选阈值
- 主终点：invalid 幻觉率变化(hallucination_rate)、安全关键类(1..8)错分变化(safety_critical_error)、valid 保留率、mIoU_OF 回归校验
- hallucination_rate = invalid(y==20) 点中被赋有效类(1..19)的比例，regression 口径
- 每终点按 74 序列块配对 bootstrap 10000 次(seed 20261215)；CI 跨零记证据不足；阴性如实报
- mIoU_OF 用 X.cm_metrics 口径，须回归校验 T1 no_reject=0.270216 / gated=0.288035 / delta≈+0.017819
- 不新造指标，不改口径；物理雪标签与 STF invalid20 的非等价性在报告中保留

SHA-256: cf13b15e2edd4514151955b980712ee23cd775d3dd1c8291d714f70fb16f42c0
