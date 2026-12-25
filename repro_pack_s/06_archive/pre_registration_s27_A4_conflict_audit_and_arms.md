# 预注册 S27 A4_conflict_audit_and_arms

- A4 GPU 梯度冲突机制审计 + 新增两组对照臂(cgpcgrad / gradnorm)，沿用 L3 协议逐项一致
- 唯一变量=共享参数上 l_seg 与 l_dec 的梯度处理方式；batch=4, 50ep, patience10, lr1e-3, AdamW wd1e-4, cosine, bf16 AMP, TF32
- cgpcgrad = conflict-gated PCGrad：仅当共享参数全局余弦 cos(g_s,g_d) < 0 时才做逐参数投影，否则直接求和；门控阈值 tau_gate=0.0 为预注册固定常量(避免无冲突 batch 的无谓投影扰动)，不涉及任何 test 调参
- gradnorm = 范数归一化后按固定权重 0.5/0.5 求和(尺度对齐到 joint 全局梯度范数，排除单纯 loss 尺度/权重差异)，非原版 GradNorm，须如实命名为 norm-balanced sum
- 机制审计：逐 batch 记录 cos(g_s,g_d)、冲突 batch 比例(cos<0)、||g_s||/||g_d||，按 epoch 聚合分位数
- 三 seed 42/123/2024；选模统一用 val AUPRC(与 L3 四臂一致)，绝不用 test 调；
- 预注册先冻结；若新门控不优于既有 PCGrad 或 CI 跨零，按 No-Go 保留既有结果，不追阳性
- 独立 run 目录 04_runs/step27_sensors_push，零删除零覆盖既有 l3_method run

SHA-256: e17f615d08a31cc07bf58e6dc928a22de7386f7626e0a61e22b8e860362b46ae
