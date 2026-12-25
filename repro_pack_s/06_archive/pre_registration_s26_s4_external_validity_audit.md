# 预注册 S26 s4_external_validity_audit

- 建议4 外部效度审计: 零训练零调参, 不重训任何 head; 目标域重训属独立 domain-adaptation 新任务
- Gate D 点身份: wads_T1_points.npz 与 wads_points.npz 逐点 y_active/y_accum/seq/frame/n/seq_names 全等
- 用 lock 独立复算 calibration/confirmation 点数/正例数/序列数, 新 confirmation 与旧12序列零交集
- 效度阶梯4层显式标注标签等价性/是否训练/是否调阈值/结论边界; 非等价物理雪压力测试≠semantic-decidability外部验证
- 主权方法: learned 0.7483 vs native3D DSOR 0.7281 写互补; Snowy Scenes T1 0.1646 更低如实保留; 承认 UIoU/AUIoU 先行
- 阴性/CI 跨零如实报; 不合并不同 WADS 实验为单一外部 AUPRC; 不声称公开预注册时间戳

SHA-256: eb193ca39ef1dfb6c688f6f1a7a9cce621b2370b2f2374cc91efea8a3739106a
