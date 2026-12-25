# 预注册 d3e_s6_cb_pooled_ci_precise

- C/B同估计对象pooled AUPRC差：每次有放回抽24个seqname块，合并点后重算全局pooled AUPRC差
- bootstrap=10000，percentile 95% CI；随机种子42；SeedSequence spawn保证可复现
- 保存每种子的全部bootstrap差值、逐序列支持量和汇总CSV
- 复用已落盘逐点分数，不重新前向，不改变模型、阈值或点集
- 线程池16并发加速(argsort释放GIL)，统计口径与串行一致

SHA-256: fabb48d16e2aa267eb51cdbdab112097bced6d26cadd9228de1a88103e0c8b50
