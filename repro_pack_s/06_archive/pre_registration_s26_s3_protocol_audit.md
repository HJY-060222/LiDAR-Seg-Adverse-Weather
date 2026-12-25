# 预注册 S26 s3_protocol_audit

- 建议3 评估协议审计: 3.1 完整 val/test threshold grid + tau0.5 vs 0.6 配对 74-block 差(不用CI宽度代替检验)
- 3.2 C-frozen 系统级(原生底图) vs 同语义底图配对; 同底图结果为因果对比基准, 不越界声称解耦普遍优于联合
- 3.3 74/69 统一: 预先固定 zero-union 类 IoU=0 计入19类均值(与官方 miou_of_from_cm 一致); 逐序列 20x20 CM
- 3.3 分开报告 pooled 74-block / sequence-macro 74-block / 69(invalid-positive) 条件分析
- 3.4 reliability diagram: 15 等频 bin, before/after 温度缩放, val/test 分开, T 只在 val 拟合, test 仅诊断
- 唯一指标来源 d3e_common.C; bootstrap 74 序列块 seed=20261215 10000; 阴性/CI 跨零如实报

SHA-256: 27ccdf6f6f5f4437f51fa656fa8e63ee65875629281515144b9ec3f127bed92c
