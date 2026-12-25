# 预注册 S26 s2_3_arms_table

- S2-3 零训练: 全部数字来自既有 l1_01_eval_compare.json / backbone_paired.json / backbone_ledger.json
- 缺字段如实标 not_evaluated, 绝不编造或跨口径拼接; 语义 mIoU 与 dec AUPRC 分列不混写
- new_B checkpoint 选轮在 softmax 修正前, 正文保留一句中性说明
- BCE 元话语审计: 统计 not comparable / deprecated / pre-correction 在正文出现处数(仅报告, 不自动删改)

SHA-256: 51d5fe63c35dc284958deef21a8748dcc3e5af2618b0fb7d6d2e81cf5cbb5046
