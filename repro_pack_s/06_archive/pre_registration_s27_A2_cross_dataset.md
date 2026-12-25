# 预注册 S27 A2_cross_dataset

- A2 跨数据集 decidability 一致性汇总：纯读取既有结果 JSON，不重算、不手填数字
- 来源：s_paper_final_verified_numbers / u02_confirm / s3_4_wads_confirm / l2_03_c2_snowyscenes / s3_5_snowyscenes_T1 / s3_5_crossweather_T1
- 统一列：dataset / label_semantics / learned / best_zero_shot / delta / CI / verdict
- Snowy Scenes 与 WADS active-snow 显式标注为物理雪标签压力测试(非 STF invalid20 语义可判定性终测)
- T1 Snowy Scenes / 跨天气 fog/rain 为受限或负结果，verdict 如实写 limited / negative
- 产出统一 CSV + 森林图数据 JSON + 可选 PNG；数字零编造

SHA-256: 7cfd33643356d249e6769d6810c7ff04e67c194b93520dec32356661b5009ed3
