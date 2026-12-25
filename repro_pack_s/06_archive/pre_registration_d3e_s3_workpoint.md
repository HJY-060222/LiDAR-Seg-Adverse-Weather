# 预注册 d3e_s3_workpoint

- 补齐源阈值0.3223与WADS重校准阈值0.4140的完整工作点:active recall/precision/valid-point FPR/coverage/实际FPR
- 目标重校准严格序列划分:前一半WADS序列(val)选阈值@FPR5%,后一半独立序列(test)评一次,不在同一批点既选又评
- 负例=mask内非active-snow(110)点,含accumulated(111)与背景;口径如实标注
- accumulated技术核验:检查110/111标签计数、point_idx有效比例、映射110/111->0是否正确,排除投影对齐故障
- 若技术无误,accumulated召回0.0207写'对堆积雪外部迁移失败',不事后排除
- 零训练,WADS前向一次复用d3e_s3口径

SHA-256: d082a3cb2b8b9dcc28f105513358ffd7ad6c6f61464c9784c36b5f78a7b5a95e
