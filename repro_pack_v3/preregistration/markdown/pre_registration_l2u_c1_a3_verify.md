# 预注册 L2-external c1_a3_verify

- C1 A3 核验仅抽 SemanticSTF snow train/val 30 帧(固定seed=20261223)，不碰 snow test
- 统计 invalid(20) vs 有效类(1-19) 的几何画像(log_range/intensity/height/rel/density)四分位
- 同步 RGB 图像已清理，无法人工视觉核验构成；invalid(20) 维持'标注者判定的不可靠点'，不宣称雪花真值
- snow test 判定与语义指标直接引用 L1 l1_01_eval_compare.json（零新前向，严守 test-once）
- 阴性或画像混杂如实报；标签映射表与缺口进附录
