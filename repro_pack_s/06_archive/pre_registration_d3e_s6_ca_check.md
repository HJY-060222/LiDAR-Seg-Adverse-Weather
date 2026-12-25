# 预注册 d3e_s6_ca_check

- C/A自检:逐点比较C前向seg logits/argmax与A=SemanticOnly权重输出是否完全一致(C的backbone从A加载)
- C/B同口径:B从s78缓存取同seed dec分数,C前向一次;同种子/同帧/同点集/同聚合算AUPRC差与序列块CI
- 不再直接比0.656 vs 0.766(口径不同);不训练;B不重新前向;C每种子前向一次(玻尔允许补推理)
- 若C/A不一致报实现bug;阴性如实报

SHA-256: 2a3efe5f721284f0718e1c57c5c039b997077ec59dab93e72822577ba1f38e52
