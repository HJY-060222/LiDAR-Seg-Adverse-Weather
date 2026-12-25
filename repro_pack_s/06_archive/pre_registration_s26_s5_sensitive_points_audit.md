# 预注册 S26 s5_sensitive_points_audit

- 建议5 敏感问题: 三层选择严格区分 L1 全数据 label-informed / L2 train+val test-label-free / L3 真 label-free 几何
- L3 只读 rangeview 的 range/intensity/mask, 绝不读 label/snow; 8 个无标签传感器统计量预先固定, 不事后挑有利指标
- 术语: label-free audit 应改为 test-label-free retrospective audit; L2 仍用 train/val invalid labels
- 5.2 C-frozen 反超收窄: 系统级(原生底图) vs 同语义底图配对, 并查全阈值网格是否依赖单一阈值
- 阴性/CI 跨零如实报; 若雪在无标签指标上不稳定居首则保留 exploratory label-informed framing

SHA-256: d56772e2d160d5e3db700d5eeeb80075f7b0669fda6584111ef8fb74e0946871
