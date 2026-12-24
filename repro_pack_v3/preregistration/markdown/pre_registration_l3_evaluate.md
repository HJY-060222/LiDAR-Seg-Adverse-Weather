# 预注册 L3 evaluate

- L3第3级 snow test 配对评估: 各方法 best.pth(val AUPRC 选模)只前向一次
- 逐帧 valid semantic mIoU 按序列块 bootstrap(74序列) 配对比较手术臂 vs joint
- H1: 手术臂 semantic mIoU − joint > 0(语义损害修复); H2: AUPRC 不降; 对照与 P2 B 臂一致
- 预注册先SHA-256冻结; test不调阈值不挑种子; CI跨零如实报证据不足; 阴性如实报

SHA-256: 4439e56a1835eca1015103d08d3b0cb8cefb9a882ddaa7a774974000e5924ffa
