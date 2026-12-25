# 预注册 S27 A5_evaluate_arms

- A5 新臂 snow test 配对评估：各臂 best.pth(val AUPRC 选模)在 test(156帧/74序列)只前向一次
- 逐帧 valid semantic mIoU 按 74 序列块 bootstrap 配对比较 cgpcgrad/gradnorm vs joint/pcgrad
- H1: 手术臂 semantic mIoU - joint > 0；H2: AUPRC 不降；判据与 L3 l3_01_evaluate.py 逐行同口径
- 既有 joint/pcgrad 结果直接复用 l3_01_eval_compare.json（不重跑既有 run，避免二次 test 暴露）
- CI 跨零记证据不足；阴性如实报；不挑种子、不调阈值

SHA-256: 4c5d9f822eafedb2c81d4a08ca5184bba52d4338a1f656d36d0c593adf2e9ab0
