# 预注册 L4 evaluate_v2

- L4第4级 snow test最终评估: 各seed best.pth(val语义mIoU选模)只前向一次
- 逐点19类valid semantic mIoU/invalid判定AUPRC与recall@FPR0.05/open-set mIoU_OF, 与全稿逐行同口径
- 74序列块bootstrap CI(按帧名前缀分组, 与L1/P2/L3一致); 目标mIoU45-55为期望非承诺, 达不到如实报
- 零结果期重冻v2预算(voxel0.10/base16), 评估口径与v1一致; 预注册先冻结; test不调阈值不挑种子; 阴性与CI跨零如实报

SHA-256: 9a0f9f182b45ba6a2d2cb07ed28262c9106c3773d205d1432159c6daacdd401c
