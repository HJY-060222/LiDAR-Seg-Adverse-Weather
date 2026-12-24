# 预注册 L4 finetune_snow_s123_v2

- L4第4级-step2 SemanticSTF snow微调(加载KITTI预训练seg权重, seg+dec联合)
- 协议: voxel0.10m, 21类头(0ignore/1..19/20invalid), 3D稀疏UNet base16, snow train460/val78/test156
- seg CE on 1..20(ignore0) + dec 2类CE(invalid正类, 掩码1..20), 30ep/patience8/batch2/lr5e-4/AdamW wd1e-4
- 双指标逐epoch记录val语义mIoU与val invalid判定AUPRC; 选模统一用val语义mIoU; test仅最终评估一次
- 零结果期重冻v2预算(v1 voxel0.05/base32在8GB卡单ep~56min显存贴顶不现实); 原始v1预注册原样留痕
- 预注册先冻结; 阴性与CI跨零如实报; 目标mIoU45-55为期望非承诺; 独立目录不覆盖旧run

SHA-256: 236e6207b71cb899020582bb5609d324e49581500f21553815c152d40d449ba2
