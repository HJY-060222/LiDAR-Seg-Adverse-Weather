# 预注册 L4 pretrain_kitti_s2024_v2

- L4第4级-step1 SemanticKITTI源域预训练(真3D稀疏卷积spconv-cu118,替代不兼容torch2.7的MinkowskiEngine)
- 协议: voxel0.10m, COORS_RANGE裁剪, 每体素多数投票标签, 21类头(0ignore/1..19有效/20invalid), 3D稀疏UNet base16
- 预训练seg_only: CE on 1..19(KITTI无invalid), ignore=0; 预算train1500/val400帧, 8ep/batch2/lr1e-3/AdamW wd1e-4
- 仅KITTI val(序列08)逐点19类valid semantic mIoU选模; snow test不参与预训练/选模; 预注册先冻结
- 零结果期重冻v2预算(v1 voxel0.05/base32/train4000/val800实测单ep~56min显存7.88/8GB全链路26+h不现实); 原始v1预注册原样留痕
- 目标mIoU45-55为期望非承诺; 实现差异(spconv vs MinkowskiEngine)与预算重冻在论文方法节如实披露

SHA-256: c9640868d6c4c697f3d81a580bb390a111f3a2b044e5f4be6cad22a3088f19f2
