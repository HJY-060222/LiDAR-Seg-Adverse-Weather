# 预注册 L1-upgrade kitti_pretrain_seed2024

- L1第1级: KITTI 源域预训练 ResASPPNet(5ch range-view 强主干),替代原 LiteUNet(width32 DSConv)
- 现实约束: 无 MinkowskiEngine/torchsparse; 数据为 64x2048 RV 非体素, 不宣称 3D MinkUNet
- KITTI kitti_pretrain_split train19130/val4071; 标签 SemanticKITTI 官方 learning_map→0..19
- CE on valid(1..19), ignore=0; KITTI 无 invalid 类(与 snow 协议一致地不计 invalid)
- 仅 KITTI val mIoU 选模; snow test 不参与预训练/选模; 预注册先冻结
- 协议 batch4(8GB显存约束:实测batch16前向需11GB会换页卡顿, batch4峰值3.6GB)/lr1e-3/wd1e-4/cosine/epochs20/patience6; 仅改batch以适配显存, 学习率/优化器/选模口径不变
- 产出独立目录 04_runs/l1_backbone/pretrain_s*, 不覆盖 s13 既有 best.pth

SHA-256: d050ff27bbc05ae492717fa014afa0f3ff3406fbc40f1aa695b37f5b97c61ce8
