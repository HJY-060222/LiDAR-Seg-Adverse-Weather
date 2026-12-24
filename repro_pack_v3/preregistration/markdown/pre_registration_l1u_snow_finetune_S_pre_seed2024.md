# 预注册 L1-upgrade snow_finetune_S_pre_seed2024

- L1第1级 snow 微调: 唯一变化=主干 LiteUNet→ResASPPNet(ResNet+ASPP+SE,width48)
- 臂 S_pre: 强主干+KITTI源域初始化(预训练仅KITTI)
- 协议逐项对齐 step5/P2: snow_split 460/78/156, 5ch, CE(valid), 50ep/pat10/batch4/lr1e-3/wd1e-4/cosine
- 三 seed 42/123/2024; 逐 epoch 双指标(val semantic mIoU + val AUPRC/代理)与逐 epoch ckpt
- val 选模: S/S_pre=val semantic mIoU; B=val dec AUPRC(与 P2 完全一致); snow test 不参与选模
- joint(B) dec 头与 s39 DecidabilityNet 逐层相同(22->64->2), AUPRC/mIoU_OF 口径可比
- GPU 优化只改数值实现/访存; 不挑种子不放宽门槛; 阴性如实报

SHA-256: e89ac296a89b261d1806b2b9cb8db8c39aee53fc223a03675f7da31ef603721e
