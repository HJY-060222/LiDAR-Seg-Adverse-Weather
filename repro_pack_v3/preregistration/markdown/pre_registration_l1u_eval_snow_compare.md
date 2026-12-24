# 预注册 L1-upgrade eval_snow_compare

- L1第1级评估: snow test(156帧/74序列)每配置只前向一次, val 选 epoch/阈值, 不碰 test
- 配对: old_S(P2 S臂 LiteUNet) / old_B(step5 B臂 LiteUNet+dec) vs new_S/new_Spre/new_B(ResASPPNet)
- 逐帧 valid semantic mIoU(19类,invalid/ignore不计) → 帧名前缀74序列聚合 → 配对 bootstrap(seed=20261221)
- 主指标=配对 ΔmIoU 及 95%CI; CI下界<=0 标证据不足; AUPRC/mIoU_OF 同口径并列报告
- 边界声明: 5ch RV 低于完整3D点云, 不宣称达到3D SOTA 45-55 mIoU; 阴性如实报,不挑种子

SHA-256: b907d9c6d3da5d3f312bf113fa44c4989c67a31e91896c4473272d4956008f97
