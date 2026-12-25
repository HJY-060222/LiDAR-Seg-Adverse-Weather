# MAIN_PROTOCOL_V3（S 级主协议冻结）

创建时间：2026-12-24T21:03:39

## 主系统 T1
- new_Spre (ResASPPNet width48, KITTI pretrain + snow finetune, semantic-only)
- independent decidability head (22->64->2, 1x1), trained with backbone & semantic head frozen
- T1 pred must equal T2(new_Spre) pred pointwise: max diff == 0.0

## 训练与选模
- seeds: [42, 123, 2024]
- loss: two-logit softmax CE
- lambda_sem: 1
- lambda_dec: 1
- optimizer: AdamW lr=1e-3 wd=1e-4
- scheduler: CosineAnnealingLR(T_max=50)
- epochs: 50
- patience: 10
- batch: 4
- selection: T1/T3/T4=val AUPRC; T2=val mIoU

## 阈值与 estimand
- 阈值网格: [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
- 冻结规则: val pooled mIoU_OF max, tie->larger tau
- mIoU_OF: mIoU_OF (20x20 CM; zero-denom class3 -> 0, averaged over 19 valid classes)

## WADS 新盲测划分（seed=20261224）
- calibration(3): ['wads_20', 'wads_34', 'wads_76']
- confirmation(5): ['wads_15', 'wads_18', 'wads_28', 'wads_35', 'wads_37']
- 与旧 confirmation 交集: 0 []

## 诚信规则
- S3-1 主协议冻结 v3: 先写 MAIN_PROTOCOL_V3.md + prereg_S_main_v3.json + WADS 新盲测划分, SHA-256 锚定, 再碰任何新测试评估
- 主模型 T1 = new_Spre(ResASPPNet KITTI 预训练+雪天微调语义主干) 完全冻结语义参数 + 独立 decidability head
- 三 seed 42/123/2024; two-logit softmax CE; AdamW lr1e-3 wd1e-4; CosineAnnealingLR(T_max=50); 50ep/patience10/batch4
- 选轮 T1/T4=val AUPRC; T3=val AUPRC; T2 复用 new_Spre best.pth(val mIoU); 阈值只在 val 冻结
- 阈值网格 {0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.99}; 按 val pooled mIoU_OF 最大(并列取大 tau)冻结, 规则写死不可事后切换
- primary estimand=mIoU_OF(20x20 CM, 类3分母0记0计入19类均值); pooled 74 序列块与 sequence-macro 69 可评估序列; bootstrap seed=20261215 10000次
- 内部 snow test(156帧/74序列)为固定 benchmark population, 非完全盲选(backbone 方向受早期 4.10 观察启发), 在 Limitations 明示
- WADS 全新盲测划分 seed=20261224: 优先从旧 confirmation 未含序列抽, 分层随机; 先冻结 calibration tau 与 SHA 再只对 confirmation 半评一次
- 无论 WADS 新 confirmation 结果正负都如实报告, 绝不换种子重划或调阈值硬凑
