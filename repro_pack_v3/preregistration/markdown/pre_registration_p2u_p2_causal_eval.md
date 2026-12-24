# 预注册 P2-uplift p2_causal_eval

- P2 因果分解（台账 L498 授权）：2×2 = 训练臂(B joint / S solo) × 选模规则(val AUPRC / val mIoU)
- 选模只在 snow val 取最佳 epoch；snow test 每(臂×规则×seed)配置只前向一次(共12次),不调阈值不挑种子
- S 臂 val AUPRC 为 MSP 代理(s84 口径),非 learned 判定分数,显式标注,不与 dec AUPRC 混称
- 四单元=snow test valid semantic mIoU(19类并集非空,invalid不计);序列块bootstrap(帧名前缀74序列),seed=20261215
- 效应分解:选模效应(B)=B_auprc−B_miou;联合损失效应(同mIoU选模)=S_miou−B_miou(去混杂因果估计)
- 若同规则下 B−S 仍显著为负→代价来自联合损失;若消失→来自选模;两种结论均如实报,不预设不追阳性
- B 臂用 step5 既有逐 epoch checkpoint(04_runs/ab_mask_selection),S 臂用 p2_01 新训 checkpoint

SHA-256: 9a88061cc8840e73b49b36a72328371b41f71b656e5ea7cd5e130dc172ce67a8
