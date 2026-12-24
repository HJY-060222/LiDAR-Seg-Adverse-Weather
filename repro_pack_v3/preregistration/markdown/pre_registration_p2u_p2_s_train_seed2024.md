# 预注册 P2-uplift p2_s_train_seed2024

- P2因果归因: semantic-only(S) 臂逐 epoch 双指标重训,补 2×2 缺失格（台账 L498 授权）
- 协议与 step5 B 臂逐项一致: snow_split train460/val78/test156, 5ch, CE(valid), 50ep/patience10/batch4/lr1e-3/AdamW wd1e-4/cosine
- 三 seed=42/123/2024; 每 epoch 存 val_semantic_miou + val_auprc(MSP代理) 与逐 epoch checkpoint
- S 臂无 dec 头, val AUPRC 用 MSP 代理(s84 零训练口径),非 learned 判定分数,仅用于换选模规则对照
- GPU 优化只改数值实现/访存(bf16/TF32/channels_last/fused),不改协议; --fp16 退回 step5 同口径
- test 不参与选模; 独立目录 04_runs/semantic_only_dualmetric, 不覆盖既有 best.pth / step5 checkpoint

SHA-256: 04043041808da1c4451296957968166e297754ebbed7d68b7a488cfce9ee9258
