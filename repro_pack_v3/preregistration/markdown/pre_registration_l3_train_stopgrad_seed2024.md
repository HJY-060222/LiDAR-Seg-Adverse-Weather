# 预注册 L3 train_stopgrad_seed2024

- L3第3级: 把P2「联合损失损害语义」的因果发现做成建设性方法（梯度手术）
- 唯一变量=共享参数(seg主干+seg头)上 l_seg 与 l_dec 的梯度处理方式: joint/pcgrad/graddrop/stopgrad
- joint=loss直接相加(复现P2的B臂语义损害); pcgrad=冲突梯度投影到彼此法平面; graddrop=符号一致性丢弃; stopgrad=l_dec回传冻结共享参数
- 协议逐项对齐 step5/P2: snow_split train460/val78/test156, 5ch, 50ep/patience10/batch4/lr1e-3/AdamW wd1e-4/cosine, 三seed 42/123/2024
- 双指标逐epoch记录: val dec AUPRC + val semantic mIoU(19类masked); 选模统一用val AUPRC(四臂一致), 事后可按两种规则对照
- 预注册SHA-256先冻结; snow test每配置只前向一次不调阈值; 独立目录不覆盖既有run
- 假设H1: pcgrad/graddrop/stopgrad 语义mIoU回到S臂水平(S mIoU 高于 joint 0.0077); H2: AUPRC不降; 阴性与CI跨零如实报
- 不混用第1级ResASPPNet(性能路线另行决定); 本级隔离梯度手术单变量, 与原LiteUNet/P2逐项对齐

SHA-256: d10397cbf6a90d681c936b3d06d2202e4cbb9a8198b4278b7352fe306c349a7b
