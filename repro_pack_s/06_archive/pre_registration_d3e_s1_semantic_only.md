# 预注册 d3e_s1_semantic_only

- Semantic-only:同一LiteUNet(含noise_head)仅20-way语义头,去掉decidability head
- 唯一差异=无dec head与其loss;数据/5ch输入/优化器/epoch50/patience10/batch4/lr1e-3/wd1e-4/cosine/种子42-123-2024与双头协议B一致
- 诚信声明:双头用val AUPRC选模(依赖dec),Semantic-only无dec输出无法算AUPRC,改val semantic mIoU选模(该臂唯一可用指标),写入预注册不隐瞒
- 不重跑双头;双头对照值从s78 test_points缓存算(零新前向)
- 评价valid语义mIoU/no-rejection mIoU_OF/oracle mIoU_OF/延迟/参数量;gating mIoU_OF对无分数臂标N/A不伪造

SHA-256: 39705bf6c7c6fb2486509626af6333d75a81d637d8a1e9aa6ac2502aa2a3cc7a
