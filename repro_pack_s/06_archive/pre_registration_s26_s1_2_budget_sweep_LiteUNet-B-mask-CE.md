# 预注册 S26 s1_2_budget_sweep_LiteUNet-B-mask-CE

- S1-2 拒绝预算扫描: 0.5%-25% 全网格 30 点全部报告, 绝不事后挑点; post-hoc top-N 诊断
- 横轴=拒点预算比例(相对参与评估的 ok 点集 y in [1,20]), 纵轴=mIoU_OF(19 有效类均值)
- 每个分数按降序 argpartition(-s, N) 取 top-N; 风险方向已含在 npz 中, 不取反/不去负号
- 关键预算点(1%/2%/5%/10%/12%/20%)配对差 CI = 74 序列块成块 bootstrap(seed=20261215, 10000次)
- 若优势仅存在于部分预算区间, 正文精确限定该区间, 不夸大为全区间占优

SHA-256: 7a8d2eda415c0fc8eca54c6baeec15bf83471cc88f3974ba05e76d7deceaf532
