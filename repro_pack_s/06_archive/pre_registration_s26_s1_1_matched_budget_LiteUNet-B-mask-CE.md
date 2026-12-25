# 预注册 S26 s1_1_matched_budget_LiteUNet-B-mask-CE

- S1-1 同预算公平对比: post-hoc top-N 诊断, 不冒充验证集冻结规则; 学习分数在验证集冻结 tau 下评估
- 所有 npz 分数已是 risk 方向(越大越该拒), top-N 降序 np.argpartition(-s, N), 不对 MSP 取反/不去负号
- 主口径=三 seed 平均分数 + seed-42 语义底图 pred_s42; 19 有效类 mIoU_OF, 类3分母0记0计入均值
- N_REJ = 学习分数在验证集冻结 tau 下的测试拒点数(既有 LiteUNet=830701, 12.04%); 换 T1 后按新 tau 重算
- 配对差 CI = 74 序列块成块 bootstrap(seed=20261215, 10000 次), 由未四舍五入值计算
- 阴性/CI 跨零如实报; 不挑种子不挑预算; 预先冻结规则再统计

SHA-256: cc0c2f0f8c6c8496e906d17d23922864d8be3aecc634236b303cccb6bc022c1f
