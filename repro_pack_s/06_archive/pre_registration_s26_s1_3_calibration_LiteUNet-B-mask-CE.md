# 预注册 S26 s1_3_calibration_LiteUNet-B-mask-CE

- S1-3 校准诊断: 温度 T 只在 validation 拟合(最小化二分类 CE, scipy minimize_scalar bounded [0.05,20])
- 测试集只应用一次 q_cal=sigmoid(logit(q)/T), 绝不在 test 重拟合 T
- 报告校准前后 ECE(15 等频 bin) 与 Brier score; 输出 reliability diagram 数据(Figure S2)
- 单调不变性: 温度缩放为严格单调变换, 同拒点预算下 top-N 排序不变; 校准解释绝对阈值漂移而非改排序
- 阴性/CI 跨零如实报; 引用 Guo et al. ICML 2017 需先核实真实出处与 DOI

SHA-256: 88d30f3b4c500bc9ad3082ed2029e2131c8d143ee9eb644fc96950669e00ad74
