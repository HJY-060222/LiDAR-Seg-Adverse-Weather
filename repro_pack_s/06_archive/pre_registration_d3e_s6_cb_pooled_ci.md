# 预注册 d3e_s6_cb_pooled_ci

- C/B同估计对象pooled AUPRC差:每次抽24个seqname块,合并抽中块全部点,重算全局pooled AUPRC_c与AUPRC_b,差值的bootstrap95%CI
- 点估计与CI同为pooled AUPRC差对象(非块内AUPRC均值);bootstrap100次(每轮690万点AUPRC排序0.72s,100次粗估95%CI,不是精确定位数);阈值/点集不变
- C逐点分数前向一次/种子并落盘npz复用;B用s78缓存对应seed分数,不重访B test前向
- 若pooled点估计落入CI→同口径证据;阴性如实报

SHA-256: a95fb031683cc6843500623b3f964382d6e5d3b14add455d6260293e500df44d
