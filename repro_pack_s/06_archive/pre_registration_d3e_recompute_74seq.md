# 预注册 d3e_recompute_74seq

- 用seqmap_fix恢复的74真实序列重算所有受污染24 seqname/39 chunk影响的区间与宏平均
- 逐点序列由snow_split test顺序+每帧M点数精确恢复,零训练零新前向
- pooled点估计/FP FI计数不变;若正确74序列区间跨零则如实报,不保留旧阳性区间
- WADS/KITTI/序列互斥审计不受影响不重算

SHA-256: d80f386809a61cef514adb3b773773a75870ef0f8aa91b752dadfb3b94ade9c7
