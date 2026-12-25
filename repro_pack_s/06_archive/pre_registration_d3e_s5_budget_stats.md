# 预注册 d3e_s5_budget_stats

- 等预算:validation预设FPR预算0.5/1/2/5%冻结阈值,test比learned vs DSOR幻觉消除率与mIoU_OF
- 风险-覆盖曲线:hallocination-removal与mIoU_OF随coverage变化,不只报一个工作点
- 序列块配对bootstrap:learned vs best-baseline的mIoU_OF/AUPRC/召回差,按seqname块重抽10000次
- test等拒绝率曲线为描述性,与val冻结主结果分开,不作新调参依据;阴性如实报

SHA-256: 8d766ee8b8c3666d7e6b7ec25e2709016daa8f09611d07fabe32a74a7a6dd0e6
