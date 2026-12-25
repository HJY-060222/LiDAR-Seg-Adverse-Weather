# 预注册 d3e_s5_pooled_ci

- S5重算:S5 pooled mIoU_OF差用序列块bootstrap——每次抽24个seqname块,累加块内逐类TP/FN/FI/FP计数,重算全局pooled mIoU_OF
- learned-DSOR配对差95%CI;保留逐块差值宏平均为第二口径;两口径估计对象不同分别报
- 分解各序列/各类FI与hallucination FP(n_fp_invalid),查明DSOR在哪些序列获闭环优势
- 阈值用val冻结(budget FPR档与0.05),不在test调参
- 写法取决于CI:全正保留但披露宏平均负;跨零未证明优于;全负删除'显著优于基线'表述;不预设结论

SHA-256: c51c898082305b7cee34a9ab982d81e10210ef4b23622859c8e27f54edfa8b77
