# 预注册 d3e_d3e_s5_fix

- B1修多类标签:y_multi=label(int64)用于20类CM/mIoUOF,y_inv=label==20用于AUPRC/FPR/阈值
- B2 τ=0.5主结果同估计对象CI:24 seqname块抽块合并点重算pooled mIoUOF,点估计与CI同对象
- 必须复现s78 no-reject0.13563883/oracle0.16069949/tau0.5=0.14014401;hallucination FP非0
- 旧d3e_s5_*.json保留为BUGGY_BOOL_LABEL不静默覆盖;阴性如实报;零训练

SHA-256: cfec49c60ef162a45f21b0e79f98ff9d7ce034890710b8d9db22c1dca2059fcb
