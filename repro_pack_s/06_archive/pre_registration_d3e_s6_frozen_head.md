# 预注册 d3e_s6_frozen_head

- C臂:冻结semantic-only的seg骨干与语义头(requires_grad=False),仅训1602参数dec head(20logits+2geo->2)
- 三臂A(semantic-only)/B(联合双头)/C(冻结骨干+事后判头);C与A语义argmax应逐点一致(实现自检)
- 设计只在val完成,阈值val冻结后评价test一次;由已有结果启发的新实验,不反复试到阳性
- 比较C vs B的dec AUPRC/recall@FPR0.05/mIoU_OF;阴性如实报

SHA-256: 1f053942cf2d95d2e0e1f1267327f0f280d2881e59d31668840b6e4656704f10
