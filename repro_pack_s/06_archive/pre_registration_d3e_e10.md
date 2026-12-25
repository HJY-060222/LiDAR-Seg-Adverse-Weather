# 预注册 d3e_e10

- 对snow test做一次EDL配置前向导出逐点vacuity(新配置首次且唯一一次test访问,计入预算)
- vacuity公式同s85: alpha=softplus(seg_logits)+1, u=19/sum(alpha),逐点取mask内
- 以vacuity作invalid(20)得分算AUPRC与recall@FPR0.05,同s79口径
- 与s79的MSP基线(0.7660锚点口径)并列;EDL弱于MSP照实写
- 不可判定/无字段则写阴性或TBD,不伪造

SHA-256: ec578bc1b2546bd5934476c5033ce2ca4aba5ab4b89c36777032ddaa68935663
