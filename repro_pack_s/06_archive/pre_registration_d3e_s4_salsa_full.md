# 预注册 d3e_s4_salsa_full

- SALSA-full闭环:复用s84三骨干权重(SalsaFullNet 5ch+dec),不做架构优越性受控比较
- 阈值在各骨干自己的snow validation输出上冻结(tau扫描mIoU_OF最大),不复用LiteUNet阈值0.3222561
- snow test一次:no-rejection/oracle/val-frozen gating mIoU_OF+幻觉消除率+FI+安全关键类FI
- 与同骨干MSP/熵/DSOR按点配对;test每配置一次;阴性如实报

SHA-256: 47e8f42c3a3be01c628598dffaf87264b9884a0a8f67b18f2481e172f71d2495
