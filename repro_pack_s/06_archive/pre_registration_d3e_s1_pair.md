# 预注册 d3e_s1_pair

- 补算双头seg的valid semantic mIoU(19类并集非空,排除invalid),与semantic-only同口径配对
- 零新前向,用s78 test缓存pred/label(seed0);semantic-only值来自d3e_s1_eval.json
- 配对差=双头−semantic-only;正值=判定分支未损害分割;CI按seqname序列块bootstrap10000
- 不拿mIoU_OF(含invalid闭集口径)冒充语义mIoU;口径分开报

SHA-256: 6311a51ae533273491e6ee5f8a35f7bff2024cbf81d59fb2e233de7843d6109a
