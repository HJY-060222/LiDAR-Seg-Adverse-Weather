# 预注册 d3e_seqmap_fix

- 从snow_split test顺序+每帧M点数恢复逐点真实序列(74个),替代points.py错误的24 seqname/39 chunk
- 验证:三seed点数/chunk顺序/旧seqname hash复现/74序列全部通过
- 零训练零前向;所有下游区间重算统一用本模块恢复的序列

SHA-256: dbac65f980b4171ac64a2f80fb4a76707151aa6ed09fdba850756432c81bc1a8
