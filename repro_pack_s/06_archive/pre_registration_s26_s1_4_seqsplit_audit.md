# 预注册 S26 s1_4_seqsplit_audit

- S1-4 序列互斥核查: 只读核查既有 seqsplit 产物, 不重跑不改动划分定义
- 核查项: seq_exclusive_split.json 存在且 train/val 序列零交集; 3 种子 CE log.csv/best.pth 齐全; 损失=two-logit CE
- 若种子/评估不全, 只列缺口清单, 由人工按原配置补跑, 绝不改 split 定义或测试口径
- 若既有产物为旧 BCE, 如实标注 historical objective 并建议补跑 CE 3 种子

SHA-256: cd0ac51191bc33470cb7d5af5c0d9ea11479d72b9580aaf9390cb9e8097f13c7
