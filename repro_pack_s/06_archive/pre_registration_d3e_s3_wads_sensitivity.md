# 预注册 d3e_s3_wads_sensitivity

- 补WADS每序列active正点数/阈值选择序列(前10)与独立评价序列(后10)ID数量/低正例敏感性
- 低正例敏感性:逐个排除序列后重算learned-DSOR AUPRC差与序列块CI,看结论是否依赖单个低支持序列
- 确认0.7483 pooled AUPRC来自全20序列,与划分半集评价口径分开报
- 零训练不改阈值;wads_20缺席如实报

SHA-256: 48ea857d1a0d8fe477a2586ebfe65e8d49a598a2f546ff9505e8daa8f0ff987a
