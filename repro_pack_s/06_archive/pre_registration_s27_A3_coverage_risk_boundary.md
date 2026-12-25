# 预注册 S27 A3_coverage_risk_boundary

- A3 同语义底图 coverage-risk 诚实核对：纯读取 s2_2b_coverage_risk.json 既有结果
- 口径：valid-only population(y in 1..19)，同一语义底图 pred_s42，coverage in {0.95,0.90,0.80}
- 诚实预期：learned 的 valid-only selective risk 高于零训练置信基线(正差=learned 更差)，与正文 Limitations 一致
- 结论定位为边界证据：decidability 分数是 invalid 判定/风险分数，不是通用语义误分选择器，不包装成优势
- 不重算、不挑 coverage、不改口径；所有 CI 与符号如实报

SHA-256: 092b00fc03f5c3ced09d32b1cfbaebc16645d34d26561a5bd96c8a246d249831
