# 预注册 S26 s2_2b_coverage_risk_LiteUNet-B-mask-CE

- 建议2 coverage-risk: valid-point population (y in 1..19), same semantic base pred_s42
- x=retained valid / all valid; y=misclassification rate among retained valid (pred_s42 != y)
- invalid(20)/ignore(0) NOT in coverage or selective-risk denominator; invalid hallucination stays in mIoU_OF/Fig6(a)
- 6 scores risk direction (larger=reject): learned q, MSP, entropy, MaxLogit, energy, density; 3-seed avg
- no-rejection point at coverage=1; curve is descriptive operating characteristic, no test threshold selection
- fixed-coverage 95/90/80 table + 74-seq-block bootstrap CI (seed 20261215, 10000) + paired learned-score CI
- AUARC = trapezoidal mean of selective risk over coverage in [0.80,1.00] via linear interp (lower better)
- sequence-block bootstrap only (no pointwise independent bootstrap); anchor assertions on 74/5315015/1569428

SHA-256: 7467566ea89901afb763cc90e137f9808144c388019570a00ea622340f51fa2a
