# V6.2 Point 三种子复核与跨高度放行 · 本地运行结果（2026-12-14）

## 摘要

在本地用三份冻结 V2b 主干（seed 42/123/2024）运行 SALSA V6.2（`experiment/v6-column-evidence` 分支），主比较 **point_vs_v2b = POSITIVE_VALIDATION_EVIDENCE**：三种子逐帧 ΔF=+0.004158、Δglobal=+0.003438，帧与序列区间下界全部 >0，新增种子（123/2024）也全部为正。这是方向四十一跨高度读出线上**第一个跨种子阳性证据**。ZIP 经 `check_v62_package.py` 核验为 `PASS_ARTIFACTS`；无 test 访问（`test_access=false`），无代码错误。

## 环境与核验

- 代码：`03_code（2）/salsa_v6/`（confirm62.py 为 V6.2 主脚本；V6.2 新增 confirm62.py/point62.py/test_confirm62.py，pilot.py 更新）
- 产物：`backed_results/salsa_v62_20261214_211236/`（manifest.json、three_seed_val_v62.json、三种子各5份结果、同名 ZIP）
- 权重：三份 V2b `best_full_lovasz_v2b_s{seed}.pth`（SHA 校验通过）；seed42 point 头复用 V6.1 的 point.pth（SHA `6d46201a…`），123/2024 新训
- 核验：seed42 point F=0.3370947，精确复现 V6.1 的 0.337095（对拍通过）；`check_v62_package.py` → `PASS_ARTIFACTS POSITIVE_VALIDATION_EVIDENCE`；confirm62 判定逻辑逐条核对（all_seeds 正→new_seeds 正→逐seed正→四区间下界>0）无假阳性。

## 口径变化（诚信相关）

V6_2.md 明确**不再用 +0.005 作为固定淘汰线**，改为"原始正差值即实测提高，统计置信度与推广范围分开报告"。V6.1 的 +0.004717 旧裁决（未过 +0.005）仍保留，本轮不翻案，只是换统计口径做跨种子复核。主比较 point_vs_v2b 固定，不得事后选最高臂替换。

## 三种子结果

八组比较（`three_seed_val_v62.json`）：

| 比较 | all_seeds ΔF | Δglobal | 帧F CI95 | 序列F CI95 | evidence |
|---|---:|---:|---|---|---|
| **point_vs_v2b（主）** | **+0.004158** | +0.003438 | [+0.002545,+0.005934] | [+0.002381,+0.006049] | POSITIVE |
| point_cap_vs_v2b（次） | +0.003032 | +0.001995 | [+0.001833,+0.004412] | [+0.001903,+0.004176] | POSITIVE |
| point_cap_vs_point | −0.001127 | −0.001443 | [−0.002167,−0.000131] | — | NO_JOINT_GAIN |
| point_vs_permuted | +0.007694 | +0.007430 | [+0.005495,+0.010125] | [+0.005147,+0.010712] | POSITIVE |
| supported_vs_point | −0.000320 | −0.000854 | [−0.001069,+0.000415] | — | NO_JOINT_GAIN |
| supported_vs_point_cap | +0.000806 | +0.000589 | [+0.000352,+0.001314] | — | POSITIVE |
| supported_vs_matched | −0.000068 | −0.000140 | [−0.000179,+0.000043] | — | NO_JOINT_GAIN |
| supported_vs_v2b | +0.003838 | +0.002584 | [+0.002487,+0.005380] | — | POSITIVE |

- 主比较 by_seed ΔF = +0.004717 / +0.004101 / +0.003657（三种子全正）；新增种子 ΔF=+0.003879、Δglobal=+0.004044（均正）
- 11 clean 帧 ΔF=+0.001845；LOSO min ΔF=+0.003697
- **限额代价**：point_cap 相对 point ΔF=−0.001127（CI 下界<0），V6.1"限额无成本"结论再次成立
- **机制归因**：point_vs_permuted ΔF=+0.007694，真实跨高度几何上下文显著优于错配，支持收益来自跨高度语义而非读出头假象
- **supported 无优势**：supported_vs_matched ΔF=−0.000068（新增种子 CI 下界略负），恢复名额策略不优于同数强对照，不能声称新机制

## 结论边界

- POSITIVE_VALIDATION_EVIDENCE 仅表示本验证协议（同划分、冻结主干、三 readouts）的证据；**不是**跨数据集/独立场景泛化、不是端到端时延、不宣称跨骨干
- V6.2 是方向四十一 V5→V6→V6.1→V6.2 读出线的第4步：point 臂跨种子阳性，但主线机制（跨高度留层 V5、分层投票 V6、限额 V6.1）均阴性；方向四十一整体为「部分机制阴性 + point 读出三子阳性」
- 不改方向二十一主判定 `PASS_BEYOND_SALSA_V2B`；按 V6_2.md"首批回传后停止"，不补其他配置
