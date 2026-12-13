# V5 跨高度留层读出 · 本地复现结果（2026-12-13）

## 摘要

在本地主机用仓库 `salsa_v5` 代码、seed 42 冻结 V2b 主干（`best_full_lovasz_v2b_s42.pth`，SHA `07d1c9bf…`）和 `dense_fog_split.json`（SHA `7f066d09…`）重跑 V5 先导，**决策仍为 `STOP_CURRENT_READOUT`**。本地 `result.json` 与仓库 12-12 既有结果逐项对比：**525 个字段、0 差异**，数值完全一致。这同时结清了 12-13 review 指出的源码复现悬案。

## 运行环境与代码

- Python 3 / torch 2.7.1+cu118 / CUDA（RTX 4070 Laptop）
- 代码：`03_code（2）/salsa_v5_from_github/`（`pilot.py` SHA `c5895b07eb025fbe352f5fcf1de06cfe992d5e0049305a05465d0430eb10f6b1`，`height.py` SHA `ecb774ca0e58fd1e354d2ec1bfafa984060312226e7092dd77bd5d4c034fb369`）
- 命令：`python -u pilot.py --root E:\大三\论文\Scratch_Experiment --weights ...\v2b_seed42\best_full_lovasz_v2b_s42.pth --reference ...\v2b_seed42\val_cm_full_lovasz_v2b_s42.npz --out ...\salsa_v5_from_github\outputs\dense_fog_s42 --device cuda`
- 环境核验：unittest 7 项通过；权重/SHA split 与代码硬校验值一致；V2b 逐帧混淆矩阵对拍通过（F2=0.33237729327236787）。

## 源码悬案的处理（重要）

12-13 review 指出：仓库入库 `pilot.py`（SHA `619c001e…`）按 Tensor 调用 `gather_ok`/`xyz`，但 `salsa_v2/data.py` 返回的是 numpy，直接运行报 `TypeError: equal(): argument 'input' must be Tensor, not numpy.ndarray`；当初生成结果的实际版本（SHA `d55e3058…`）未入库。

本次复现在 `pilot.py` 的 `extract_one` 中补上 numpy→Tensor 转换（两处：`gather_ok`/`xyz` 在比较与索引前转 Tensor，`verify_head` 分支复用转换后的 `xv`），**仅改数据类型，不改任何数值或判据**。修复后 SHA 为 `c5895b07…`。本地重跑结果与仓库既有结果逐字段一致（525/525），证明该修复忠实还原了实际运行版，源码复现悬案可结案。

## 判据结果（与仓库既有结果一致）

seed 42、dense_fog val 78 帧 / 21 序列。F 按预测行/真值列的 20×20 混淆矩阵、并集非空有效类的 mIoU 每帧等权平均；区间按序列成块 bootstrap 10000 次（种子 42）。

| 方案 | F | ΔF（相对 V2b） | ΔF 序列 95% CI | global | Δglobal |
|---|---:|---:|---:|---:|---:|
| V2b | 0.332377 | — | — | 0.327866 | — |
| d1 | 0.332422 | +0.000045 | [−0.001188, +0.001558] | 0.328027 | +0.000161 |
| mismatch | 0.332487 | +0.000110 | [−0.001428, +0.001860] | 0.328572 | +0.000707 |
| height | **0.334062** | **+0.001685** | **[−0.000755, +0.004994]** | **0.332064** | **+0.004198** |

- height 相对 V2b 的 ΔF=+0.001685 < 预注册门槛 +0.005，且配对 CI 跨零 → 不满足晋级。
- 相对对照：height−d1 ΔF=+0.0016405（CI[−0.000226,+0.004387]）、height−mismatch ΔF=+0.0015755（CI[−0.000412,+0.004250]）。
- 决策：**STOP_CURRENT_READOUT**——不晋级其他种子、学生训练或测试集。
- 收益与代价：树干（16）IoU 0.162051→0.229411、TP 4822→7159、FP 8534→9984；找回真树干 2693 点、误改真植被 2249 点。同等误改成本下 d1/mismatch/logit_gap 分别找回 1019/1142/931 点。
- 逐帧：40 胜 / 9 平 / 29 负；有树干 52 帧平均 ΔF=+0.003375、无树干 26 帧 ΔF=−0.001695。局部收益不抵总体退化。

## 结论边界

- 首轮仅浓雾 seed 42，无 test 入口；不宣称跨种子、跨骨干或跨域优势。
- 15 是植被、16 是树干；银标/机制归因限于本脚本口径。
- 本结果是本地真实运行产物，非引用仓库旧数据；产物位于 `outputs/dense_fog_s42/`（coverage.json、result.json、frames.npz、recovery_curve.csv、三份小头权重）。
- 方向归属：这是**方向二十/二十一（SALSA V2/V2b）的后续读出实验**，基于其冻结主干，不是独立新方向。
