# V6 跨高度分层投票 · 本地运行结果（2026-12-13）

## 摘要

在本地用 seed 42 冻结 V2b 主干（`best_full_lovasz_v2b_s42.pth`，SHA `07d1c9bf…`）运行 SALSA V6（GitHub 分支 `experiment/v6-column-evidence`），**决策为 `STOP_ACCURACY`**。主候选 height 臂 ΔF=+0.003749 < 预注册门槛 +0.005，不晋级。代码与资产核查全部通过，无 test 访问（`test_access=False`）。

## 运行环境与代码

- Python 3 / torch 2.7.1+cu118 / CUDA，RTX 4070 Laptop（peak CUDA allocated 102.8 MiB）
- 代码：`03_code（2）/salsa_v6/`（`pilot.py`、`evidence.py` 等 6 文件，4 个 py 编译通过；unittest 8 项通过）
- 命令：`python -u pilot.py --root E:\大三\论文\Scratch_Experiment --weights ...\v2b_seed42\best_full_lovasz_v2b_s42.pth --reference ...\backed_results\salsa_v5_20261212\frames.npz --out ...\backed_results\salsa_v6_s42_20261213 --device cuda`
- 资产核验：V2b 权重 SHA `07d1c9bf…`、split SHA `7f066d09…`；参考矩阵 `frames.npz` 的 v2b 经 frame_miou 得 F=0.33237729327236787，与 REFERENCE_F 精确匹配；V2b 逐帧混淆矩阵对拍通过。
- 执行说明：仓库提供的 `run_v6.ps1` 因下载时反斜杠路径被转义破坏，改用等价的 `pilot.py` 直接调用（参数一致）。

## 机制（V5 的直接续作）

V5 在同一 2249 植被误改成本下找回 2693 树干，但 ΔF 仅 +0.001685 未过门槛，且无树干帧 FP 上升。V6 提出：按 0.35×0.35×0.40 m 分桶，对四类（植被15/树干16/杆18/标志19）取同水平柱严格高/低于本层的高度层 softmax 概率，**按层等权投票**（对照按回波数加权的 point 臂），并把赢家限制在本帧已预测出现的类内以压制新误报。训练 4 个各 1972 参数读出头（local/mismatch/point/height），冻结主干；固定 12 轮、每批 8 帧、AdamW 0.002、CE+0.5×逐帧软 Jaccard。

## 判据结果

seed 42、dense_fog val 78 帧 / 21 序列，11 张 clean 帧。F 为有效真值 1–19 上逐帧 union-present mIoU 均值；区间按 21 序列成块重抽 10000 次。eligible=427485、different_contexts=427466。

| 臂 | F | ΔF（相对 V2b） | global | Δglobal |
|---|---:|---:|---:|---:|
| v2b | 0.332377 | — | 0.327866 | — |
| local | 0.333627 | +0.001250 | — | +0.000537 |
| mismatch | 0.335220 | +0.002842 | — | +0.000598 |
| point | **0.337095** | **+0.004717** | — | +0.002226 |
| height（主候选） | 0.336127 | +0.003749 | — | +0.001689 |
| unguarded | 0.336127 | +0.003749 | — | +0.001689 |

- **STOP_ACCURACY**：height ΔF=+0.003749 < +0.005（虽 Δglobal=+0.001689>0，仍不过 accuracy 主判据）。
- **height−point ΔF=−0.000968，序列 CI[−0.002072, −0.000089] 下界 < 0**：等层投票显著不如按回波数加权的点投票 → BAND_WEIGHTING 机制缺乏支持。
- height−local CI[−0.000016, +0.005536]、height−mismatch CI[−0.001322, +0.003166] 均跨零。
- ideal 诊断（利用真值，仅 DEVICE）：ΔF=+0.073054、CI[+0.056448, +0.091420]、72 胜 0 负 —— 支持区存在大理想修正空间，但当前冻结读出无法实现。
- 空白帧误报：树干 height 1727 < V2b 1882（略降），标志牌 height 880 > V2b 808（上升），HOLD_BLANK_FP 风险如实保留。
- unguarded 与 height 完全相同，说明赢家限制在本轮未改变输出。

## 结论边界

- 按预注册停止：不补其他种子、不扫 val 参数、不访问 test；不宣称跨种子、跨骨干或跨域优势。
- 15=植被、16=树干、18=杆、19=标志；四类有限竞争，其余预测不变。
- 本结果是本地真实运行产物，产物位于 `backed_results/salsa_v6_s42_20261213/`（coverage.json、result.json、comparison.csv、frames.npz、local/mismatch/point/height.pth）。
- 方向归属：这是**方向二十一 → V5 → V6 的冻结主干后续读出线第3步**，基于 V2b 冻结主干，不是独立新方向；方向二十一主判定 `PASS_BEYOND_SALSA_V2B` 不变。
