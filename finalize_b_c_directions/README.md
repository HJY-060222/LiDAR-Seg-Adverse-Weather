# 方向27 / 24 / 29 定论实验（B、C 三类）

按玻尔给出的三类定论路径实现：方向27补数据、方向24跑诊断、方向29正式关闭。
**纯 CPU、只读冻结产物、不访问 test、不改任何既有 decision**。所有输出只写本目录 `finalize_outputs/`。

## 一条命令跑完

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass; & "<本文件完整路径>\run_all.ps1"
```

可选 `-Only 24`（逗号分隔 `24,27,29`）。脚本先跑 7 项单测，不过就停。
`run_all.ps1` 刻意保持纯 ASCII（Windows PowerShell 5.1 对无 BOM 的 UTF-8 中文会解析报错），中文输出由 Python 脚本给出。

## 三个方向的定论逻辑

### 方向27（GOLD_PENDING）——补人工金标
`finalize_d27.py` 不替人标注、不伪造标签：
- `gold_labels.csv` 不存在 → 生成 `finalize_outputs/d27/gold_labels.blank.csv`（200 单元，
  从盲标模板派生，答案列全空、无银标答案列），状态 `AWAITING_GOLD`。两名标注者背靠背盲标
  A/B、第三人仲裁后，另存为 `s64_s68_directions/outputs/d27/gold_labels.csv`，**只重跑本脚本**
  （s64a/b 不必重跑）。
- κ<0.4 → s64c 判 `NARROWED`，本脚本标记为**红**（阴性收窄，定论红）。
- κ≥0.4 → s64c 评金标宏 F1：增益≥+0.05 且三种子配对 CI 下界>0 且 Holm 显著 且
  KITTI 特异性≥0.9 → 绿；否则红。判据全部由 s64c 原逻辑给出，本脚本不复制判据实现。
- 即便绿，贡献边界也只是"把几何启发式蒸馏进 CNN"，不得包装为物理成因建模。

### 方向24（INCONCLUSIVE）——召回天花板 → 等召回前沿诊断
`finalize_d24.py` 只读 V4 修正先导产物（`271428835959/s42`，gate0=CONTINUE 且 SHA 校验），三步：
1. **召回天花板**：候选集内 TP / 全帧 GT。实测全候选天花板 = 0.3299 ≥ 门槛 0.3134，
   故按数据分支为"瓶颈在验证器阈值 → 进入步骤2"（玻尔预判的"卡在候选生成"未发生）。
   supported 候选天花板 0.2918 作为诊断量报告，不作步骤1主判据。
2. **95% 召回阈值扫描**：复用冻结的三臂验证器（Base/Random/Beam），用
   `verifier.threshold_for_recall` 找到 recall=0.3134 的最严格阈值，记录 blank FP 与 mIoU 损失。
3. **等召回前沿对比**：与方向22封存前沿比。封存文件明确两套 FP 单位不可直接相减，
   故主判据用折算到 32 无牌帧的**最严格**前沿 352（=858×32/78），并同时报告 844/915/858 各口径。
   绿判据（三条件同时）：FP 严格小于前沿 且 FP≤150 且 mIoU 损失≤0.005 且 recall 达门槛。
   **实测三臂 FP=680–695，虽好于 844 候选口径，但远大于 352 严格前沿且 >150 → NO_GO（红）**，
   结论"保 95% 召回时无法把无牌帧 FP 压到门槛内"。

### 方向29（PILOT_ONLY）——正式关闭
`finalize_d29.py` 把 PILOT_ONLY 记为终态 `PILOT_ONLY（功效不足-关闭）`，写死两句边界：
①36<40 序列、同域无更多序列可加、按纪律不出定量结论；②先导 AUROC 0.5685、不确定性基线更强，
为负面信号但不构成正式否证。不改原 d29/decision.json（记录其 SHA 证明未改动）。
若功效已达却仍 PILOT_ONLY，脚本拒绝自动关闭并报 REVIEW_REQUIRED。

## 判据门槛来源（不在此目录硬编码）
- 方向24：`salsa_v4_beam/config.json` 的 `gates`（floor_ratio=0.95、blank_fp_max=150、
  miou_drop_tolerance=0.005）；前沿来自 `outputs/seal/s21_s22/seal_s22_b1.json`。
- 方向27：`s64_s68_directions/config.json` 的 `d27.gates`（macro_f1_gain=0.05、
  kitti_specificity=0.9）与 `d27.gold.min_kappa=0.4`。
- 方向29：`d29.power`（min_sequences=40、min_positives=8）。

## 产物
```
finalize_outputs/
  d24/finalize.json  finalize.md        # NO_GO 诊断报告
  d27/finalize.json  gold_labels.blank.csv  # AWAITING_GOLD 待标注副本
  d29/finalize.json  finalize.md        # 正式关闭记录
```
所有 JSON 含 `test_access: forbidden`。
