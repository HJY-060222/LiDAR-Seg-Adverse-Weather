# SALSA V2 修复重训 Stage1 交付说明（Seed 42）

> 本说明的文件路径均相对 `03_code（2）/salsa_v2/`。数字取自磁盘 JSON 与逐帧 CM，未手工抄改。
> 生成场景：按 GPT《修复训练代码与 V2 重训验证》指令完成 4 项修复后的 Stage1（Seed42）结果回传。

## 1. 一句话结论

按 GPT 指令完成 V2 代码修复后，Seed42 双臂 50 轮重训完成，`full_v2` 基线回升到历史水位之上，Stage1 门控 **PASSED**。但 ΔF2 点估计虽为正、置信区间跨 0，增益集中在 sign/trunk 目标类，**不宜表述为"F2 显著提升"**。Stage2（Seed123/2024）尚未运行，三种子总账尚未生成。

## 2. Stage1 结果（dense_fog val 78 帧）

| 指标 | full_v2 | full_pair_v2 | 差值 |
|---|---|---|---|
| global mIoU | 0.302244 | 0.326762 | **+0.024518** |
| F2（逐帧 union>0 类 mIoU） | 0.301481 | 0.301760 | +0.000279 |

- 训练 best global mIoU：full 0.302237 / full_pair 0.326748（AMP 训练 vs FP32 复评的 ~1e-5 差异属预期）。
- 共享初始化：两臂逐张量相等 `true`，SHA256 见 `seed42_v2/fit_pair_summary_s42_v2.json`。
- 门控：`full_v2=0.302244 ≥ 0.299159`（历史基线）✅；Δglobal=+0.024518 ≥ 0.010 ✅；ΔF2=+0.000279 > 0 ✅ → **Stage1 gate PASSED**。
- 权重 SHA256：full `6f4e8a52…`，full_pair `09349f37…`；均无 shape_head、keys=140。
- `test_access = forbidden`，全程仅 dense_fog val，未访问 test。

## 3. 四项修复落实情况

1. **每轮重洗 + drop_last**：`train.py::epoch_batches(seed*1000+ep)`，403 帧取前 400、每轮随机丢弃 3 帧；两臂逐批同序；pair RNG 用局部 `seed+9999` 生成器，不污染主 RNG。19 项单测全过（含新增 2 项回归）。
2. **混淆矩阵口径**：`cm[pred,truth]`；TP/FP/FN 与 pair_confusions 方向统一；独立复算与 JSON 逐位吻合。
3. **SD 口径**：汇总用 `np.std(per_seed_means, ddof=1)`（Stage2 aggregate 时生效）。
4. **目录卫生**：`salsa_v2/` 独立目录、`seed{S}_v2/` 输出隔离、data 层硬禁 test。

## 4. 必须如实披露的边界（请一并审阅）

1. **ΔF2 不满足显著性**：Seed42 逐帧 F2 差的 bootstrap CI = **[-0.014368, +0.014718]**，序列块 CI = **[-0.016487, +0.014069]**，均跨 0。Stage1 门控按 GPT 指令只判 `ΔF2 > 0` 点估计，因此通过；但请勿据此宣称"F2 显著提升"。
2. **增益结构**：global mIoU 的 +0.0245 主要由 traffic-sign（class 19，IoU 0.0579→0.3417）与 trunk（class 16，0.0752→0.1975）贡献；逐帧口径下公共类（road/terrain/car/vegetation）小幅回退抵消，故 ΔF2 近 0。full_pair 臂 sign 预测帧数从 55 增至 72，伴随一定过度预测，与 v1 终考发现的空白帧误报方向一致。
3. **审计发现并已修复**：① 复评脚本权重路径多拼 `_v2`（已修，复评在修复后重跑）；② aggregate 中 LOSO 把逐帧 F2 差字段名误标为 `delta_global`（已修为 `loso_global` / `loso_F2` 两套，但该代码仅在 Stage2 汇总时执行，不影响本批 Stage1 结果）。两处均已本地 git commit。
4. **未落实的轻微项**：`independent_recheck.py` 与 `full_pair_val_audit.py` 中仍有 seed42 硬编码文案（这两个脚本仅审计 v1 权重，不参与 v2 评估，不影响本批数值）；训练日志 `val_frame_miou` 实为 batch8 级口径，不参与选模；`README.md` 仍是 v1 指令。
5. **协议说明**：`epoch_batches` 使用独立 generator（`seed*1000+ep`），与 s23 历史脚本的全局 RNG + DataLoader 帧序不同——这是 GPT 指令要求的改动，双臂内部公平性不受影响，但不宜声称"与 s23 帧序完全一致"。
6. **Stage2 未运行**：`three_seed_val_v2.json` 不存在；本批只含 Seed42。

## 5. 文件清单

- `00_本说明.md`：本文件。
- `01_结果/val_recheck_s42_v2.json`：Stage1 复评（数字源）。
- `01_结果/fit_pair_summary_s42_v2.json`：训练摘要（init SHA256、best mIoU、耗时）。
- `02_日志/unittest.log`：19 项单测日志。
- `02_日志/train_s42.log`：双臂 50 轮训练日志。
- `02_日志/run_stage1_recheck.log`：复评 + 门控日志。
- `03_源码/`：train.py、metrics.py、eval_v2.py、train_v2.py、run_v2.ps1、tests/test_v2_fixes.py。
- `04_逐帧CM/val_cm_full_v2_s42.npz`、`val_cm_full_pair_v2_s42.npz`：78 帧逐帧混淆矩阵，可独立复算全部指标。
- `.pth` 权重未打包（二进制不可审阅，SHA256 已在摘要中）。
