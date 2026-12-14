# V6 · 跨高度分层投票 / Leave-height-out band voting

> **当前任务为 [V6.2 Point 机制对照与测速](V62_RUN.md)。** 先读 [两包回传清单](V62_RETURN.md) 和 [原创性判断](V62_NOVELTY.md)。使用 run_followup62.ps1，保留原 17 件包。下方为历史流程，旧版 [V6.2](V6_2.md) 和 [V6.1](V6_1.md) 仅用于追溯。

## Quick start for the GPU host

V6 freezes V2b and trains four matching 1,972-parameter heads. It tests whether equal votes from different height bands improve on ordinary point pooling, and whether restricting winners to classes already predicted on the scan limits new false alarms. The first run uses **seed 42, dense_fog train/val only**.

Run the PowerShell blocks in section 1 from the repository root. Set the experiment root and Python executable to your actual paths. Use the second command variant only for custom checkpoint, raw data or reference paths. The script runs CUDA preflight, unit tests, full validation parity, a coverage gate, and then the eligible pilot. All fitted heads reuse the frozen backbone. No extra package beyond NumPy and PyTorch is needed.

**Send back the ZIP printed after `Return:`, the Git commit, exact command, decision and any local changes.** The ZIP contains coverage, results, a class comparison, per-frame confusion matrices and any trained readout weights. On error, send the first full traceback, failing frame ID, environment versions and partial outputs. Stop after this run. Do not bypass parity checks, tune on validation, start other seeds or run test. Section 4 defines the decisions.

**任务范围**：在冻结 V2b seed 42 的条件下，验证不同高度层的语义投票能否改善植被、树干、杆体和交通标志的识别。只读浓雾 403 帧训练集、78 帧验证集，训练 4 个小头。完成一次运行后回传 ZIP 并停止。主目录为 `salsa_v6/`，分支为 `experiment/v6-column-evidence`。

## 1. 直接运行（Windows 4070）

### 离线 ZIP 入口

如果收到 `SALSA_V6_seed42.zip`，解压到新目录。进入同时含有 `salsa_v6`、`salsa_v2` 和 `backed_results` 的解压根目录。参考矩阵已随包附带。下列命令只需填写本机实验根、Python 和 V2b 权重路径。用此方式时跳过下一节 Git 命令。回传时注明使用离线 ZIP，并附上 `Get-FileHash .\salsa_v6\pilot.py` 的输出。

```powershell
$exp = 'E:\大三\论文\Scratch_Experiment'
$py = 'D:\Compiler\Anaconda\APP\python.exe'
$ckpt = 'E:\大三\论文\Scratch_Experiment\03_code（2）\salsa_v2\outputs\v2b_seed42\best_full_lovasz_v2b_s42.pth'
.\salsa_v6\run_v6.ps1 -ExpRoot $exp -Python $py -Checkpoint $ckpt
```

### Git 分支入口

**先进入有真实权重的 LiDAR-Seg-Adverse-Weather 仓库根目录。** 根目录应包含 `salsa_v2` 和 `backed_results`。使用 PowerShell。先执行第一个代码块检查分支；若有未提交的本地代码，先保留工作并报告，避免自动覆盖、清理或暂存。

```powershell
git status --short --branch
git remote get-url origin
git fetch origin experiment/v6-column-evidence
if ($LASTEXITCODE -ne 0) { throw 'Fetch failed' }
git switch experiment/v6-column-evidence
if ($LASTEXITCODE -ne 0) { throw 'Switch failed' }
git merge --ff-only origin/experiment/v6-column-evidence
if ($LASTEXITCODE -ne 0) { throw 'Branch diverged' }
git log -1 --format='%H %cI %s'
```

第二个代码块运行一次。按实际环境修改前两行。已安装 CUDA PyTorch 和 NumPy 的 Python 即可。运行器先检查路径和 CUDA，再运行合成回归测试，最后才进入真实试验。单测中打印的合成数据进度不计入实验结果。

```powershell
$exp = 'E:\大三\论文\Scratch_Experiment'
$py = 'D:\Compiler\Anaconda\APP\python.exe'
.\salsa_v6\run_v6.ps1 -ExpRoot $exp -Python $py
```

| 必需资产 | 默认路径或核对方法 |
|---|---|
| 划分与缓存 | `$exp\02_processed\splits\dense_fog_split.json`，以及 `$exp\02_processed\rangeview\dense_fog\<frame_id>.npz`。键为 range、intensity、label、mask、point_idx。 |
| 原始点 | `$exp\01_data\SemanticSTF\dense_fog\velodyne\<frame_id>.bin`，每点五个 float32，顺序与生成 point_idx 时一致。 |
| V2b 权重 | 仓库内 `salsa_v2\outputs\v2b_seed42\best_full_lovasz_v2b_s42.pth`，文件 SHA-256 以 `07d1c9bf` 开头。脚本核对完整哈希。 |
| 参考矩阵 | 仓库内 `backed_results\salsa_v5_20261212\frames.npz` 的 v2b 字段。也接受原 V2b 参考 NPZ 的 cm 字段。按帧 ID 逐项核对 20×20 矩阵。 |

若使用独立工作树或权重另存，**用下面命令替代第二个代码块**。仅修改资产路径，保持协议。每次输出目录必须全新，失败目录先保留。

```powershell
$exp = 'E:\大三\论文\Scratch_Experiment'
$py = 'D:\Compiler\Anaconda\APP\python.exe'
$ckpt = 'E:\实际目录\best_full_lovasz_v2b_s42.pth'
$raw = 'E:\实际目录\SemanticSTF'
$ref = 'E:\实际目录\val_cm_full_lovasz_v2b_s42.npz'
.\salsa_v6\run_v6.ps1 -ExpRoot $exp -Python $py -Checkpoint $ckpt -RawRoot $raw -ReferenceCM $ref
```

## 2. 需要回传什么

**优先发 PowerShell 末行 `Return:` 后的整个 ZIP**，默认位于仓库根的 `backed_results/salsa_v6_s42_<日期时间>.zip`。同名目录保留原始文件。Git 默认忽略 NPZ 和 PTH，只发 commit 或截图可能漏掉关键证据。若回传至 GitHub，请在此实验分支的 backed_results 下只提交本轮明确文件，包含 ZIP，发回提交号与相对路径。不要合并到 main。

| 文件 | 审核目的 |
|---|---|
| `coverage.json` | 基线、权重/划分/源码哈希、有效候选数、错配实际变化数和理想修正空间。 |
| `result.json` | 首要判读依据。包含判决、训练损失、每臂 F/global/IoU/TP/FP/FN、11 张 clean 帧、序列区间、无真值误报统计和 GPU 峰值。 |
| `frames.npz` | 必传。ids、seq、v2b、ideal，以及执行过的各臂逐帧 CM。transitions_* 维度为 [原预测, 新预测, 真值]，在全验证集可修改点上累计，含维持原类者。 |
| `comparison.csv` | 各模型及四类的主表。blank_fp_pixels_total 为该类无真值帧的误报像素整数总数，另列空白帧总数与触发帧数。 |
| `local.pth`、`mismatch.pth`、`point.pth`、`height.pth` | 通过覆盖检查时保存的四个读出头；提前停止时无须补造。 |

同时用文字发回 **Git 提交号、运行命令、最终 decision、是否有本地改动**。若有改动，附实际运行文件或 diff。遇到异常时停止并回传第一条完整 traceback、首个异常帧、Python/PyTorch/CUDA 版本与已有输出。尤其是 SHA、点索引、帧序或基线 CM 不一致时，应查输入来源，禁止跳过校验、替换常量或自行改门槛。没有形成完整报告的运行标记为执行失败。

## 3. V5 教训与 V6 机制

V5 在相同误改 2249 个植被点的比较下找回 2693 个树干点，但逐帧增益仅 +0.001685，未过 +0.005。其无树干帧累计 FP 从 1882 升到 2525，且仅新增一个点就可能让一个类进入逐帧并集分母。仅靠抑制新类别无法保证解决全部误报。V6 对此提出以下待验证假设。

1. **各高度层等权。** 按 0.35 m × 0.35 m × 0.40 m 分桶。对每点查询同一水平柱内严格低于、高于本层的证据。每个有回波的层先平均四类的完整 softmax 概率，再在上下两侧分别按层平均，防止稠密层主导。每侧另提供层数对数、高度跨度、质心离散度和中心水平偏移。V2b 原特征已有感受野，排除自身层只适用于新统计量。
2. **四类有限竞争。** 只有原预测为 vegetation=15、trunk=16、pole=18、traffic-sign=19，且至少存在另一高度层时，才允许重分。其余预测保持原样。推理时限制四类的赢家必须在本扫描原始有效回波预测中出现过。规则只读回波和预测，不用真值。ignore 回波也可能触发类别，因此仍需检查有效标注范围的实际误报。
3. **训练对齐全帧。** 原 d1 的 20 维特征拼接 16 维上下文，36→48→4，1972 个新增参数，末层零初始化。固定 12 轮、每批 8 帧、AdamW 0.002、weight decay 0.0001。对可修改点计算四类条件 CE，加 0.5 倍逐帧软 Jaccard 损失。Jaccard 包含不可修改点的固定混淆计数和可修改点的软计数；其他真值类别仍在并集内产生误报代价。主干不更新。训练时四类全部竞争，赢家限制只用于推理。
4. **同预算对照。** local 只看 d1；mismatch 在同一帧、距离档和上下支持条件内错配上下文；point 以回波数加权各高度层的语义投票，几何描述不变；height 为规定的主候选；unguarded 是同一个已训练 height 头去掉赢家限制的复评，无第五次训练。所有头使用相同的共有初始化和批次顺序。比较真实上下文与错配、层均值与点均值、启用与关闭限制三组差值，按实际对照结果归因。

## 4. 读数和停止条件

F 为有效真值 1–19 上逐帧的 union-present mIoU 均值。global 在各帧混淆矩阵累计后计算。行是预测，列是真值。按 21 个采集序列配对重抽 10000 次。基线 F 约 0.332377，global 约 0.327866，32 个无牌验证帧共 808 个 sign FP。clean 为与训练序列前缀没有交集的 11 帧，仅作敏感性分析。

| 结果 | 下一步 |
|---|---|
| STOP_COVERAGE / INCONCLUSIVE_NO_DISTINCT_CONTROL | 支持区理想修正差值低于 +0.005 或无有效错配，回传四份诊断文件即可。ideal 利用真值，只作诊断。 |
| STOP_ACCURACY | 主候选 ΔF < +0.005 或 Δglobal ≤0。保留实测，不切换“最优臂”。 |
| STOP_NO_CONTEXT_GAIN / BAND_WEIGHTING_UNSUPPORTED | 真实上下文未胜过 local 或 mismatch，或等层投票未胜过 point。相应机制缺乏支持。 |
| HOLD_BLANK_FP | 树干或标志牌空白帧 FP 总数高于冻结 V2b，交付逐帧证据供复核。 |
| INCONCLUSIVE_SEQUENCE_INTERVAL | 点估计通过，但对 V2b 或三个训练对照之一的 ΔF 序列区间下界 ≤0。 |
| ELIGIBLE_FOR_REPLICATION | 仅表示已有理由考虑补种子；等审核后决定。 |

首批所有状态均回传后停止。本阶段不访问 test、不扫 val 参数、不自动补种子。先导成功也还需要跨种子、独立序列、原创性与真实端到端时延验证。
