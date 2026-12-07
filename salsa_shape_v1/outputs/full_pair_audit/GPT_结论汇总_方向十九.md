# 方向十九完整结果汇总（给 GPT）

> 本文件由脚本从磁盘 JSON 逐字段读取生成，不手工抄数；生成时间 2026-12-07 18:22:35。
> 红线：未访问 test 划分；未修改任何既有资产；新产物仅写入 `outputs/full_pair_audit/` 与 `outputs/seed123/`。

## 0. 一句话结论

full_pair 在 Seed 42 与 Seed 123 两个独立种子上均稳定优于 full（全局 mIoU Δ = 0.014181 / 0.029220），序列级 LOO 最小 Δ 分别为 0.010684 / 0.024461。Seed 42 的 Part2 门控为 **ENTER_PART3**，Seed 123 的 3.4 判据为 **ENTER_SEED_2024**。但存在一处必须请 GPT 裁决的口径冲突（见第 5 节）：Seed 123 的 clean 组出现反转，且逐帧 union-present 的 95% CI 跨 0。

## 1. 协议与红线

- 数据：`dense_fog` train 403 帧 / val 78 帧；test 禁止访问。
- 评测：FP32、batch=1、eval、关闭 TF32 与 AMP；逐帧混淆矩阵为脚本内独立实现，不读取旧 `frame_cm_*.json` 与 `signal_summary.json`。
- 模型：SalsaNextLite（475060 参数，无 shape_head，双线性上采样），输入 `[range, intensity]` 2 通道。
- 公平性：两臂共享同一份初始化，逐张量校验相等；同帧序、同预算、同优化器配置。
- 旧基线 `04_runs/SALSA_s123` 默认不复用（无法逐字节复现初始化与批次顺序），双臂重新训练。

## 2. Part 1 源码与产物回传

- 回传目录：`E:\大三\论文\Scratch_Experiment` → `outputs/full_pair_audit/audit_bundle/`
- 源码文件 19 个（含 .py 行数与 SHA-256，见 `part1_bundle_manifest.json`）；结果产物 21 个。
- 单测结果：OK（1 个测试文件）。
- 环境：D:\Compiler\Anaconda\APP\python.exe；EXP_ROOT 与 STF_RAW_ROOT 已核对为中文原路径，无编码乱码。

## 3. Part 2 零重训深度复核（Seed 42）

- 权重键 full=140、full_pair=140；shape_head 均为 False / False。
- 2.1 一致性：full=0.299590，full_pair=0.313771，Δ=0.014181，base_consistent=True。gt[1:]>0 与 union>0 两种口径下类数均为 17，mIoU 一致。
- 2.3 F1（GT-present）：full=0.425062，pair=0.451591，配对 Δ=0.026529，paired bootstrap 95% CI=[0.012417,0.041722]，帧数 >/==/< = 52/0/26。
- 2.3 F2（union-present）：full=0.286581，pair=0.304054，配对 Δ=0.017473，paired bootstrap 95% CI=[0.003806,0.032210]，帧数 >/==/< = 46/0/32。
- 2.4 block bootstrap（按序列重采样，10000 次）：Δglobal 95% CI=[0.004841,0.028051]；Δframe 95% CI=[0.001098,0.037041]。
- 2.4 门控：LOO 最小 Δglobal=0.010684（≥0.005=True）；改善序列数=20；clean 组反转=False（clean Δglobal=0.010162）→ **ENTER_PART3**。
- **代码审计补充（重要）**：`full_pair_val_audit.py:491-494` 的 `enter_part3` 实际只检查三件事——LOO 全为正、改善序列数≥3、clean 组未反转（且 sign support>0）；`loo_min_ge_005` 虽在 `:485` 计算并写入 JSON，但**未接入决策**。本轮两个种子的 LOO 最小值（0.010684 / 0.024461）都恰好 >0.005，故不改变本次结论；但若任务书把该阈值作为硬门控，属实现遗漏，需 GPT 裁定。

## 4. Part 3 Seed 123 训练与复评

- 初始化 SHA256=`d53b0722a5386ff8056dda1ca10f5556cbcb0e177ce1fa450a0c6663249042cd`；shared_tensors_equal_at_init=True；legacy 决策=pair_train_fresh。
- 训练 best val mIoU：full=0.292820，full_pair=0.321998，Δ=0.029178。
- 独立复评：full=0.292808，full_pair=0.322028，Δ=0.029220。
- F1（GT-present）：Δ=0.022874，95% CI=[0.010886,0.035354]，帧数 >/==/< = 55/0/23。
- F2（union-present）：Δ=0.003415，95% CI=[-0.009562,0.016225]，帧数 >/==/< = 48/0/30。**该 CI 跨 0**。
- block bootstrap（10000 次）：Δglobal 95% CI=[0.016057,0.040521]；Δframe 95% CI=[-0.009122,0.014341]（frame CI 亦跨 0）。
- gate：LOO 最小 Δglobal=0.024461；改善序列数=19；clean 组反转=True；gate 决策=STOP_REPORT_TO_GPT。
- 3.4 判据：cond1 Δ≥0.005=True，cond2 frame>0=True，cond3 多序列改善（n=19）=True → **ENTER_SEED_2024**。

## 5. 需 GPT 裁决的口径冲突与边界

- **clean 组反转**：Seed 42 的 clean_no_overlap（5 序列 / 11 帧，sign support=704）Δglobal=0.010162 为正；Seed 123 同组 Δglobal=-0.004705 为负，因此 Seed 123 的 Part2 gate 判为 `STOP_REPORT_TO_GPT`（因 clean_reversal=true 且 sign support>0）。注意：这个 `STOP_REPORT_TO_GPT` **不是**"Part3 已完成所以上报"的流程提示，而是门控条件的**实质否决**；否决仅由 11 帧的点估计触发，且未给 clean 组单独算 CI，统计功效很弱。
- **判据不一致**：`part3_gate.py s123-decision` 的 3.4 判据只看 cond1/cond2/cond3，未把 clean_group_reversal 作为否决项，故输出 `ENTER_SEED_2024`。两处结论不同是脚本口径差异，不是数值错误。请 GPT 决定：按 3.4 补 Seed 2024，或先补更多种子覆盖 F2 CI 跨 0 与 clean 组反转。
- **逐帧效应弱于全局效应**：Seed 123 的 F2 与 block bootstrap frame CI 均跨 0；F1（GT-present）CI 为正。全局 mIoU 增益主要由 sign/trunk 类别贡献（见 overlap 组 sign IoU 0.0718→0.4164 / 0.0339→0.3826）。
- 双圈局部三维形状分支（`shape` / `shape_ce`）已正式 No-Go，本轮判定不补种子；本轮只验证 `full_pair`。

## 6. 文件清单（zip 内）

- `00_GPT_结论汇总.md`：本文件。
- `01_源码与Seed42产物/src/`：Part1 回传源码（19 个文件，含 tests 与 run 脚本）。
- `01_源码与Seed42产物/results/`：Part1 回传 Seed42 结果产物（21 个，含单测日志）。
- `02_方向十九复核/`：part1_bundle_manifest.json、part2_recheck.json、part2_recheck_s123.json、seed123_decision.json、fit_pair_summary_s123.json、full_pair_audit_and_s123_report.md、run_d19_s123.log。

## 7. 独立代码审计结论（两路交叉复核，只读）

审计范围：`full_pair_val_audit.py` 全文、`part3_gate.py` 全文、`main.py:cmd_fit_s123` 与 `train_one_arm`、`part2_recheck*.json`、`seed123_decision.json`、四份权重 SHA-256、split JSON。

**已逐项确认无误（不会凭空造出"改善"）：**
- 混淆矩阵 `cm[i,j]=count(pred=i,true=j)`，`miou_from_cm` 用列和作 GT support、行和作 pred 计数，TP/FP/FN 与 IoU 自洽；`union>0` 与 `gt>0` 两口径本轮均为 17 类且 mIoU 相同。
- `group_report` 的 `cf[:,19].sum()` 取的是列（GT），非行（pred），正确。
- LOO 真正剔除了整条序列的全部帧后重算；paired bootstrap 按帧、block bootstrap 按序列（21 块）重采样，单位与分位数正确。
- full / full_pair 加载的是四份 SHA-256 互不相同的 checkpoint，`strict=True`，无 shape_head、无串台；帧级 train∩val=0、val∩test=0，无泄漏。
- 两臂共享同一初始化文件；full_pair 臂才有 `raw_root`（pair loss 需要 xyz），full 臂无 pair loss；输出隔离在 `outputs/seed123/`，legacy 基线从未加载。
- 3.4 三条件的字段来源、阈值与 Part2 脚本一致（cond1=c21.delta、cond2=F2.paired_mean_delta、cond3=sign/trunk IoU 严格改善≥3），无字段误用。

**发现的真实问题（影响结论表述，不改变核心 Δ 数值）：**
1. **门控遗漏（严重）**：`GATE_LOO_MIN=0.005` 与 `loo_min_ge_005` 被计算但**未接入** `enter_part3`（`full_pair_val_audit.py:491-494`）。本轮数据恰好满足，结论未变；若任务书视其为硬条件，属实现缺失。
2. **clean 组否决无幅度阈值（严重）**：`not (clean_reversal and sign_support>0)` 只要有 1 个像素反转就否决。Seed123 仅 11 帧 / 704 sign 像素、Δ=-0.0047 即触发 `STOP_REPORT_TO_GPT`，且未给 clean 组单独算 CI。这是两套判据冲突的统计根源，非单纯"口径差异"。
3. **cond2 只看点估计（设计取舍）**：`part3_gate.py:57` 未检查 F2 的 95% CI（[-0.009562, +0.016225]）是否下界>0。按 3.4 字面"frame>0"实现无误；若隐含显著性要求则应改判。
4. **两处轻微文案问题**：seed123 JSON 中 `fn_claim_check.note` 与 `_historical_009852` 沿用 Seed42 硬编码文案，数值字段本身正确，但易被误读为 Seed123 结果。

**结论定性**：核心 Δ 数字（0.014181 / 0.029220）与训练协议可信，不是索引或口径错误产生的假象。`ENTER_SEED_2024` 在"忠实实现 3.4 字面判据"意义上成立，但与 Part2 gate 的 `STOP_REPORT_TO_GPT` 冲突属**判据设计差异 + 统计功效不足**，不是可忽略的流程提示，必须由 GPT 裁决。

## 8. 待 GPT 决策

1. 是否按 3.4 判据补跑 Seed 2024（同一冻结协议）。
2. 是否把 clean 组反转纳入 Seed 判据（当前 3.4 未纳入），以及 clean 组否决是否应设置幅度阈值 / CI。
3. 是否要求更多种子以压窄 F2 frame 置信区间。
4. 是否把 `loo_min_ge_005` 正式接入 `enter_part3`（当前计算但未使用）。
