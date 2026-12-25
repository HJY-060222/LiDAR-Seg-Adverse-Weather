# S 级旗舰升级代码包（step26_S_upgrade）

配套《投稿打磨执行方案_A_B_C三级步骤.md》中已升级的 **S 级旗舰路线**。A 级已完成；本目录实现 A 之后全部剩余步骤的实验与审计代码。

## 诚信纪律（与既有 step12_p1 / step19 / step20 / step22 完全一致）
- 路径全部由 `__file__` 推导，支持 `EXP_ROOT` 覆盖，**无中文绝对路径硬编码**；独立产物目录 `04_runs/step26_S_upgrade/` 与 `05_results/final/d3e/step26_S_upgrade/`，不覆盖任何既有 run / 结果。
- 预注册先 SHA-256 冻结到 `06_archive/` 再评估；阈值只在 val / calibration 冻结；test / confirmation 每配置只评一次。
- 阴性 / CI 跨零如实报；负结果不删光；新增文献与数字零编造。
- **S3-1 冻结后须先 push GitHub 带时间戳 commit，再运行任何新测试评估**；WADS 新 confirmation 只评一次，绝不换种子重划或调阈值硬凑。

## 脚本清单
| 阶段 | 脚本 | 作用 |
|---|---|---|
| 底座 | `s26_common.py` | 路径推导、预注册冻结、jdump、指标薄封装（复用 p1_common/d3e_common.C） |
| S1 | `s1_1_matched_budget.py` | 同拒绝预算公平对比（B1，含配对 CI 与锚点断言） |
| S1 | `s1_2_budget_sweep.py` | 拒绝预算扫描曲线（0.5%–25% 全网格 30 点 + 关键预算 CI + 图） |
| S1 | `s1_3_calibration_diag.py` | 温度缩放校准诊断（T 仅 val 拟合，ECE/Brier + 单调不变性） |
| S1 | `s1_4_seqsplit_audit.py` | 序列互斥重训产物只读核查（列缺口，不盲目重跑） |
| S2 | `s2_1_amask_ce.py` | A-mask 统一 CE 3 种子重训（唯一改动=dec 掩码含 ignore） |
| S2 | `s2_2_cfrozen_cosine.py` | LiteUNet C-frozen 补 cosine 3 种子 + 语义 logits 逐点一致断言 |
| S2 | `s2_3_arms_table.py` | 4.10 五臂完整表（零训练，读既有产物，缺项标 not_evaluated） |
| S3 | `s3_1_protocol_freeze.py` | 主协议冻结 v3 + WADS 新盲测划分（seed 20261224）SHA-256 锚定 |
| S3 | `s3_2_t1_decoupled_train.py` | T1 冻结解耦头训练（new_Spre 冻结语义主干 + 独立 head） |
| S3 | `s3_3_t2t3_export.py` | T1 逐点缓存导出（与 ce_points_test.npz 同构）+ 语义逐点一致断言 |
| S3 | `s3_4_wads_blind_confirm.py` | WADS 新划分 calibration→confirmation 一次性盲测（--export / --eval） |
| S3 | `s3_5_external_forward.py` | Snowy Scenes / 跨天气单向 T1 纯前向对齐 |
| S4 | `s4_1_ref_doi_audit.py` | 文献 DOI 核对（离线格式 + 可选 Crossref 联网） |
| S4 | `s4_2_forest_plot.py` | 69/74 序列配对差森林图（Figure S1） |
| S6 | `s6_1_global_number_audit.py` | 全局数字/占位符/图表引用回归审计（只读扫描，--strict 可非零退出） |
| S6 | `s6_2_repro_pack_builder.py` | 复现包清单 + SHA256SUMS + README 骨架 + 硬编码路径兜底校验 |
| - | `run_all.py` | 总调度（默认 dry-run，仅打印计划，不自动运行） |

## 执行顺序与依赖
见 `python run_all.py`（默认只打印计划）。核心顺序：`S1 → S2 → S3-1（冻结+push）→ S3-2/3/4/5 → S4 → S6`。

S3 换 T1 主模型后，`s3_3_t2t3_export.py` 导出的 `T1_points_{test,val}.npz` 与既有 `ce_points_{test,val}.npz` 同构，S1 全部脚本只需加 `--points <T1_points_test.npz>` 即可在 T1 上零改动重跑。
