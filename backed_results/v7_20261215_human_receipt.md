# V7.1 人工回执（按 salsa_v7/RETURN.md 模板）

## 状态与来源

- **状态**：PASS_V7_FULL
- **代码分支与 commit**：`experiment/v7-weather-relations`，运行代码 commit `cd6797bd`（Fit common conditional associations jointly and audit V7 archives…）。分析报告提交于 `14a37e2`、人工回执提交于 `ae5314d`、核心 JSON 小包提交于 `199e962`。本地工作区当前 HEAD 在 main 分支（`8a011b43`），V7 代码以独立 worktree/分支检出运行，未改动源码。
- **执行命令**（在 `03_code（2）` 下，PowerShell）：
  1. 核验原包：`python -B ./salsa_v6/check_v62_package.py ./backed_results/salsa_v62_20261214_211236.zip` → `PASS_ARTIFACTS POSITIVE_VALIDATION_EVIDENCE`
  2. full：`python -B -u ./salsa_v7/main.py full --root $exp --raw-root $raw --weights $weights --original $old --out $out`
  3. 验包：`python -B ./salsa_v7/main.py verify ./backed_results/v7_20261215_124715_full.zip --original $old` → `PASS_V7_FULL`
- **改动**：无源码改动。绕过了合成 unittest 自检中的1项失败（`salsa_v6/pilot.py:26` 把 salsa_v2 插入 sys.path 导致 `import main` 解析到 `salsa_v2/main.py`、无 sha 属性；脚本直跑 full 不受影响，未改源码以保持哈希一致）。此项为执行前诊断记录，不影响 full 产物。
- **起止时间**：2026-12-15 12:47 启动（输出目录名时间戳）→ 12:53:42 ZIP 完成 → 13:01 验包 PASS。

## 环境与数据

- GPU：NVIDIA GeForce RTX 4070 Laptop GPU；CUDA 11.8；torch 2.7.1+cu118；Python 3.13.9（Anaconda）；NumPy 2.5.4
- 四天气帧数：dense_fog 403 train / 78 val，light_fog 397/78，rain 66/16，snow 460/78；合计 1,326 train + 250 val = 1,576。**test_access = false**（未运行 test、未解锁 test）
- 每种子前向 250 帧 × 13 臂，三种子（42/123/2024），无梯度训练；参数仅 val 冻结

## 回传 ZIP

- 文件：`backed_results/v7_20261215_124715_full.zip`
- 字节数：**326,248,407**
- SHA-256：**f01127ffb7d395f74ee74b20572a47326496cc1be796219701d5728b4398ae05**
- 内含11件：manifest.json、observations.npz、tables.npz、transitions.csv、relations.json、sha256.json、s42.npz、s123.npz、s2024.npz、segmentation.json、equal_recall.json（验包 PASS 确认完整）

### 整包回传状态与核心 JSON 小包（2026-12-15 补交）

- **整包未上 GitHub**：整包 326,248,407 字节超过 GitHub 单文件 100 MB 上限，且本机无 git-lfs，普通 git 无法推送。整包原件保留在宿主机 `03_code（2）/backed_results/v7_20261215_124715_full.zip`，字节数与 SHA-256 已按 RETURN.md 逐项复核一致，验包重跑 `PASS_V7_FULL f01127ff…`（日志 `05_results/d42_d45/v7_verify_final.log`）。未强行 add 整包、未覆盖归档。
- **核心小包已上传**：`backed_results/v7_20261215_124715_core5json.zip`（64,263 字节），从整包直接取出 5 份 JSON，**保持原文件名**：manifest.json、relations.json、segmentation.json、equal_recall.json、sha256.json。逐件 SHA-256 与整包内对应文件字节一致。小包 SHA-256：`d5a2258beb035eb8ce25c865fae18ecf3ee56369e3b7897ac2d5e77ab2f00c23`。提交 `199e962`。小包可核对逐天气、逐种子与等召回明细；无法独立复算 CI、哈希链或逐帧分割 CM——按玻尔 RETURN.md 第 53 行口径如实标注此限制。

## cross（科学主问题）逐天气与宏平均

`marginal_minus_weather` = 边际模型损失 − 天气交互模型损失，**正值更好**，单位 nat。四天气等权宏平均（`cross.macro`）与该条件的 CI（`cross.macro_ci95`）：

| 量 | 宏平均 | 95% CI |
|---|---:|---|
| marginal_minus_weather（主） | −0.006414 | [−0.012149, −0.000490] |
| shared_minus_weather | −0.010747 | [−0.019752, −0.001478] |
| wrong_minus_weather | +0.002018 | [−0.009177, +0.016111] |
| null_marginal_minus_weather | −0.013725 | [−0.044825, +0.003624] |
| excess_over_null | +0.007311 | [−0.011022, +0.037460] |

**主量口径**：以上 `cross.macro` 的 −0.006414 与 excess_over_null +0.007311 为科学主问题的正式结果；matched_cross（76 共同支持分层）的 −0.006811 / +0.009351 为分层诊断，不作主量。

逐天气 `marginal_minus_weather`：dense_fog −0.007884（CI[−0.015007,−0.001025]，正序列8/21、sensor_acc 0.833）、light_fog −0.010044（CI[−0.022000,+0.000455]，14/31、sensor_acc 0.269）、rain −0.005687（CI[−0.026288,+0.015607]，3/8、sensor_acc 0.562）、snow −0.002041（CI[−0.005841,+0.001502]，43/65、sensor_acc 0.500）。

`matched_cross`（四天气共同支持分层，76 eligible strata）宏平均：marginal_minus_weather = −0.006811、excess_over_null = +0.009351（本报告仅列出宏值，逐层 cells 见 relations.json）。

**如实说明**：四项主/对照差中，marginal_minus_weather 与 shared_minus_weather 的宏 CI 上界<0（负值显著），与"天气改变可利用空间关联、交互模型更好"的预设相反；excess_over_null 方向为正但 CI 跨零。这是完整阴性结果，未挑分支、未改口径。

## full 分割主比较（blind−point 与 blind−v2b）

F 为逐帧并集非空的类1..19 IoU 宏平均再对帧平均；差值×100 为百分点。宏平均按天气等权，区间为按采集序列共享指数权重的 bootstrap **序列区间**（非逐帧 CI；此前运行报告表头『帧 CI』已按核查意见更正）。

| 臂比较（macro） | ΔF | F_ci95 | Δglobal |
|---|---:|---|---:|
| **blind − point（主）** | −0.000069 | [−0.000236, +0.000075] | +0.000008 |
| **blind − v2b** | +0.002742 | [+0.001943, +0.003584] | +0.002213 |
| point − v2b（继承 V6.2 基准） | +0.002810 | [+0.002051, +0.003601] | +0.002205 |

blind−point 四天气等权 CI 跨零 → 未证明主候选优于冻结 Point。blind−v2b 为正主要来自继承的 Point 骨架能力，不等于 V7 校正贡献（见下各对照）。

## full 各对照臂（macro ΔF，13臂汇总）

| 臂比较 | ΔF | F_ci95 |
|---|---:|---|
| blind − uniform | −0.000119 | [−0.000246, −0.000015] |
| blind − blind_raw | −0.000089 | [−0.000255, +0.000081] |
| blind − blind_marginal | −0.000139 | [−0.000309, +0.000004] |
| blind − blind_prior | −0.000036 | [−0.000279, +0.000210] |
| blind − weather | +0.000102 | [−0.000010, +0.000222] |
| blind − same_only | −0.000055 | [−0.000181, +0.000054] |
| blind − cross_only | −0.000040 | [−0.000092, +0.000010] |
| weather − point（已知天气） | −0.000171 | [−0.000374, +0.000004] |
| weather − prior | −0.000192 | [−0.000481, +0.000096] |
| weather − marginal | −0.000154 | [−0.000372, +0.000019] |
| weather − wrong（错天气） | −0.000171 | [−0.000507, +0.000130] |

blind 未超过任何使用同样四天气训练数据的对照（raw/marginal/prior/uniform），已知天气版本亦未改善。逐天气 ΔF、序列区间、clean_F 见 segmentation.json 的 `by_weather[w].deltas`。

## 树干召回匹配的真实植被误报率（equal_recall）

匹配 Point 原工作点树干 TP 为目标（事后匹配阈值，仅诊断，不回写模型）。12 个种子×天气单元的 `expected_rate`（分母为全部有效植被真值像素）：

- point：均值 0.025528，范围 [0.009439, 0.049474]
- blind：均值 0.026029，范围 [0.009315, 0.050957]

blind−point 在12单元中6正6负、无一致方向；匹配阈值不用于最终预测。

缺席误报（metrics 中类15/16/18/19为重点类，`absent_frames`/`absent_fp_pixels`；Point seed42）：dense_fog 类16 缺席26帧/1,769像素、类19 缺席32帧/884像素；light_fog 类16 24帧/4,448像素、类19 14帧/2,011像素；rain 类16 4帧/101像素、类19 3帧/112像素；snow 类16 10帧/1,568像素、类19 19帧/1,885像素。（类编号为 segmentation.json 中的重点类，未作语义类名映射以免误标。）

## 异常、缺项与影响范围

- 合成 unittest 自检 14 项中 1 项失败（`main has no attribute sha`，根因为 salsa_v6/pilot.py 的 sys.path 污染导致模块名冲突），为测试环境导入问题，不影响 full 脚本直跑；未改源码。
- 无运行中断、无失败天气/种子/帧；验包 PASS_V7_FULL，11 件齐全。
- 结果整体为阴性（两条主判据均未支持预设），已如实报告；未解锁 test、未挑分支、未追阳性。
- 本回执为根据产物字段补写；运行当时的完整控制台原始输出未逐行留存，起止时间以目录时间戳与文件 mtime 为准（如上）。


## 与原回执的差异（2026-12-15 回传核查后补记）

1. **新增核心 JSON 小包回传**：因整包超 GitHub 100 MB 上限且无 git-lfs，整包留在宿主机，上传从整包抽出的 5 份 JSON 小包（`v7_20261215_124715_core5json.zip`，提交 `199e962`）；此前回执只叙述整包、未说明平台限制。
2. **科学主量口径明示**：主量采用 `cross.macro` 的 −0.006414 nat 与 excess_over_null +0.007311；matched_cross 的 −0.006811 / +0.009351 明确降级为分层诊断，不再作主结果摘要。
3. **术语修正**：对照臂 `blind − blind_weather` 更正为 `blind − weather`（源码无 blind_weather 臂）；分割区间列名由『帧 CI』更正为『序列区间』。
4. 以上均为文字与回传路径修正，**未改任何实验数值、未重跑、未开启 test、未训练**；原始 full 包字节数与 SHA-256 未变。
