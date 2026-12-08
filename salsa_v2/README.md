# SALSA-shape 独立新版工程

按《SALSA 双圈局部三维形状对比：代码实施任务书》2026-12-07 版实现。首轮只交付 train/val 路径与 seed 42 双臂验证；**不暴露 test 入口**。

## 运行

```powershell
& "E:\大三\论文\Scratch_Experiment\03_code（2）\salsa_shape_v1\run_all.ps1"
```

顺序：单测 → smoke → parity → audit（开训前几何/上界/激活率）→ bench-1epoch（耗时显存硬门）→ fit --pair（seed 42 双臂 50 轮）→ val-report → manifest。
只跑开训前检查不训练：加 `-SkipFit`。只跑单项：

```powershell
python main.py smoke --device cuda
python main.py parity --legacy-code "E:\大三\论文\Scratch_Experiment\03_code" --seed 42 --weather dense_fog --device cuda
python main.py audit --seed 42 --weather dense_fog --device cuda
python main.py bench-1epoch --seed 42 --weather dense_fog --batch 8 --device cuda
python main.py fit --pair --seed 42 --weather dense_fog --batch 8 --device cuda
python main.py val-report --seed 42 --weather dense_fog --device cuda
python main.py manifest
```

输入根只读：`EXP_ROOT`（默认 `E:\大三\论文\Scratch_Experiment`）、`STF_RAW_ROOT`（默认其下 `01_data\SemanticSTF`）。
输出隔离：`SHAPE_OUT`（默认本目录 `outputs`）。旧源码 `03_code` 仅 `parity` 时只读引用。

## 实测记录（2026-12-07，RTX 4070 Laptop）

- **parity**：old full / new full / 零残差 shape 三行 global_miou 全为 0.29916936；logits 最大差 0、有效点预测差异 0。历史 0.299159 差 1.036e-5，**略超任务书 1e-5 容差**，来自精度（FP32 0.299169 / AMP 0.299146）与 cuDNN 版本；按任务书要求写明实际值，不更改评估器追数。三行实现互相严格一致。
- **mIoU 口径**：代码用 `s07::global_miou`（union>0 的存在类，17 类），与历史 0.299159 一致；任务书 8.1.4 写的 gt 存在类口径在 dense_fog val 得 0.391，与之不符，已在 parity.json 的 note 记录。
- **audit**：xyz 欧氏模长 vs npz range 最大误差 7.63e-6 m（<1e-4）；两圈支持率 trunk 0.535 / sign 0.565 / pole 0.426；≥35m sign 0.777；理想修正上界 +0.0616；batch=8 的 L_pair 激活率 1.0。
- **bench-1epoch**：1 epoch 105.46 s，外推 50 轮 1.46 h；峰值 allocated 2063 MiB / reserved 2644 MiB；两道门（<5h、<8188*0.9 MiB）均通过。
- 单测 15 项全过；smoke 参数 475060/2788/477848，零残差 maxdiff=0。

## 目录职责

| 文件 | 职责 |
|---|---|
| `models/salsa_full.py` | 严格移植 SalsaNextLite bilinear，strict 加载旧权重 |
| `models/local_shape.py` | 34 偏移双圈、6 维边、零填充 max、support 门控、分块 gather |
| `models/salsa_shape.py` | 2788 新增参数、末层零初始化、目标 logit 门控 |
| `data.py` | 冻结 split、label20→0、s02 的 `row=63-ring` 投影 |
| `metrics.py` | 双口径 mIoU、TP/FP/FN、失败样例、三对双向混淆 |
| `train.py` | 双臂公平训练、CE + L_pair、λ ramp |
| `main.py` | manifest/smoke/parity/audit/bench-1epoch/fit/val-report |
| `tests/test_shape.py` | 合成与真实帧单测 |

## 2026-12-07 复核修复（首轮结果作废）
首轮 fit 虽得 delta +0.0067，但复核发现致命 bug：`salsa_shape.py` 未把 `support_map` 放进 stats，
导致 `pair_loss` 50 轮从未执行（日志 l_pair=0），增益只来自多出的参数与 CE，**不代表形状对比**。
本轮修复清单：
1. `support_map` 进入 stats；`pair_loss` 改线性索引取 logit（原用 (n,3) 取到坐标值）。
2. `train.py`：两臂显式加载同一 init 权重；CSV 增加残差均值/分位数、常数偏置标记、每对每方向样本数。
3. `main.py`：fit 记录共享张量哈希一致校验；audit 的 L_pair 激活率改按训练集 403 帧（任务书 8.1.6）。
4. 新增 `perm-control` 冻结几何负对照命令（置换整组 inner/outer，保留 d1/计数/支持）。
5. 修 `misclassified_examples` 3D 解包、`pair_confusions` tuple 键、perm 设备不一致、样本键 `->`/`to` 不匹配。
复核后 17 项单测全过，parity 三行一致（logits 差 0），真实 batch 验证 L_pair=0.98、3 对激活、shape_head 有非零梯度。

## 玻尔归因链（2026-12-07，不补三种子）
先导线保留但暂停"三维形状"路线，先做收益归因。一键：`& "...\run_attribution.ps1"`（前置：已跑过 run_all.ps1）。
- `export-val-logits`：best_full 对 val 前向存 FP32 logits，存成 (H*W,20)，零训练。
- `bias-check`：按采集序列把 val 78 帧分成校准39/评价39（互斥、同序列不跨组）；只在校准帧坐标上升拟合目标类偏置（sign_only 与 four_target），只在评价帧报告；shape/full 在同一批评价帧自洽重算，不依赖逐帧 CM 文件。
- `fit-ablation`：复用主实验 init_full，跑 full_pair（full+同一L_pair）与 shape_ce（shape+仅CE），同帧序/预算/选模/L_pair/RNG。
- `signal-summary`：汇总四组 + 偏置 + 置换，算排除 traffic-sign 的 mIoU（exact 与玻尔公式双口径），按情况 A/B/C/INCONCLUSIVE 判读。情况 C 严格需要同时满足「shape 明显超过两消融」且「几何净优势≥+0.005」；只超消融但几何不特异判 INCONCLUSIVE，不可宣称三维形状、不进三种子。消融结果缺逐类报告时写入 ablation_warnings，不把 None 当 0。

五轮检查修复：bias_check np.where 越界、导出 logits 通道维错置致 mIoU 假低、旧逐帧CM frame_id 错配（改自洽重算）、train.py 缺 ShapeHead import、紧凑表示性能。

## 证据等级提醒

首轮 seed 42 验证若通过，只能说明"整套候选在低预算两圈形状上有正向信号"。是否宣称学到了三维形状，须做冻结几何负对照（置换 inner/outer，保留 d1/计数/支持，inner−outer 重算）；若正确几何与置换同样好，不能宣称形状收益。补种子、一次性 test 与端到端 bench 属下阶段，首版 CLI 不暴露 test 入口。

## 方向二十二逻辑闭环（只读汇总，不训练/不推理/不碰 test）

一键运行：

```powershell
& "E:\大三\论文\Scratch_Experiment\03_code（2）\salsa_v2\run_direction22_closure.ps1"
```

前置：已存在 `outputs/v3_b1_s42/`、`outputs/v3_pilot_s42/`、`outputs/v2b_final_test/` 的锁定产物。脚本先跑全量单测，再审计产物一致性/红线，最后生成 `outputs/direction22_closure/` 下的闭环 JSON、报告、证据表与门槛表。若审计失败则中止，不生成论文级报告。
