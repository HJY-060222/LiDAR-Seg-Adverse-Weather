# 冻结 V2b 的水平采样相位实验

## 问题

现有 SalsaNextLite 编码器有两次横向 stride=2。将同一扫描的起始列循环移动 0、1、2、3 列，网络会用四套不同位置的粗格点处理完全相同的物理回波。将预测滚回原坐标后，可以直接测量差异。与逐束删除实验不同，这里保留所有回波，四个条件作用于全部有效像素。像素的真实类别和空白帧身份只用于评分。

候选在每个点使用与它深度相近且有回波的粗网格中心作为相位可靠性线索。对于原列 j、偏移 s，左右粗中心为 j−((j+s) mod 4) 和其右侧第 4 列，水平方向循环，取同一扫描行。两中心分别按水平线性距离系数 β 加权。定义

    w_s(i) = 0.1 + Σ_a β_a mask_i mask_a exp[−|r_i−r_a| / (0.10 max(r_i,r_a,1m))]
    z(i)   = Σ_s w_s(i) z_s(i) / Σ_s w_s(i)

这里 z_s 是各相位对齐后的整网 logits。真实深度与空洞仅构成假设性的质量指标；卷积的实际感受野跨行跨列。以上数字是首轮固定设置，禁止在 val 上扫描。方法只调用 seed 42 的已冻结 V2b，新增训练数为 0。四相位融合需要四次前向，另加一次 shift=4 作诊断；本实验不提供部署延迟结论。

## Windows 数据机执行顺序

推荐从 GitHub 仓库根目录打开 PowerShell，使用下列入口。程序读取已有 V2b 权重和 78 张浓雾验证帧；权重、数据和参考矩阵在实验主机上另存。将示例路径替换为实际位置。

```powershell
git pull --ff-only origin main
if ($LASTEXITCODE -ne 0) { throw 'git pull failed' }
$root = 'E:\大三\论文\Scratch_Experiment'
$weights = 'E:\实际权重目录\best_full_lovasz_v2b_s42.pth'
$reference = 'E:\实际回传目录\03_逐帧CM\val_cm_full_lovasz_v2b_s42.npz'
.\salsa_phase_pilot\run_phase_s42.ps1 -ExpRoot $root -Checkpoint $weights -ReferenceCM $reference
```

入口默认使用仓库同级的 `salsa_v2` 源码；可传 `-Python 'D:\venv\Scripts\python.exe'` 指定环境，或用 `-SourceDir` 指向数据机原版 `salsa_v2`。脚本检查输入、CUDA 和单测，再运行验证。默认输出到 `salsa_phase_pilot/outputs/phase_s42_val_run1/`。若目录已存在，先检查其中是否已有完整结果。回传 `result.json` 与 `frames.npz`；权重哈希或逐帧 CM 不符时，回传首个错误及帧 ID。完整流程使用 val，不训练或评估 test。

手动运行或使用独立压缩包时，在含 phase_pilot.py 的目录使用以下等价命令：

```powershell
$root = 'E:\大三\论文\Scratch_Experiment'
$src = 'E:\实际代码目录\salsa_v2'
$weight = Join-Path $src 'outputs\v2b_seed42\best_full_lovasz_v2b_s42.pth'
$ref = Join-Path $src 'outputs\v2b_seed42\val_cm_full_lovasz_v2b_s42.npz'
python -m unittest discover -s . -p 'test_phase.py' -v
if ($LASTEXITCODE -ne 0) { throw 'Unit test failure' }
python phase_pilot.py --source $src --root $root --weights $weight --reference $ref --device cuda --out phase_s42_val_run1
if ($LASTEXITCODE -ne 0) { throw 'Pilot failed; inspect first mismatching frame or path' }
```

使用原工程 `models/salsa_full.py`、`data.py`。参考 CM 可取 V2b 三种子回传包的 `03_逐帧CM/val_cm_full_lovasz_v2b_s42.npz`。程序先核实 checkpoint 文件 SHA，再逐帧复现 78 张 dense_fog val 的全部混淆矩阵。输出目录须为新目录，成功后回传 result.json 和 frames.npz。无 test 入口。真实数据缺失时只运行单测，不生成示例成绩代替实验。

## 结果决策（先导用途）

1. 检查 shift=4 在左右各剔除 256 列后的 argmax 变化点数。同一 stride-4 相位在图像内部应近似复现；若内部出现明显差异，先查额外下采样、填充、插值与坐标对齐，暂停机理归因。同时看 full 与 interior 两张表，排除仅由扫描接缝引起的假象。
2. `correct_if_available` 用真值从四相位中挑能预测正确的一项，其余点保留原预测。它是只计算“可以直接修正多少错点”的理想诊断，不是可部署方法，也不是所有 mIoU 融合规则的严格上界。
3. 均匀四相位 logits 平均是强对照；`wrong_phase` 把同样的几何权重沿相位轴错配两格，计算量和权重分布完全相同。若只有均匀平均获益，归因于多次预测，不主张几何对应机制原创。
4. 本次预设值得投资的线：geometry 对 V2b 全图逐帧 mIoU 提升至少 0.010，global 差为正；对 uniform 和 wrong_phase 的全图逐帧差都至少 +0.003，且 interior 两项差均为正。逐序列配对区间、路牌召回及空白帧误报一起回传。点估计达到但序列区间跨零时，只能视作待复核先导。如果几何错配与正确对应持平，停止这套权重公式。此先导不会自动开训练。

后续若信号成立，先用其余已训练种子复核，再研究同预算的两相位实现或单前向学生；任一压缩版本都要重新同强对照比较并实测 4070 端到端 p95。已有 APS 与 RangeFormer 等研究，单纯移动输入、相位采样或投票不能宣称首次提出；独立研究命题仅是逐回波几何能否预测相位特有错误，以及这种对应能否产生可部署的净收益。

## 补充对照与单前向的可达上限

同一轮额外导出 occupancy（只看有效回波、不给距离差权重）、center_only（直接取采样中心与本列重合的相位）。它们复用已有四份 logits，增加的骨干前向次数为零。先按原判据筛选，再检查几何是否超过这两个更简单的对照。若只超过均匀平均却没有超过 occupancy，不能把增益归功于距离一致性。若新版本的输入包只返回旧版结果，旧版判断照常保留，补充项记为未测。

single_phase 另行检验节约算力的可能性。部署函数 single_forward 仅依赖输入距离和 mask，在运行网络前计算四套几何权重；在相位分歧大的像素上优先考虑权重较高的相位，为整帧选一个水平偏移，只跑一次 SALSA，再对齐输出。其单前向实现在合成数据上与完整先导中同一相位的预测一致，实际时延待测。报告中的 single_phase_frame_oracle_delta_F 是逐帧取四个真实单相位 F2 的最大值、再减原相位 F2 的均值。在“每帧仅选一个未重训的相位”这个明确范围内，它是严格上界。若上界本身低于 +0.010，即可排除整帧相位选择作为获取一个百分点增益的方案；不据此否决逐像素融合。单相位结果用于独立诊断，不替代或挽救主候选的预设判定。
