# V5 跨高度留层验证

检验同一水平位置其他高度的证据，能否帮助冻结 V2b 区分树干和植被。首轮只运行浓雾 seed 42，固定 403 帧 train / 78 帧 val。主干只做前向，训练三个小头，使用独立目录保存实验。

## 宿主机执行

从仓库根打开 PowerShell。需要 Python、NumPy、CUDA 版 PyTorch、原始点云、带 point_idx 的距离图缓存和已有 seed 42 权重。终端出现非零退出码时，保留第一个报错及帧 ID。

```powershell
git pull --ff-only origin main
if ($LASTEXITCODE -ne 0) { throw 'Pull failed' }
$root = 'E:\大三\论文\Scratch_Experiment'
.\salsa_v5\run_v5.ps1 -ExpRoot $root -Python 'D:\Compiler\Anaconda\APP\python.exe'
```

默认从 `salsa_v2/outputs/v2b_seed42/` 读取 `best_full_lovasz_v2b_s42.pth` 和 `val_cm_full_lovasz_v2b_s42.npz`。若不在该处，追加 `-Checkpoint '完整权重路径' -ReferenceCM '完整矩阵路径'`。`-RawRoot` 可指定含 dense_fog/velodyne 的目录。输出默认是 `salsa_v5/outputs/dense_fog_s42`，如已存在请先检查结果，需要独立重跑才传 `-OutputDir` 指定新目录。

## 先验约定与验收顺序

1. 入口检查 CUDA 和回归测试，核验 split 和权重 SHA-256。复用 salsa_v2 的 forward_with_d1 和 ShapeRangeViewDataset，逐帧核对 point_idx 有效性及原始 xyz 的模长。每帧复现 V2b 混淆矩阵。矩阵为预测行、真值列，真值 1–19 有效，预测 0 计错。F 是每帧并集非空类的 mIoU 再等权平均，seed 42 约为 0.332377。对拍失败时先查来源和精度，保留报错。
2. 固定水平格宽 0.35 米、垂直层厚 0.40 米，坐标以传感器原点对齐。每个可见回波只读同柱严格高于或低于自身层的回波。两侧分别提取对数点数、最大层差对应的高度跨度、树干相对植被的 logit 差均值与标准差、水平 RMS 分散度、水平质心距。共享前向已有空间感受野，“留层”仅指统计量排除中心层。相同层、相邻柱和空洞均不能直接贡献。至少一侧有回波才允许修改。
3. coverage.json 给出可覆盖的“真树干被判植被”点数及逐帧理想修正收益。若该方向在支持区内全部纠正仍不足 +0.005，保存基线矩阵并停止。这是针对指定错误的投资规则，其他改变也可能影响 mIoU。
4. 只对原预测为 15/16 且有支持的点读出。三个 32→32→1 头从同一初始化开始，首 20 维是 d1，另 12 维分别为全零、同帧错配特征、正确特征。错配按距离档和上/下支持模式分组，组内置换整行，单例保留。changed_donors 计实际数值发生变化的行。逻辑差对照直接使用冻结分数。固定 12 轮、AdamW 0.002、每批 16384 个点，训练只用 train 上真值为 15/16 的相应点，以二分类交叉熵拟合原始 logit 差上的残差。验证集只用于评分。
5. 令 q = logaddexp(z15,z16)，m = z16−z15+δ。将两类 logits 改成 q−softplus(m) 和 q−softplus(−m)，保留合计概率，其他 18 个 logits 固定。对全部有效点重算 argmax，允许第三类胜出。apply_readout 用于单帧复现，抽三帧检查直接前向与缓存重放的 CM 一致。当前使用 CPU 分桶，部署耗时另测。
6. recovery_curve.csv 是验证集上的排序诊断。在原预测植被的同一可支持群体上，以误改真实植被为树干的点数为成本，以找回的真树干点数为收益。每个对照取不超过预算且整组同分点一起取舍的最大可达收益。原始 logit 差、d1、错配和跨高度均列出。正式成绩取固定模型的原始 argmax，第三类和反向变化一并计入。

## 交付与停止规则

回传 coverage.json、result.json、frames.npz 及实际生成的 recovery_curve.csv。保留三份小头权重。frames.npz 的每臂 CM 按帧保存，transitions_* 是汇总的 [旧预测,新预测,真值] 计数。clean_frames 根据训练序列前缀是否重叠判定；重叠帧计入既定全量指标。95% 区间对相同采集序列配对重抽 10000 次。

| 决策值 | 执行动作 |
|---|---|
| STOP_TARGET_COVERAGE | 上报覆盖，停止本配方。 |
| STOP_CURRENT_READOUT | 真实高度未同时达到 ΔF≥0.005、Δglobal>0、在自身误改成本下找回数严格高于三种对照。报告哪个条件失败。 |
| INCONCLUSIVE_NO_DISTINCT_CONTROL | 没有发生实际有效的特征错配，不能归因。 |
| INCONCLUSIVE_SEQUENCE_INTERVAL | 点估计过线，但对基线或学习对照的逐帧差值序列区间下界≤0。只报告待确认。 |
| ELIGIBLE_FOR_REPLICATION | 先导入围，回传核对后再决定其他种子。不能直接宣称最终成绩。 |

首轮无 test 入口。原创性、跨骨干泛化和端到端延迟均须另行验证。
