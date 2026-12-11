# 方向29 功效补足与正式判红（d29_power_red）

## 目的

原方向29（`s64_s68_directions` 的 s66a/b/c）只用 dense_fog 36 序列 < 40 功效门槛，判定 `PILOT_ONLY（功效不足-关闭，黄）`，无法出定量结论。本实验为**解除功效不足**，把序列域扩展为四天气官方 train+val 合并，在足够序列数下按**不变判据**给出正式 `GO(绿)` / `NO_GO(红)`。

## 判红逻辑（为什么这样能变红）

- 红 = 正式否证"序列级早期预警可行"。前提是**功效达标**（序列≥40 且正类≥8），否则只能黄。
- 四天气序列规模：dense_fog 36 / light_fog 80 / rain 15 / snow 240，合并后远超 40。
- 功效达标后，若 AUROC < 0.75 或 CI 下界 ≤ 0.5 或 Holm 未优于全部基线 或 配对差非全正 → **NO_GO(红)**。
- 数据够而结果不达标即正式判红，不再用 PILOT_ONLY 逃避结论。

## 红线（不可改）

- 只读四天气官方 train + val；`test_access=forbidden`，永不访问 test。
- 判据阈值不变：AUROC≥0.75、CI 下界>0.5、Holm α=0.05、power ≥40 序列且 ≥8 正例。
- 冻结 V2b(seed42)权重前向，不训练骨干、不改 V2b 输出。
- 标签分位阈值只在 train 序列上确定并冻结。
- 跨天气序列ID加天气前缀 `<weather>|<seq>`，避免 LOSO 折串台。
- 重新预注册冻结后绑定 config 指纹；改协议须登记并删除冻结文件重跑。

## 文件

| 文件 | 作用 |
|---|---|
| `dr_common.py` | 复用 `s64_s68_directions/common.py`，定义本实验输出目录 `d29_power_red/outputs` 与合并逻辑 |
| `prereg.py` | 重新预注册冻结（数据定义扩展、判据不变） |
| `power.py` | 功效分析：Hanley–McNeil 近似估算达 80% 功效检出 AUROC≥0.75 所需序列数 |
| `build.py` | 四天气 V2b 前向 + 序列标签/早期特征构建（复用 s66a 口径） |
| `train.py` | 合并序列 LOSO MLP + 三基线 + 三种子（复用 s66b 口径） |
| `eval.py` | 正式判据（复用 s66c bootstrap/CI/Holm），功效达标后给 GO/NO_GO + 颜色 |
| `tests/test_power_red.py` | 8 项单测（纯 NumPy） |
| `run_all.ps1` | 一键入口（纯 ASCII，兼容 PS5.1） |

依赖：`s64_s68_directions/`（common.py、s66a/b/c.py 复用），`config.json` 的 d29 段。

## 运行

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass; & "E:\大三\论文\Scratch_Experiment\03_code（2）\d29_power_red\run_all.ps1"
```

可选 `-Only build,train,eval` 只跑某几步。单测先跑，不过就停；任一步失败即停后续。

## 产物

全部在 `d29_power_red/outputs/`：`prereg/`、`power.json/md`、`build.json`、`seq_table.csv`、`features.npz`、`oof_scores.npz`、`train.json`、`eval.json`、`d29/decision.json`、`decision.md`。

## 诚实边界

- 判红/绿仅针对"四天气合并域"这一新数据定义，不外推为所有域。
- 先导 AUROC≈0.5685 接近随机、不确定性标量基线更强，为负面信号；正式否证以本充足功效实验为准。
- `power.py` 的序列数估算是量级近似（Hanley–McNeil），如实报告，不事后改门槛追阳性。
