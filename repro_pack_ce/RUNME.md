# 复现包（CE 修正口径）运行说明

公开仓库路径：`https://github.com/HJY-060222/LiDAR-Seg-Adverse-Weather/tree/experiment/repro-pack-ce-20261220/repro_pack_ce`

脚本一律用包内相对路径；不依赖任何作者本机绝对路径。

## 第一步：还原被拆分的大文件（必需）
`frozen/ce_points_test.npz`（23 块）与 `frozen/ce_points_val.npz`（12 块）因超过 GitHub 单文件 100 MB 上限，按既有仓库约定拆为 20 MB 分块 `.partNNNofMMM`。下载后先运行：

```
python REASSEMBLE.py        # 按序拼接 + SHA256 全量校验，退出码 0 表示通过
```

## 第二步：重算表格与图
```
python scripts/recompute_from_points.py     # 从 CE 逐点缓存现算 Table3/5/6 与区间
python scripts/reproduce_figure_ce.py       # 从 CE 逐点缓存现算 Figure4/5/6
```
需 numpy/scipy/sklearn/matplotlib。

## 能复算 / 不能复算（诚信边界）
- **指标重算（可做）**：Table3/4/5/6 分数、AUPRC、闭环 mIoU_OF、74 序列区间均可从逐点分数与充分统计量现算。
- **端到端训练复现（本包不含）**：checkpoint、训练日志、原始 .bin/labels 受 SemanticSTF 再分发条款约束，不在包内；重训需原始数据。
- test 每配置只评一次；density proxy 标 protocol-inconsistent 禁作阳性。
- 表号见 `frozen/TABLE_NUMBERING.json`：旧 `t5` 实为 Table6；真正 Table5 由 `recompute_from_points.py` 现算。
