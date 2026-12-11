# 方向24 定论诊断报告

- 状态：**NO_GO**
- 原因：门槛召回 0.3134 下：Base FP=695(recall=0.3137,miou_drop=-0.0002)；Random FP=680(recall=0.3137,miou_drop=-0.0006)；Beam FP=684(recall=0.3134,miou_drop=-0.0004)；方向22封存前沿 FP=352.0(32无牌帧)，FP<=150 且 mIoU损失<=0.005 且严格优于前沿 -> 全部未达标

## 步骤1 召回天花板

- 全候选天花板=0.329899；supported 天花板=0.291775；门槛=0.313404
- 分支：瓶颈在验证器阈值 -> 进入步骤2

## 步骤2 门槛召回下的操作点

- Base: 阈值=0.216776 recall=0.313676 blank FP=695 F2=0.332428 global=0.328070 miou_drop=-0.000205

- Random: 阈值=0.222847 recall=0.313676 blank FP=680 F2=0.331860 global=0.328460 miou_drop=-0.000595

- Beam: 阈值=0.216259 recall=0.313433 blank FP=684 F2=0.332270 global=0.328231 miou_drop=-0.000365

## 步骤3 等召回前沿对比

- Base: FP=695 vs 前沿=352, 严格更优=False, FP<=150=False, mIoU=True -> RED
- Random: FP=680 vs 前沿=352, 严格更优=False, FP<=150=False, mIoU=True -> RED
- Beam: FP=684 vs 前沿=352, 严格更优=False, FP<=150=False, mIoU=True -> RED
