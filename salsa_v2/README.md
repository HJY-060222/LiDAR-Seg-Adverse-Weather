# SalsaNextLite 与 V2b 基线

[当前 V5 入口](../salsa_v5/README.md) 使用这里的 data.py、metrics.py 和 models/salsa_full.py。V2b 使用 masked CE 与逐帧 present-only Lovász，475,060 参数。既有冻结浓雾逐帧 mIoU 为 0.226244，同轮 CE 对照为 0.209643。空白帧路牌误报仍高于 CE。train_v2b.py、eval_v2b.py、aggregate_v2b.py 分别用于训练、验证和三种子汇总。训练许可与测试许可分开；历史终考已封盘。

## 方向二十二 · 已关闭

B1 全量损失，seed 42，dense_fog val：逐帧 mIoU 增益 +0.026951，低于 +0.030；truck IoU 0.082218，低于 CE 的 0.122581；32 张无牌帧共 844 个 sign 误报像素，高于 150。三项可独立判停。等召回前沿曾把 78 帧均值误写成总像素，引用历史统计时先核对原字段与工作点。激活类别权重与缺席惩罚会同时改变梯度，须拆开干预。

B2 的 seed 42 先导中，路牌误报点 3×3 邻域含 label 20 的比例为零，树干仅 3.35%。停止当前局部干预，结论限于所测邻域与浓雾开发条件。

[实验止损记录与复现方法](../RETIRED_EXPERIMENTS.md)
