# 预注册 d3e_e8

- 按seed42语义头逐帧mIoU分高/中/低三组，报各组dec AUPRC
- AUPRC按组内逐点计算；三组接近则支持判头不依赖分割质量
- 低mIoU组显著更高则写'部分捕获分割失败模式'+J-correctness对照
- 逐帧mIoU从test_points.npz的pred/label按seq块近似(无独立帧ID字段,如实声明)
- 零新增test前向

SHA-256: 991d45a34027cfc0ad5865436066801a0086378e22c3e605d3031165e87e8b49
