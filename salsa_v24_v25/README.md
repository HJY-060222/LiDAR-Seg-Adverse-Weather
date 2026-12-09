# salsa_v24_v25

按 `实验操作流程.docx` 的方向二十四、二十五预注册实现。

## 运行

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass; & "E:\大三\论文\Scratch_Experiment\03_code（2）\salsa_v24_v25\run_all.ps1"
```

顺序：单测 → 方向二十四 → 方向二十五。

## 边界

- 只读 dense_fog train/val；V2b seed42 冻结；零骨干训练；不访问任何 test。
- 方向二十四复用 V4 候选与干预产物，但**不重跑跨束干预**；supported 用 V4 Base 臂单边 margin，unsupported 用原始单次前向区域像素 margin。
- 方向二十五只用冻结 V2b 单次前向的帧级统计；`y_*`/`gtpx_*` 只作标签与可行性，不进分类器特征。
- 两方向阈值/强度均只用 train OOF 选定；val 一次性冻结评估；不访问 test。

## 产物

- `outputs/d24/`：features(ignore)、calibration、coverage.csv、operating_points.csv、val_cm.npz、paired_stats.json、v4_arms.json、decision.md
- `outputs/d25/`：frame_features(ignore)、feasibility、presence_oof、calibration、operating_points.csv、val_cm.npz、paired_stats.json、val_metrics.json、decision.md

阶段串联（帧级门控+候选验证）、trunk 扩展、其他天气、seed 123/2024 均需新书面授权。
