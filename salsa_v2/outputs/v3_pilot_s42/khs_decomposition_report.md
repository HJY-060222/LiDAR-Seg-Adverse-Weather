# V3 任务1：K/H/S 恒等式拆解报告（dense_fog val）

> 恒等式 F_frame = S/(K+H) 逐帧验证：max_abs_err = **1.11e-16**（阈值 1e-12，通过）。

## 三臂 3 种子均值

| 臂 | 平均 K | 平均 H | 平均 S/K | 平均 Δ_denom | 平均 F_frame |
|---|---:|---:|---:|---:|---:|
| full_v2 | 8.090 | 3.218 | 0.42360 | 0.13140 | 0.29220 |
| full_pair_v2 | 8.090 | 3.534 | 0.45829 | 0.15222 | 0.30607 |
| full_lovasz_v2b | 8.090 | 3.483 | 0.48306 | 0.15684 | 0.32622 |

## 按 K 分层（full_v2→v2b）

### K<=7（31 帧）
| 臂 | 平均 F | 平均 H |
|---|---:|---:|
| full_v2 | 0.29964 | 4.151 |
| full_pair_v2 | 0.31140 | 4.613 |
| full_lovasz_v2b | 0.35261 | 4.247 |
- 缺席类 H+1 事件（full_v2→v2b）: traffic-sign:8次/198px, trunk:4次/17px, other-vehicle:1次/1px, person:0次/0px

### 8<=K<=10（34 帧）
| 臂 | 平均 F | 平均 H |
|---|---:|---:|
| full_v2 | 0.30314 | 2.902 |
| full_pair_v2 | 0.31866 | 3.186 |
| full_lovasz_v2b | 0.32818 | 3.284 |
- 缺席类 H+1 事件（full_v2→v2b）: traffic-sign:6次/121px, trunk:1次/7px, other-vehicle:2次/10px, person:0次/0px

### K>=11（13 帧）
| 臂 | 平均 F | 平均 H |
|---|---:|---:|
| full_v2 | 0.24583 | 1.821 |
| full_pair_v2 | 0.26043 | 1.872 |
| full_lovasz_v2b | 0.25819 | 2.179 |
- 缺席类 H+1 事件（full_v2→v2b）: traffic-sign:0次/0px, trunk:0次/0px, other-vehicle:2次/3px, person:1次/11px
