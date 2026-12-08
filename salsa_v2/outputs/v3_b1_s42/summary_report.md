# V3-B1 seed42 先导汇总（未碰 test）

**总体判定：NO_GO_SEED42**

## 原始 argmax 主表

| 臂 | F2 | ΔF vs CE | global | excl_sign | truck IoU | sign IoU | sign召回 | sign FP(32帧) | trunk FP | pred0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full_v2 | 0.30148 | +0.00000 | 0.30224 | 0.31752 | 0.12258 | 0.05789 | 0.0605 | 59 | 659 | nan |
| full_lovasz_v2b | 0.33238 | +0.03090 | 0.32787 | 0.33323 | 0.13784 | 0.24208 | 0.3299 | 808 | 1882 | nan |
| full_lovasz_all_s42 | 0.33102 | +0.02954 | 0.31003 | 0.31705 | 0.00000 | 0.19766 | 0.2632 | 691 | 392 | 0.00e+00 |
| undiluted_maxp | 0.35417 | +0.05269 | 0.31815 | 0.32005 | 0.00000 | 0.28778 | 0.4168 | 1218 | 978 | 0.00e+00 |
| B1_full | 0.32843 | +0.02695 | 0.31611 | 0.31985 | 0.08222 | 0.25639 | 0.3386 | 844 | 1409 | 0.00e+00 |

## 严格门槛（主候选 B1_full）

- FAIL delta_F_ge_0.030
- FAIL truck_iou_ge_ce
- FAIL sign_fp_le_150
- PASS pred0_frac_le_1e-4
- PASS sign_recall_ge_95pct_v2b
- PASS sign_iou_and_recall_gt_ce
- FAIL simple_control_frontier

> seed42 未过任一硬线即按任务单关闭本配方；不放宽召回、不排除 truck、不四舍五入。通过才允许同配置补 seed123/2024 和后续第二骨干。
