# 方向二十二逻辑闭环报告

**闭环状态：LOGIC_CLOSED_FOR_PAPER**

## 1. 最终裁决

- V2b：PASS_BEYOND_SALSA_V2B（冻结四天气 test 已封盘）
- B1：NO_GO_SEED42；配方关闭，不补 seed123/2024，不上 CENet，不开放 V3 test。
- B2：NO-GO；当前浓雾/seed42/邻域机制下归档为阴性证据。

## 2. 强基线证据（V2b）

- dense_fog F2 = 0.226244
- dense_fog 对 CE ΔF2 = 0.016601
- frame bootstrap CI95 = [0.013468441984232813, 0.019749838137156372]
- 四天气等权 ΔF2 = 0.015359
- 相对历史 SALSA = 0.012907

## 3. B1 原始 argmax 主表（dense_fog val）

| 臂 | F2 | ΔF | global | excl_sign | truck IoU | sign IoU | sign召回 | sign FP | trunk FP | pred0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full_v2 | 0.30148 | 0.00000 | 0.30224 | 0.31752 | 0.12258 | 0.05789 | 0.0605 | 59 | 659 | n/a |
| full_lovasz_v2b | 0.33238 | 0.03090 | 0.32787 | 0.33323 | 0.13784 | 0.24208 | 0.3299 | 808 | 1882 | n/a |
| full_lovasz_all_s42 | 0.33102 | 0.02954 | 0.31003 | 0.31705 | 0.00000 | 0.19766 | 0.2632 | 691 | 392 | 0.000000 |
| undiluted_maxp | 0.35417 | 0.05269 | 0.31815 | 0.32005 | 0.00000 | 0.28778 | 0.4168 | 1218 | 978 | 0.000000 |
| B1_full | 0.32843 | 0.02695 | 0.31611 | 0.31985 | 0.08222 | 0.25639 | 0.3386 | 844 | 1409 | 0.000000 |

## 4. 严格门槛

| 判据 | 状态 | 阈值 |
|---|---|---|
| 逐帧 ΔF ≥ +0.030 (delta_F_ge_0.030) | FAIL | 0.03 |
| truck IoU ≥ 同 seed CE (truck_iou_ge_ce) | FAIL | 0.12258129875392564 |
| 无牌帧 sign FP ≤ 150px (sign_fp_le_150) | FAIL | 150 |
| 有效点 pred==0 比例 ≤ 1e-4 (pred0_frac_le_1e-4) | PASS | 0.0001 |
| sign 召回 ≥ V2b 95% (sign_recall_ge_95pct_v2b) | PASS | 0.31340444516547694 |
| sign IoU 与召回均高于 CE (sign_iou_and_recall_gt_ce) | PASS | 0.05789228620207978 |
| 严格优于简单对照前沿 (simple_control_frontier) | FAIL |  |

## 5. 简单对照止损

- B1_full 原始点：recall=0.338579, sign FP=844.0
- V2b 可达前沿 FP：{'bias': 11.73076923076923, 'gate': None, 'minpix': None}
- undiluted_maxp 可达前沿 FP：{'bias': 11.0, 'gate': 11.833333333333334, 'minpix': 14.153846153846153}
- 严格优势：False；因此 B1 不作原创晋级。

## 6. Step0、成本与归因边界

- 温度 T_u/T_v=0.25/0.25，λ_d=0.009126822216831986, λ_v=1.0049661076108627
- 单 epoch 17.884s，峰值 2108.91357421875 MiB / reserved 2764.0 MiB
- B1_full 训练 860.6872982978821s；undiluted_maxp 840.4038240909576s
- CE_to_V2b_s42: ΔS=0.042403, ΔH=-0.011507, ΔF=0.030896, max_err=6.94e-17
- CE_to_V2b_s123: ΔS=0.038317, ΔH=-0.009438, ΔF=0.028879, max_err=9.02e-17
- CE_to_V2b_s2024: ΔS=0.039840, ΔH=0.002456, ΔF=0.042295, max_err=7.63e-17
- CE_to_LovaszAll_s42: ΔS=0.020432, ΔH=0.009110, ΔF=0.029542, max_err=1.11e-16
- Lovász 系数：Lovász 项系数由 1/K 变 1/19；CE 梯度本身未按 K/19 缩放。
- 严格判据：seed42 Lovász-all 0.33102-CE 0.30148=+0.02954 < +0.030，严格判据未过，禁止先四舍五入。
- OOF 边界：偏置/门控/min_pix 的折外仅指偏置层；若骨干曾训练该折，只能称训练内冻结分数，不能称整模型 OOF。

## 7. B2 与 clean/overlap

- B2：NO-GO — sign FP 3x3 label20 覆盖=0；trunk 仅 3.35%；不跑 trunk 特供版
- full_v2_s42: clean=11 frames F2=0.20133, overlap=67 frames F2=0.31792
- full_lovasz_v2b_s42: clean=11 frames F2=0.21277, overlap=67 frames F2=0.35201
- full_lovasz_all_s42_s42: clean=11 frames F2=0.20415, overlap=67 frames F2=0.35185
- undiluted_maxp_s42: clean=11 frames F2=0.21587, overlap=67 frames F2=0.37688
- B1_full_s42: clean=11 frames F2=0.19549, overlap=67 frames F2=0.35026
- full_v2_s123: clean=11 frames F2=0.20158, overlap=67 frames F2=0.30422
- full_lovasz_v2b_s123: clean=11 frames F2=0.22457, overlap=67 frames F2=0.33406
- full_v2_s2024: clean=11 frames F2=0.21087, overlap=67 frames F2=0.29761
- full_lovasz_v2b_s2024: clean=11 frames F2=0.22038, overlap=67 frames F2=0.34528

## 8. 可写与不可写的论文主张

1. V2b is the only verified method-level result: frozen four-weather test PASSED_BEYOND_SALSA_V2B.
2. B1_full is a closed candidate: seed42 failed four hard gates; no seed expansion, no CENet, no V3 test.
3. B2 label20 neighborhood mechanism is NO-GO under dense_fog seed42; only negative evidence is claimed.
4. Equal-recall controls are descriptive stop-loss evidence; val curves are not deployment-threshold selection.
5. OOF applies only to the bias/gate/min_pix layer; it is not whole-model OOF when the backbone saw the fold.
6. No claim of absent-class supervision superiority, cross-backbone robustness, or independent-domain generalization.

## 9. 审计

- 闭环审计检查 25 项；全部通过：True
- B1 阶段未访问 test；V2b test 结果是此前已锁定的独立终考，不在本轮重跑。