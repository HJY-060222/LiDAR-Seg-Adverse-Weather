# 方向十九 full_pair 一次性四天气 test 终考报告

> 结论：**FAIL_FULL_PAIR**（三判据全过=False）。test 每组仅推理一次；指标全部从逐帧混淆矩阵离线统计，未访问 test 标签以外的训练/调参路径。

## 1. 主指标表（统一 F2 = s08_valid 口径）

| 天气 | 历史SALSA±SD | full(3seed) | full_pair(3seed) | Δ(pair−full) | frame CI95 | seq CI95 | 胜/平/负 | Δvs历史 |
|---|---|---|---|---|---|---|---|---|
| dense_fog | 0.21087±0.00594 | 0.20392 | 0.21557 | +0.01166 | [+0.00801,+0.01518] | [+0.00570,+0.01612] | 112/0/44 | +0.00470 |
| light_fog | 0.19104±0.00408 | 0.18349 | 0.18846 | +0.00496 | [+0.00245,+0.00749] | [+0.00130,+0.00801] | 100/0/56 | -0.00258 |
| rain | 0.22165±0.00280 | 0.20804 | 0.21956 | +0.01152 | [+0.00753,+0.01543] | [+0.00154,+0.01761] | 29/0/3 | -0.00209 |
| snow | 0.19184±0.00157 | 0.18388 | 0.19207 | +0.00819 | [+0.00565,+0.01083] | [+0.00592,+0.01058] | 112/0/44 | +0.00023 |

四天气等权：full=0.19483，full_pair=0.20392，Δ=+0.00908，历史均值=0.20385，full_pair−历史=+0.00007。

## 2. 终考判据

1. 浓雾绝对过线（pair F2 ≥ 0.22087）：0.21557 → **False**
2. 浓雾配对显著（Δ>0 且 frame CI 下界>0）：Δ=+0.01166，CI=[+0.00801,+0.01518]，≥+0.010=True → **True**
3. 四天气无退化（等权 Δ≥0）：+0.00908 → **True**

## 3. 空白帧误报（无该类真值帧上的误报像素 / 帧数）

### dense_fog
- other-vehicle：full 846 px → full_pair 964 px
- person：full 0 px → full_pair 99 px
- trunk：full 12781 px → full_pair 34371 px
- traffic-sign：full 146 px → full_pair 2256 px

### light_fog
- other-vehicle：full 2874 px → full_pair 8072 px
- person：full 0 px → full_pair 128 px
- trunk：full 12111 px → full_pair 38773 px
- traffic-sign：full 181 px → full_pair 4005 px

### rain
- other-vehicle：full 63 px → full_pair 150 px
- person：full 0 px → full_pair 7 px
- trunk：full 4421 px → full_pair 13943 px
- traffic-sign：full 0 px → full_pair 0 px

### snow
- other-vehicle：full 1372 px → full_pair 1208 px
- person：full 0 px → full_pair 166 px
- trunk：full 6051 px → full_pair 20965 px
- traffic-sign：full 947 px → full_pair 5689 px

## 4. 逐类与 sign 排除

| 天气 | 排除 sign 后平均 ΔIoU | sign 类 full→pair IoU |
|---|---|---|
| dense_fog | -0.00574 | 0.05572 → 0.22900 |
| light_fog | +0.00092 | 0.03268 → 0.11800 |
| rain | +0.00327 | 0.05760 → 0.17150 |
| snow | +0.00226 | 0.03565 → 0.14597 |

## 5. dense_fog test 序列重叠披露

- dense_fog test 共 156 帧 / 17 序列；与 train 序列前缀重叠 1 条（2018-10-29_16-38-10），涉及 28 帧；干净未重叠 128 帧。
- overlap 序列（28 帧）配对 F2 差 Δ=+0.01945
- clean 序列（128 帧）配对 F2 差 Δ=+0.00995

## 6. 局限与背景

- 此前 dense_fog val 有 16/21 序列与 train 序列前缀重叠；上方披露的是 test 的重叠情况。
- F2 历史 0.21087 口径经用户确认已与 salsa_shape_v1 的 y>0 口径统一，未另造含 y==0 的第二套指标。
