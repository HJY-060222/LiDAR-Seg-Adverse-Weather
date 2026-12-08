# V3-B1 等召回简单对照报告（dense_fog val，未碰 test）

> V2b 原召回：train OOF=0.5204，val=0.3299。OOF 冻结工作点迁移 val；val 前沿仅描述。

| 臂 | 带宽 | 控制 | param | val 召回 | val FP | val F |
|---|---|---|---:|---:|---:|---:|
| full_v2 | 0.95x_v2b_recall | bias | +1.40 | 0.4187 | 46 | 0.29786 |
| full_v2 | 0.95x_v2b_recall | gate | — | — | — | — |
| full_v2 | 0.95x_v2b_recall | minpix | — | — | — | — |
| full_v2 | 1.00x_v2b_recall | bias | +1.40 | 0.4187 | 46 | 0.29786 |
| full_v2 | 1.00x_v2b_recall | gate | — | — | — | — |
| full_v2 | 1.00x_v2b_recall | minpix | — | — | — | — |
| full_lovasz_v2b | 0.95x_v2b_recall | bias | -0.10 | 0.3154 | 9 | 0.33331 |
| full_lovasz_v2b | 0.95x_v2b_recall | gate | +0.25 | 0.3045 | 9 | 0.33229 |
| full_lovasz_v2b | 0.95x_v2b_recall | minpix | +50.00 | 0.3227 | 9 | 0.33387 |
| full_lovasz_v2b | 1.00x_v2b_recall | bias | +0.00 | 0.3299 | 10 | 0.33238 |
| full_lovasz_v2b | 1.00x_v2b_recall | gate | +0.00 | 0.3299 | 10 | 0.33238 |
| full_lovasz_v2b | 1.00x_v2b_recall | minpix | +0.00 | 0.3299 | 10 | 0.33238 |
| full_lovasz_all_s42 | 0.95x_v2b_recall | bias | +0.90 | 0.4415 | 37 | 0.33253 |
| full_lovasz_all_s42 | 0.95x_v2b_recall | gate | — | — | — | — |
| full_lovasz_all_s42 | 0.95x_v2b_recall | minpix | — | — | — | — |
| full_lovasz_all_s42 | 1.00x_v2b_recall | bias | +1.00 | 0.4579 | 42 | 0.33180 |
| full_lovasz_all_s42 | 1.00x_v2b_recall | gate | — | — | — | — |
| full_lovasz_all_s42 | 1.00x_v2b_recall | minpix | — | — | — | — |
| undiluted_maxp | 0.95x_v2b_recall | bias | -0.30 | 0.3671 | 12 | 0.35291 |
| undiluted_maxp | 0.95x_v2b_recall | gate | +0.30 | 0.3579 | 12 | 0.35385 |
| undiluted_maxp | 0.95x_v2b_recall | minpix | +50.00 | 0.4043 | 14 | 0.35553 |
| undiluted_maxp | 1.00x_v2b_recall | bias | -0.10 | 0.3999 | 14 | 0.35310 |
| undiluted_maxp | 1.00x_v2b_recall | gate | +0.25 | 0.3867 | 13 | 0.35374 |
| undiluted_maxp | 1.00x_v2b_recall | minpix | +50.00 | 0.4043 | 14 | 0.35553 |
| B1_full | 0.95x_v2b_recall | bias | +0.20 | 0.3702 | 14 | 0.32866 |
| B1_full | 0.95x_v2b_recall | gate | — | — | — | — |
| B1_full | 0.95x_v2b_recall | minpix | — | — | — | — |
| B1_full | 1.00x_v2b_recall | bias | +0.40 | 0.4073 | 18 | 0.32971 |
| B1_full | 1.00x_v2b_recall | gate | — | — | — | — |
| B1_full | 1.00x_v2b_recall | minpix | — | — | — | — |

## 主候选原始点 vs 简单控制可达前沿

- B1_full raw: recall=0.3386, FP=844px
- full_lovasz_v2b: {"bias": 11.73076923076923, "gate": null, "minpix": null} 严格更低=False
- undiluted_maxp: {"bias": 11.0, "gate": 11.833333333333334, "minpix": 14.153846153846153} 严格更低=False
- 判定: FAIL
