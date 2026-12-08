# V2b 消融汇总（dense_fog val）

> 只用于论证方法选择（λ 与监督范围），不接触 test。

| 变体 | λ | scope | F2 (mean±sd) | ΔF2 vs full_v2 | Δglobal | sign误报 | trunk误报 | 状态 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| full_v2 | None | None | 0.29220±0.00833 | +0.00000 | +0.00000 | 59 | 551 | 3 seeds |
| present_l0000 | 0.0 | present | — | — | — | — | — | pending |
| present_l0250 | 0.25 | present | — | — | — | — | — | pending |
| present_l0500 | 0.5 | present | 0.32622±0.00699 | +0.03402 | +0.02672 | 1104 | 1505 | 3 seeds |
| present_l1000 | 1.0 | present | — | — | — | — | — | pending |
| all_l0500 | 0.5 | all | — | — | — | — | — | pending |

## 结论口径

- λ 敏感性：比较 present_l0000/0250/0500/1000 的 ΔF2 与 sign/trunk 误报，选增益最大且副作用可控者。
- 监督范围：比较 present_l0500 vs all_l0500，论证 present-only 是否必要。
- 所有数值来自 dense_fog val（78 帧 × 种子），与终考 test 独立，不可直接混用。