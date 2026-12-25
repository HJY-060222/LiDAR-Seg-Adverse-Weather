| Arm | Backbone | Pre-training | Head | Semantic mIoU (valid) | Decidability AUPRC | mIoU_OF | Recall@FPR5% |
|---|---|---|---|---|---|---|---|
| old_S | LiteUNet | none | semantic-only | 0.1877 | — | — | — |
| old_B | LiteUNet | none | joint B-mask head | 0.1850 | 0.7411 | 0.1514 | 0.5538 |
| new_S | ResASPPNet | none (scratch) | semantic-only | 0.3242 | — | — | — |
| new_B | ResASPPNet | none (scratch) | joint B-mask head | 0.2971 | 0.8036 | 0.2556 | 0.6547 |
| new_Spre | ResASPPNet | KITTI | semantic-only | 0.3581 | — | — | — |

Note: dec_metrics covers old_B/new_B only; other arms' AUPRC/mIoU_OF are not evaluated (not fabricated).
