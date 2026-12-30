# Point-Level Abstention for Unreliable Snowy LiDAR Returns

This folder accompanies the manuscript *Point-Level Abstention for Unreliable Snowy LiDAR Returns with Explicit Invalid-Label Supervision*. It provides a standalone check of the reported CADC operating-point metrics from aggregate counts. The two analyses have different roles:

| Analysis | Cohort | Frozen semantic backbone |
|---|---|---|
| Archived first-round confirmation | Two held-out CADC drives, 278 scorable returns | LiteUNet seed 42 |
| Retrospective leave-one-drive-out analysis | Four already-reviewed CADC drives, 559 scorable returns | ResASPPNet seed 42 |

The archive reproduces the original target-calibrated Table 7. The development series covers Table 8 and Supplementary Tables S1–S3. The five scenarios in Table S4 are supplied as recorded aggregate summaries. The original and follow-up calibration rules are documented separately below.

## Recompute

From this directory, use Python 3.9 or newer. No third-party Python packages are required.

```sh
python reproduce.py --output results.json --csv operating_points.csv
```

Compare the result with `cadc_reproduced.json` and `cadc_operating_points.csv`. The script computes rejection counts and rates, invalid average precision (AP), fixed-19 and ground-truth-supported mIoU, the matched-FI sequential decomposition, and the pooled effect of omitting each drive while preserving its original thresholds.

## Working points and aggregate input

- Archived confirmation uses the historical `archive_cutoffs` stored in the aggregate input. The historical cutoff computation included seven ignored calibration points. Confirmation scoring excludes ignored points. The reported archive uses the original cutoff, not the later valid-only recalculation.
- Development uses thresholds calibrated on human-valid returns in the other three drives at a nominal 4% budget. A point is rejected when its score is strictly greater than its cutoff. `strongest_simple_per_fold` selects between MaxLogit and MSP by calibration fixed-19 mIoU. `expanded_confidence_selected` additionally considers energy and top-two margin. The two fold-dependent selectors have no single pooled score curve.
- The equal-FI calculation compares recorded masks at nominal budgets of 3.5% (linear) and 4% (DSOR-derived). Each mask rejects 16 of the 413 valid points. The sequential attribution adds rejected invalid points, misclassified valid points, and correctly classified valid points in that order.
- A sparse confusion entry is `[ground_truth_label, predicted_label, count]`. Labels 1–19 denote semantic classes. Bin 20 denotes invalid ground truth or an abstained prediction. Drive IDs `D1`–`D4` are cohort-local labels. `descending_score_groups` contains ordered counts `[invalid, valid]` for equal-score groups; no point IDs or raw score values are included. This is sufficient to recompute non-interpolated invalid AP.
- This package starts from aggregated model decisions. Reproducing raw-to-score inference requires the original research environment and archived checkpoints. The package does not provide model weights, raw point clouds, imagery, or individual annotation records.

## Dataset provenance

The Canadian Adverse Driving Conditions (CADC) dataset is provided by the University of Waterloo and the University of Toronto. See the [CADC project](https://wiselab.uwaterloo.ca/cadc/), [dataset paper](https://doi.org/10.1177/0278364920979368) and [dataset terms](https://github.com/mpitropov/cadc_devkit#download_cadcdpy). The semantic and invalid-label training benchmark is [SemanticSTF](https://github.com/xiaoaoran/SemanticSTF). The repository results concern the selected samples and should be interpreted at the drive level.
