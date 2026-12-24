# Reproducibility Package v3 (Sensors Submission, 24 December 2026)

Directory: `repro_pack_v3/` on branch `experiment/repro-pack-v3-submission-20261224`.

This versioned supplement **adds** provenance, pre-registration records, checkpoint-selection logs, and clean CPU recomputation scripts for the Sensors submission of *Learning Semantic Decidability in Snowy LiDAR Point Clouds with Explicit Invalid-Label Supervision*. It **does not modify or overwrite** either earlier frozen package (`repro-pack-20261217` or `repro-pack-ce-20261220`), so all previously published SHA-256 manifests remain valid.

## 1. Where the large arrays live
Point-level score caches (`ce_points_test.npz`, 156 test frames, 6,900,443 aligned valid/invalid points, 74 acquisition sequences; `ce_points_val.npz`, 78 validation frames, 3,606,789 points) and their 20 MB chunks, `REASSEMBLE.py`, and 51-file SHA-256 manifest remain in the unchanged public branch `experiment/repro-pack-ce-20261220` (`repro_pack_ce/`). Reassemble them there first using its included instructions.

## 2. Clean, self-contained recomputation scripts (CLI paths only, pure NumPy)
Both root scripts accept explicit file arguments and contain **no hard-coded local machine paths or non-ASCII directory names**.

1. `recompute_table4_from_points.py` — recomputes closed-loop `mIoU_OF` (Table 6 in the A-level revised manuscript, formerly Table 4), remaining hallucination false positives, false-invalid rejections, reduction percentage, pooled paired difference and 95% CI over 74 sequence blocks, sequence-macro difference over 69 evaluable sequences, and the per-semantic-base-seed comparison (Table 12, formerly Table 10). Convention: 19 classes averaged with 0-denominator classes counted as 0; `mIoU_OF` gating `y_hat = 20` if `q >= tau`.
   ```
   python recompute_table4_from_points.py --npz ce_points_test.npz --out table4_recomputed.json
   ```
2. `audit_threshold_grid.py` — audits validation threshold-grid coverage for learned `q`, MSP (`1 - max softmax`), entropy, MaxLogit (`-max z`), and energy (`-log sum exp(z)`), and runs the validation-quantile grid (0.1% to 40% rejection budgets) reported in Section 3.5.
   ```
   python audit_threshold_grid.py --val-npz ce_points_val.npz --out grid_audit.json
   ```

Precomputed outputs from running these scripts on the public caches are included in `recomputed/`:
- `table4_recomputed_from_public_npz.json`
- `systems_reconciliation_vs_frozen_json.json`
- `quantile_grid_audit.json`

## 3. Point-count version drift reconciliation (1 point)
`ce_points_test.npz` was exported on **2026-12-20 12:56**, roughly 13 hours after the frozen `p1_08_final_numbers.json` was generated (**2026-12-19 23:58**). Consequently, recomputing Table 6 (formerly Table 4) from the public `ce_points_test.npz` gives:
- Remaining hallucination false positives on invalid points: **865,184** (earlier frozen JSON: 865,183).
- Reduction from 1,569,428: **704,244** points, **44.9%** (unrounded 44.8727%).
- `mIoU_OF`: no rejection **0.142351** (`0.1423507069`), learned gating **0.148291** (`0.1482913809`), pooled paired difference **+0.005941** (unrounded `0.005940674`), 95% CI **[0.003820, 0.007899]** — all unchanged at reported precision.
- False-invalid rejections remain **126,457**; valid-point retention remains **97.6%**.

The revised manuscript adopts these public-cache values so that any reviewer running the recomputation script on the downloadable `.npz` reproduces the manuscript tables exactly. The original frozen Dec 19 JSON is preserved untouched in `repro-pack-ce-20261220`; `recomputed/systems_reconciliation_vs_frozen_json.json` lists every field-level difference between the two versions.

## 4. Other reconciled reporting conventions
- **74 vs. 69 sequences**: pooled paired differences and CIs resample **74** acquisition blocks (5 sequences without invalid points stay in the pooled confusion matrix). Sequence-macro per-sequence `mIoU_OF` and per-sequence macro AUPRC use the **69** sequences with invalid points; macro CIs resample those 69 sequences (`seq` block bootstrap, seed `20261215`, 10,000 resamples).
- **Parameter ratio**: the decidability head has 1,602 parameters; the active forward model including the head has 119,459 parameters (`119,494` state-dict entries minus 35 unused legacy entries), giving **1.34%**. The semantic-only subnetwork has 117,892 parameters (`1602/117892 = 1.36%`); the manuscript standardizes on **1.34%**.
- **Latency protocol** (`step19_e4_perclass_latency.py`, archived in `scripts_archive/`): `torch.no_grad()`, 10 warm-up iterations, 50 timed repetitions, `torch.cuda.synchronize()` before and after every repetition, timing network forward passes on GPU-resident input tensors (excludes data loading and host-device transfer), batch size 1 on snow validation frame 1. Recorded result: joint dual-head 3.7435 +/- 0.2392 ms vs. semantic-only 2.9704 +/- 0.1201 ms (forward-pass overhead 0.77 ms, 26.0%).
- **Quantile-grid audit**: MaxLogit and energy risk scores are negative-valued on validation (maxima 0.116 and -1.356), so all 9 candidates of `{0.3, ..., 0.99}` reject 0 validation points for them. On the 53-point validation-quantile grid (0.1%–40% rejection), the best `mIoU_OF` for MSP, entropy, MaxLogit, and energy is 0.169188, 0.169161, 0.169044, and 0.168986 — none improves over no-rejection validation `mIoU_OF` (0.169200). Their stored values are already risk-oriented (larger = riskier); no sign inversion is applied.

## 5. Directory contents
- `recomputed/`: machine-independent outputs of the two root scripts and reconciliation against the frozen Dec 19 JSON.
- `scripts_archive/`: verbatim archival copies of the original training/timing/summary scripts (`step19` timing, `step12_p1` summary/recompute, `l1` fine-tuning and evaluation). These are retained **unmodified** for provenance; they depend on the project training environment and use original relative/import paths (some call helper modules in the project tree). Use the root CLI scripts for standalone table verification.
- `preregistration/`: 65 pre-registration records (`json/` and `markdown/`) plus `PREREG_INDEX.json` recording each file's SHA-256, modification timestamp, declared pre-registration SHA-256, and byte-level body-hash verification result. Ten markdown records did not match the three standard body-hash newline conventions and are flagged transparently in the index (both declared and full-file SHA-256 values are recorded) rather than altered.
- `results_and_selection/`: machine-readable result JSONs for latency, 2x2 causal attribution (`p2_causal.json`), L1 backbone uplift (including the archived pre-correction `l1_01_eval_compare_pre_dec_fix.json` alongside the corrected evaluation), WADS confirmation/fusion/unlabeled-recalibration, sequence-exclusive retraining summary (`p1_derived_summary.json`), Snowy Scenes, gradient surgery, and sparse 3D backbone; plus `checkpoint_selection_records.json` giving exact selected epoch indices for all twelve 2x2 arm x rule x seed combinations and the L1 arms (resolved from training `log.csv` validation metrics).
- `SHA256SUMS.txt`: SHA-256 checksums of all files in this package (run `sha256sum -c SHA256SUMS.txt` from inside `repro_pack_v3/`).
