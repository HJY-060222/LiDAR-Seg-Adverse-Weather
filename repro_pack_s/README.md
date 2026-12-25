# Reproducibility Package S (submission)

This directory accompanies "Learning Semantic Decidability in Snowy LiDAR Point Clouds with Explicit Invalid-Label Supervision".
It contains the S-level upgrade scripts, pre-registration records (SHA-256 anchored), and result summaries.

## Environment
Python 3.13, PyTorch 2.7.1+cu118, NumPy 2.x, scikit-learn, matplotlib, python-docx.
Set `EXP_ROOT` to the Scratch_Experiment root if running outside the original location (no hardcoded local paths).

## Execution order (see step26_S_upgrade/README.md)
1. S1 zero-training evidence: s1_1_matched_budget.py -> s1_2_budget_sweep.py -> s1_3_calibration_diag.py -> s1_4_seqsplit_audit.py
2. S2 unified CE protocol: s2_1_amask_ce.py --all ; s2_2_cfrozen_cosine.py --all ; s2_3_arms_table.py
3. S3 main-line replacement: s3_1_protocol_freeze.py (push to GitHub BEFORE any test eval) -> s3_2_t1_decoupled_train.py --all -> s3_3_t2t3_export.py --split test -> s3_4_wads_blind_confirm.py --export/--eval -> s3_5_external_forward.py
4. S4/S6: s4_1_ref_doi_audit.py ; s4_2_forest_plot.py ; s6_1_global_number_audit.py ; s6_2_repro_pack_builder.py

## Integrity & boundaries
- Pre-registration files in 06_archive are SHA-256 anchored and frozen before evaluation.
- Test/confirmation sets are evaluated once per configuration; thresholds are frozen on validation/calibration only.
- Negative and cross-zero CI outcomes are reported honestly. WADS active-snow and Snowy Scenes physical snow are
  label-mapping stress tests with non-equivalent label semantics, not external semantic-decidability validation.
- Older frozen packages (20261217, ce-20261220, v3-submission-20261224) remain untouched.

## Release metadata
- Release: S-level submission reproducibility package v4 (2026-12-25)
- Files covered by SHA256SUMS.txt: 167 (self-referential timestamped audit outputs excluded)
- Verify integrity from this directory: `sha256sum -c SHA256SUMS.txt`.
- Relative paths in SHA256SUMS.txt are rooted at this directory (repro_pack_s/); older frozen packages
  (20261217, ce-20261220, v3-submission-20261224) remain untouched on their own branches, and are not
  modified by this release.
- Large point-level score arrays (.npz), model checkpoints, and raw SemanticSTF scans are constrained by
  dataset redistribution terms and are available from the corresponding author for peer review; they are not
  included here. All scripts, pre-registration records, manifests, and result tables/figures needed to
  recompute the paper's core numbers are included.
