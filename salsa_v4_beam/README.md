# salsa_v4_beam — corrected V4 pilot (v4_beam_v2_audited)

[Windows 宿主机中文运行说明](运行说明.md)

V2b remains frozen. This directory evaluates the V4 mechanism on dense_fog train/val only. Existing v1 outputs are historical. No command trains a segmentation backbone, student, or accesses test. Existing v1 random scores cannot support the corrected joint-stratum claim. See [HOST_AGENT.md](HOST_AGENT.md) for the mandatory execution order.

## Start with CPU-only legacy review

From this directory, use the data host paths. The legacy artifact directory must contain the original regions.json, val_cm.npz, parity.json.

```powershell
.\run_v4_all.ps1 -ExpRoot 'E:\actual experiment root' -LegacyInputDir 'E:\actual old output\v4_beam\86973b3233fb\s42'
```

This runs tests and computes only the validation absent-class floor. It prints the new output directory and writes gate0.json, floor_by_frame.csv, decision.md. It never performs GPU inference. If the corrected floor exceeds 150, stop and return these three files plus test log. If the floor is at most 150, report it before requesting the corrected pilot. Do not interpret the old 3897 as a validation floor.

## Corrected pilot only after coverage allows continuation

```powershell
.\run_v4_all.ps1 -ExpRoot 'E:\actual experiment root' -RunCorrected
```

The corrected config hash defines a separate output folder. The runner validates the frozen checkpoint and full val parity, extracts candidate features and runner-up confusion histograms, audits the floor, and only on CONTINUE computes matched interventions. It then fits all three verifiers on the identical sequence folds, using weighted positive/negative pixels, full original TP denominator, and train-only thresholds. Validation uses saved candidate-level histogram deltas; no extra inference is needed for scoring the operating points. Compare actual attainable FP at the same recall, and sequence-block intervals for frozen points. If calibration is impossible, return the blocked status. No automatic escalation to more seeds or training.

## Requirements

Python, NumPy, PyTorch, scikit-learn, access to the frozen salsa_v2 sibling model and checkpoint, original train/val split and NPZ. The corrected pilot smoke also verifies winner point indices against raw sensor ring on one train and one val frame. Set EXP_ROOT if running individual commands; set STF_RAW_ROOT if raw SemanticSTF is outside EXP_ROOT/01_data/SemanticSTF. CPU legacy audit does not need raw files or checkpoints.

## Output contract

- gate0.json / floor_by_frame.csv: only val blank frames enter U, count must be 32 and total FP 808 on 23 frames. 150 passes, 151 stops.
- regions.json: unique (split,frame_id,region_id), original input features, winner-pixel indices, fallback CM, model provenance.
- interventions.json: joint candidate-interior/exterior and distance strata, same anchors, three random repetitions, degenerate flags.
- calibration.json: full weighted OOF TP denominator including unchanged fallback, models/thresholds, fold and input hashes.
- val_report.json / val_cm_by_arm.npz: frozen operating points, real attainable descriptive frontier, sequence intervals and LOSO, status.
- manifest.json and decision.md: status read from actual results. A passing pilot only authorizes consideration of frozen replication.

FP always reports integer total, mean per absent physical frame, and triggering physical frames. CM axes are pred × truth; valid truth 1..19; predictions 0 count as errors. truck=4, trunk=16. Clean frames are selected by training sequence-prefix absence, not just frame-ID disjointness.
