# Reproducibility package — CE-corrected scores

Companion to the manuscript *"Learning Semantic Decidability in Snowy LiDAR Point Clouds with Explicit Invalid-Label Supervision"*.

This package provides the **point-wise CE score caches** and sufficient statistics needed to recompute every reported table and figure **without any training or new forward passes**. It is a score-level reproduction package, not a training package.

## Contents
- `frozen/ce_points_*.npz` — point-wise CE scores (chunked, see below), plus frozen result JSONs, `snow_split.json`, `seqmap_fix.py`, frame-point ledger.
- `out/*.json` — sequence-level sufficient statistics and figure data.
- `scripts/` — metric and figure recomputation scripts.
- `SHA256SUMS.txt` — integrity manifest for the **reassembled** files.

## Large files are split (GitHub 100 MB limit)
`ce_points_test.npz` and `ce_points_val.npz` exceed GitHub's 100 MB single-file limit and are stored as 20 MB chunks named `*.npz.partNNNofMMM`. To restore them:

```bash
python REASSEMBLE.py
```

It concatenates the chunks **in order**, checks the part count, and verifies every file against `SHA256SUMS.txt` (exit code 0 = all checks passed). No third-party packages required.

## Recompute tables and figures
```bash
python scripts/recompute_from_points.py     # Tables 3/4/5/6 + CIs from point-wise scores
python scripts/reproduce_figure_ce.py       # Figures 4/5/6
```

## Scope and integrity
- Zero training, zero new forward passes; test is scored only once at frozen operating points.
- Model checkpoints, training logs and raw SemanticSTF scans are **not** included (redistribution restricted by the SemanticSTF license). End-to-end training reproduction requires the original dataset and is out of scope.
- The density proxy is labelled protocol-inconsistent and is not used as positive evidence.
- See `frozen/TABLE_NUMBERING.json`: the old `t5` is actually Table 6; Table 5 is recomputed by `scripts/recompute_from_points.py`.
