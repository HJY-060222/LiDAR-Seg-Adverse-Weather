# Repro pack (paper: Semantic Decidability)

Zero training. `scripts/` + `out/` + `frozen_json/` + `split_lists/` allow recomputing Tables 3-5 and Figure 4.
Large NPZs in `raw/` are split into 20MB parts; see `MANIFEST.json` for the merge order and SHA256 of each part.
Merge on Linux/macOS: `cat raw/test_points.npz.part* > test_points.npz`.
On Windows PowerShell: `Get-Content raw\test_points.npz.part* -Encoding Byte | Set-Content test_points.npz -Encoding Byte`.
Data redistribution follows SemanticSTF terms; see the paper Data Availability statement.
