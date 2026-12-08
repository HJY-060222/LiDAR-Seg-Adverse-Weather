# V2b paper-closure one-shot runner (user runs this manually).
# ONLY dense_fog val is touched. test is NEVER read. Frozen weights are NEVER overwritten.
# All outputs go to outputs/ablation_v2b/ and outputs/v2b_final_test/ (mechanism report only).
$ErrorActionPreference = 'Stop'
$PY = 'D:\Compiler\Anaconda\APP\python.exe'
if (-not (Test-Path $PY)) { $PY = 'python' }
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
# EXP_ROOT = two levels above salsa_v2 (i.e. Scratch_Experiment), derived without literals.
$env:EXP_ROOT = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:SHAPE_OUT = Join-Path $PSScriptRoot 'outputs'
Set-Location $PSScriptRoot

function Step($name, [scriptblock]$body) {
    Write-Host "===== $name =====" -ForegroundColor Cyan
    & $body
    if ($LASTEXITCODE -ne 0) { throw "$name failed with exit code $LASTEXITCODE" }
}

# 0) syntax + unit tests
Step '0 compile + unittest' {
    & $PY -m py_compile ablation_v2b.py eval_ablation.py ablation_summary.py mechanism_v2b.py lovasz.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $PY -m unittest discover -s tests -p 'test_*.py'
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# 1) mechanism attribution (offline, seconds, no training)
Step '1 mechanism attribution (offline)' {
    & $PY mechanism_v2b.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# 2) ablation training: lambda sensitivity (present-only, seed 42) + scope (all, seed 42)
#    Each variant trains from the SAME shared init (double SHA gate), independent output dir.
Step '2a train present lambda=0.0' {
    & $PY ablation_v2b.py --seed 42 --scope present --lam 0.0
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Step '2b train present lambda=0.25' {
    & $PY ablation_v2b.py --seed 42 --scope present --lam 0.25
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Step '2c train present lambda=1.0' {
    & $PY ablation_v2b.py --seed 42 --scope present --lam 1.0
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Step '2d train all-class lambda=0.5' {
    & $PY ablation_v2b.py --seed 42 --scope all --lam 0.5
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# 3) evaluate each ablation weight on dense_fog val (78 frames, same protocol as eval_v2b)
Step '3a eval present lambda=0.0' {
    & $PY eval_ablation.py --seed 42 --scope present --lam 0.0
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Step '3b eval present lambda=0.25' {
    & $PY eval_ablation.py --seed 42 --scope present --lam 0.25
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Step '3c eval present lambda=1.0' {
    & $PY eval_ablation.py --seed 42 --scope present --lam 1.0
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Step '3d eval all-class lambda=0.5' {
    & $PY eval_ablation.py --seed 42 --scope all --lam 0.5
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# 4) aggregate all ablations into one table
Step '4 summarize ablations' {
    & $PY ablation_summary.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host '===== ALL STEPS DONE =====' -ForegroundColor Green
Write-Host 'Results: outputs/ablation_v2b/ablation_summary.json + .md'
Write-Host '         outputs/v2b_final_test/v2b_mechanism_attribution.json + .md'
