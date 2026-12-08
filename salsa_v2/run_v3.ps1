# V3 first task-order one-shot runner (user runs manually).
# ONLY dense_fog val/train is touched. test is NEVER read. Frozen weights are NEVER overwritten.
# All outputs go to outputs/v3_pilot_s42/.
$ErrorActionPreference = 'Stop'
$PY = 'D:\Compiler\Anaconda\APP\python.exe'
if (-not (Test-Path $PY)) { $PY = 'python' }
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:EXP_ROOT = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$env:SHAPE_OUT = Join-Path $PSScriptRoot 'outputs'
Set-Location $PSScriptRoot

function Step($name, [scriptblock]$body) {
    Write-Host "===== $name =====" -ForegroundColor Cyan
    & $body
    if ($LASTEXITCODE -ne 0) { throw "$name failed with exit code $LASTEXITCODE" }
}

# 0) compile + all unit tests (v3 + existing)
Step '0 compile + unittest' {
    & $PY -m py_compile v3_khs_decomposition.py v3_bias_pareto.py v3_train_lovasz_all.py v3_eval_lovasz_all.py v3_compare.py v3_b2_label20.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $PY -m unittest discover -s tests -p 'test_*.py'
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# Task 1: K/H/S decomposition (offline, seconds)
Step 'task1 KHS decomposition (offline)' {
    & $PY v3_khs_decomposition.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# Task 4: label20 prereq audit (readonly forward, ~1 min)
Step 'task4 b2 label20 prereq (readonly)' {
    & $PY v3_b2_label20.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# Task 2: OOF bias Pareto (6 frozen models forward, ~minutes)
Step 'task2 equal-recall pareto' {
    & $PY v3_bias_pareto.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# Task 3: train Lovasz-all seed42 (~12 min)
Step 'task3 train lovasz_all s42' {
    & $PY v3_train_lovasz_all.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Step 'task3 eval lovasz_all s42 val' {
    & $PY v3_eval_lovasz_all.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Step 'task3 four-arm compare' {
    & $PY v3_compare.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host '===== ALL V3 STEPS DONE =====' -ForegroundColor Green
Write-Host 'Outputs: outputs/v3_pilot_s42/ (khs, pareto, b2_label20, compare, lovasz_all weights)'
