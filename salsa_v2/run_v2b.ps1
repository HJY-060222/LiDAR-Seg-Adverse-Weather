# run_v2b.ps1 - SALSA V2b (CE + 0.5*Lovasz) Seed42 verification. VAL ONLY, no test.
# Pure ASCII on purpose: Windows PowerShell 5.1 misreads BOM-less UTF-8.
param(
  [string]$ExpRoot = '',
  [string]$Device = 'cuda',
  [switch]$SkipTrain,
  [switch]$SkipTests
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if ([string]::IsNullOrEmpty($ExpRoot)) { $ExpRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent }
$env:EXP_ROOT = $ExpRoot
$env:SHAPE_OUT = Join-Path $PSScriptRoot 'outputs'
$env:STF_RAW_ROOT = Join-Path $ExpRoot '01_data\SemanticSTF'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$PY = 'D:\Compiler\Anaconda\APP\python.exe'
if (-not (Test-Path $PY)) { $PY = 'python' }
$LOG = Join-Path $env:SHAPE_OUT 'v2_report'
New-Item -ItemType Directory -Force $LOG | Out-Null

function Step([string]$Name, [scriptblock]$Body) {
  Write-Host "`n===== $Name ====="
  $prev = $ErrorActionPreference
  $ErrorActionPreference = 'Continue'
  try { & $Body } finally { $ErrorActionPreference = $prev }
  if ($LASTEXITCODE -ne 0) { throw "$Name failed (exit $LASTEXITCODE)" }
}

if (-not $SkipTests) {
  Step 'unit tests' { & $PY -m unittest discover -s tests -p 'test_*.py' -v 2>&1 | Tee-Object -FilePath (Join-Path $LOG 'unittest_v2b.log') }
}

if (-not $SkipTrain) {
  Step 'V2b train Seed42' {
    & $PY train_v2b.py --seed 42 --lam-lovasz 0.5 --epochs 50 --patience 10 `
      --batch 8 --lr 1e-3 --wd 1e-4 --device $Device --out-dir (Join-Path $env:SHAPE_OUT 'v2b_seed42') `
      2>&1 | Tee-Object -FilePath (Join-Path $LOG 'train_v2b_s42.log')
  }
}

Step 'V2b recheck Seed42' { & $PY eval_v2b.py 2>&1 | Tee-Object -FilePath (Join-Path $LOG 'recheck_v2b_s42.log') }

Write-Host "`n===== DONE (val only; no test executed) ====="
Write-Host ("reports -> " + (Join-Path $env:SHAPE_OUT 'v2b_seed42'))
