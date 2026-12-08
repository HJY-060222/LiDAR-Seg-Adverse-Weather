# run_v2.ps1 - SALSA V2 fixed-code retrain (val only, test strictly forbidden)
# Stage1: seed42 train + recheck + gate. Stage2: seed123/2024 (only if -Stage2).
# Pure ASCII on purpose: Windows PowerShell 5.1 misreads BOM-less UTF-8.
param(
  [string]$ExpRoot = '',
  [string]$Device = 'cuda',
  [int]$Epochs = 50,
  [int]$Batch = 8,
  [switch]$Stage2,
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
  Step 'unit tests' { & $PY -m unittest discover -s tests -p 'test_*.py' -v 2>&1 | Tee-Object -FilePath (Join-Path $LOG 'unittest.log') }
}

if (-not $SkipTrain) {
  Step 'Stage1 train seed42' {
    & $PY train_v2.py --seed 42 --weather dense_fog --batch $Batch --epochs $Epochs --patience 10 --lr 1e-3 --wd 1e-4 --device $Device 2>&1 | Tee-Object -FilePath (Join-Path $LOG 'train_s42.log')
  }
}

Step 'Stage1 recheck seed42' { & $PY eval_v2.py recheck --seed 42 2>&1 | Tee-Object -FilePath (Join-Path $LOG 'recheck_s42.log') }

Write-Host "`n===== Stage1 gate ====="
$r = Get-Content -Raw -Encoding UTF8 (Join-Path $env:SHAPE_OUT 'val_recheck_s42_v2.json') | ConvertFrom-Json
$full = [double]$r.models.full_v2.global_miou
$delta = [double]$r.delta_global
$df2 = [double]$r.delta_F2
Write-Host ("full_v2 global={0:N6} (history 0.299159)  delta_global={1:N6}  delta_F2={2:N6}" -f $full,$delta,$df2)
$base_ok = $full -ge 0.299159
$gain_ok = ($delta -ge 0.010) -and ($df2 -gt 0)
if (-not ($base_ok -and $gain_ok)) {
  Write-Host "Stage1 gate FAILED -> stop, report to GPT (do NOT run Stage2)."
  exit 2
}
Write-Host "Stage1 gate PASSED."

if ($Stage2) {
  foreach ($s in @(123,2024)) {
    if (-not $SkipTrain) {
      Step "Stage2 train seed$s" {
        & $PY train_v2.py --seed $s --weather dense_fog --batch $Batch --epochs $Epochs --patience 10 --lr 1e-3 --wd 1e-4 --device $Device 2>&1 | Tee-Object -FilePath (Join-Path $LOG "train_s$s.log")
      }
    }
    Step "Stage2 recheck seed$s" { & $PY eval_v2.py recheck --seed $s 2>&1 | Tee-Object -FilePath (Join-Path $LOG "recheck_s$s.log") }
  }
  Step 'aggregate three seeds' { & $PY eval_v2.py aggregate 2>&1 | Tee-Object -FilePath (Join-Path $LOG 'aggregate.log') }
  Step 'v2 delivery report' { & $PY v2_report.py 2>&1 | Tee-Object -FilePath (Join-Path $LOG 'v2_report.log') }
} else {
  Write-Host "Stage2 not requested (-Stage2). Stop after seed42 gate."
}

Write-Host "`n===== DONE (val only; no test executed) ====="
Write-Host ("reports -> " + $LOG)
