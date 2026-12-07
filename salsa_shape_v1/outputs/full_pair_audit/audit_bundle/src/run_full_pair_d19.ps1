# run_full_pair_d19.ps1 - Direction 19: full_pair audit + source bundle + Seed 123 validation
# Order: Part1 -> Part2 -> gate -> Part3 -> recheck -> decision -> report
# Redlines: no test access; no modification of existing assets; new outputs only in outputs/full_pair_audit/
# NOTE: Keep this file ASCII-only. Windows PowerShell 5.1 reads BOM-less UTF-8 as ANSI,
#       so non-ASCII literals here would corrupt EXP_ROOT/STF_RAW_ROOT.
# Usage:
#   & "...\run_full_pair_d19.ps1"             full flow (incl Seed 123 if gate passes)
#   & "...\run_full_pair_d19.ps1" -Part12Only Part1+Part2 + gate only, no training
#   & "...\run_full_pair_d19.ps1" -SkipPart1  skip bundle if already done
param(
  [string]$ExpRoot = '',
  [string]$Device = 'cuda',
  [int]$Epochs = 50,
  [switch]$Part12Only,
  [switch]$SkipPart1
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if ([string]::IsNullOrEmpty($ExpRoot)) {
  $ExpRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
}
$env:EXP_ROOT = $ExpRoot
$env:SHAPE_OUT = Join-Path $PSScriptRoot 'outputs'
$env:STF_RAW_ROOT = Join-Path $ExpRoot '01_data\SemanticSTF'
$env:PYTHONUTF8 = '1'
$PY = 'D:\Compiler\Anaconda\APP\python.exe'
if (-not (Test-Path $PY)) { $PY = 'python' }

function Invoke-Step {
  param([string]$Name, [scriptblock]$Body)
  Write-Host "`n===== $Name ====="
  $prev = $ErrorActionPreference
  $ErrorActionPreference = 'Continue'
  try { & $Body } finally { $ErrorActionPreference = $prev }
  if ($LASTEXITCODE -ne 0) { Write-Host "!! $Name failed (exit $LASTEXITCODE)"; exit 1 }
}

$AUDIT = Join-Path $env:SHAPE_OUT 'full_pair_audit'
New-Item -ItemType Directory -Force $AUDIT | Out-Null

if (-not $SkipPart1) {
  Invoke-Step -Name 'Part1 bundle' -Body { & $PY part1_bundle.py }
}

Invoke-Step -Name 'Part2 recheck seed42' -Body { & $PY full_pair_val_audit.py }

Write-Host "`n===== Part2 gate ====="
$prev = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
& $PY part3_gate.py check-part2
$gate_rc = $LASTEXITCODE
$ErrorActionPreference = $prev
if ($gate_rc -ne 0) {
  Write-Host "!! Part2 gate NOT passed (exit $gate_rc) - stop here per task spec."
  Write-Host "   Return Part1+Part2 results to GPT for review."
  Invoke-Step -Name 'report Part1+Part2' -Body { & $PY part3_gate.py report }
  Write-Host "`n===== STOP AT PART 2 GATE =====`n"
  exit 0
}
Write-Host "Part2 gate passed -> enter Part3 Seed 123"

if ($Part12Only) {
  Write-Host "`n-Part12Only set: stop here, no training.`n"
  exit 0
}

Invoke-Step -Name 'Part3 Seed123 pair training' -Body {
  & $PY main.py fit-s123 --seed 123 --weather dense_fog --batch 8 --epochs $Epochs --patience 10 --lr 1e-3 --wd 1e-4 --device $Device
}
Invoke-Step -Name 'Part3 Seed123 recheck' -Body {
  $env:AUDIT_SEED = '123'
  $env:AUDIT_DIR = 'full_pair_audit'
  & $PY full_pair_val_audit.py
  Remove-Item Env:\AUDIT_SEED -ErrorAction SilentlyContinue
  Remove-Item Env:\AUDIT_DIR -ErrorAction SilentlyContinue
}
Invoke-Step -Name 'Seed123 decision 3.4' -Body { & $PY part3_gate.py s123-decision }
Invoke-Step -Name 'final report' -Body { & $PY part3_gate.py report }

Write-Host "`n===== ALL DONE Direction 19 ====="
Write-Host ('audit outputs -> ' + $AUDIT)
