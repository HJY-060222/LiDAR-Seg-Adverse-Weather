# run_all.ps1 - Direction 29 power-completion (merged 4 weathers) one-click runner
# Usage:
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass; & "<path>\run_all.ps1"
#   Optional: -Only prereg,power,build,train,eval   (comma-separated subset)
# This file is kept pure ASCII for PowerShell 5.1 (no UTF-8 BOM parsing issues).

param(
    [string[]]$Only = @(),
    [string]$Python = "D:\Compiler\Anaconda\APP\python.exe"
)

$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

Write-Host "=== d29_power_red unit tests ==="
& $Python (Join-Path $Here "tests\test_power_red.py")
if ($LASTEXITCODE -ne 0) { Write-Host "UNIT TESTS FAILED - STOP"; exit 1 }

$steps = @(
    @{ Id = 'prereg'; Script = 'prereg.py'; Desc = 'freeze preregistration' },
    @{ Id = 'power';  Script = 'power.py';  Desc = 'power analysis (how many seqs)' },
    @{ Id = 'build';  Script = 'build.py';  Desc = 'merge 4 weathers, V2b forward, build labels/features' },
    @{ Id = 'train';  Script = 'train.py';  Desc = 'LOSO MLP + baselines, 3 seeds' },
    @{ Id = 'eval';   Script = 'eval.py';   Desc = 'formal verdict GO(green)/NO_GO(red)' }
)

# -Only train,eval  bound to string[] either as one "train,eval" or as "train","eval".
# Normalize both forms: split on commas and whitespace, drop empties.
$onlySet = @()
foreach ($tok in $Only) {
    foreach ($piece in ($tok -split '[,\s]+')) {
        $t = $piece.Trim()
        if ($t -ne "") { $onlySet += $t }
    }
}
if ($onlySet.Count -gt 0) { Write-Host ("Only running: " + ($onlySet -join ',')) }

foreach ($s in $steps) {
    if ($onlySet.Count -gt 0 -and $onlySet -notcontains $s.Id) {
        Write-Host ("SKIP  " + $s.Id + "  (" + $s.Desc + ")")
        continue
    }
    Write-Host ("===== RUN " + $s.Id + ": " + $s.Desc + " =====")
    & $Python (Join-Path $Here $s.Script)
    if ($LASTEXITCODE -ne 0) {
        Write-Host ("FAILED at " + $s.Id + " - STOP downstream steps")
        exit 1
    }
}

Write-Host "=== ALL DONE ==="
Write-Host "Verdict: see d29_power_red/outputs/d29/decision.json (status + color)"
