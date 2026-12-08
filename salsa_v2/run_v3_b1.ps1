# V3-B1 seed42 pilot: one-shot runner (train/val only; test is forbidden).
# Pure ASCII on purpose: avoids PowerShell 5.1 GBK corruption with Chinese paths.
$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$Py = 'D:\Compiler\Anaconda\APP\python.exe'
if (-not (Test-Path -LiteralPath $Py)) { throw ('python not found: ' + $Py) }

$Salsa = $PSScriptRoot
$B1 = Join-Path $Salsa 'outputs\v3_b1_s42'
New-Item -ItemType Directory -Force -Path $B1 | Out-Null

$Loss = Join-Path $Salsa 'v3_b1_loss.py'
$Train = Join-Path $Salsa 'v3_b1_train.py'
$Eval = Join-Path $Salsa 'v3_b1_eval.py'
$Equal = Join-Path $Salsa 'v3_b1_equal_recall.py'
$Extras = Join-Path $Salsa 'v3_b1_extras.py'
$Summary = Join-Path $Salsa 'v3_b1_summary.py'

$Cfg = Join-Path $B1 'step0_calibration.json'
$Timing = Join-Path $B1 'timing\timing_B1_full_s42.json'
$EqJson = Join-Path $B1 'equal_recall_val.json'
$EqReport = Join-Path $B1 'equal_recall_report.md'
$ExJson = Join-Path $B1 'v3_b1_extras.json'
$ExReport = Join-Path $B1 'v3_b1_extras_report.md'
$SumJson = Join-Path $B1 'summary.json'
$SumReport = Join-Path $B1 'summary_report.md'

function Remove-IfExists([string]$p) {
    if (Test-Path -LiteralPath $p) { Remove-Item -LiteralPath $p -Force }
}
function Run-Py([string[]]$PyArgs) {
    Write-Host ('RUN python ' + ($PyArgs -join ' '))
    & $Py @PyArgs
    if ($LASTEXITCODE -ne 0) { throw ('python failed with code ' + $LASTEXITCODE + ' : ' + ($PyArgs -join ' ')) }
}

# Derived JSON/MD are regenerated; training weights/CMs are never overwritten.
Remove-IfExists $Cfg
Remove-IfExists $Timing
Remove-IfExists $EqJson
Remove-IfExists $EqReport
Remove-IfExists $ExJson
Remove-IfExists $ExReport
Remove-IfExists $SumJson
Remove-IfExists $SumReport

Write-Host '=== STEP 0: gradient calibration (train only) ==='
Run-Py @($Loss, '--seed', '42', '--batch', '8', '--out', $Cfg)

Write-Host '=== STEP 0b: one-epoch timing and memory probe ==='
Run-Py @($Train, '--arm', 'B1_full', '--seed', '42', '--timing', '--out-dir', (Join-Path $B1 'timing'))

Write-Host '=== STEP 1: first two arms (undiluted_maxp, B1_full) ==='
Run-Py @($Train, '--arm', 'undiluted_maxp', '--seed', '42')
Run-Py @($Train, '--arm', 'B1_full', '--seed', '42')
Run-Py @($Eval, '--arms', 'undiluted_maxp,B1_full', '--seed', '42')

Write-Host '=== STEP 2: equal-recall simple controls (first two arms) ==='
Run-Py @($Equal, '--arms', 'full_v2,full_lovasz_v2b,full_lovasz_all_s42,undiluted_maxp,B1_full', '--seed', '42')

Write-Host '=== STEP 3: preliminary strict decision ==='
Run-Py @($Summary, '--seed', '42')
$pre = Get-Content -LiteralPath $SumJson -Raw | ConvertFrom-Json
Write-Host ('PRELIMINARY OVERALL=' + $pre.overall)

if ($pre.overall -eq 'GO_SEED42_ELIGIBLE') {
    Write-Host '=== STEP 4: B1 passed seed42; add two decomposition arms ==='
    Run-Py @($Train, '--arm', 'denom_only', '--seed', '42')
    Run-Py @($Train, '--arm', 'volume_only', '--seed', '42')
    Run-Py @($Eval, '--arms', 'denom_only,volume_only', '--seed', '42')
    Remove-IfExists $EqJson
    Remove-IfExists $EqReport
    Run-Py @($Equal, '--arms', 'full_v2,full_lovasz_v2b,full_lovasz_all_s42,undiluted_maxp,denom_only,volume_only,B1_full', '--seed', '42')
} else {
    Write-Host '=== STEP 4 skipped: seed42 failed strict gate; recipe closes ==='
}

Write-Host '=== STEP 5: parallel provenance / KHS correction / B2 archive ==='
Run-Py @($Extras, '--device', 'cuda')

Write-Host '=== STEP 6: final summary ==='
Remove-IfExists $SumJson
Remove-IfExists $SumReport
Run-Py @($Summary, '--seed', '42')
$final = Get-Content -LiteralPath $SumJson -Raw | ConvertFrom-Json
Write-Host ('FINAL OVERALL=' + $final.overall)
Write-Host ('SUMMARY=' + $SumJson)
Write-Host 'DONE. Test set was never accessed.'
