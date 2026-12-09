# V3 second-task missing-deliverables runner: read-only, no training, no inference, no test.
# Pure ASCII on purpose: avoids PowerShell 5.1 GBK corruption with Chinese paths.
$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$Py = 'D:\Compiler\Anaconda\APP\python.exe'
if (-not (Test-Path -LiteralPath $Py)) { throw ('python not found: ' + $Py) }

$Salsa = $PSScriptRoot
$Out = Join-Path $Salsa 'outputs\v3_b1_s42'
if (-not (Test-Path -LiteralPath $Out)) { throw ('missing v3_b1_s42 artifacts: ' + $Out) }
Push-Location -LiteralPath $Salsa

$Supplement = Join-Path $Salsa 'v3_b1_supplement.py'
$Verify = Join-Path $Salsa 'v3_b1_supplement_verify.py'

function Remove-IfExists([string]$p) {
    if (Test-Path -LiteralPath $p) { Remove-Item -LiteralPath $p -Force }
}
function Run-Py([string[]]$PyArgs) {
    Write-Host ('RUN python ' + ($PyArgs -join ' '))
    & $Py @PyArgs
    if ($LASTEXITCODE -ne 0) { throw ('python failed with code ' + $LASTEXITCODE + ' : ' + ($PyArgs -join ' ')) }
}

Write-Host '=== STEP 0: full unit tests (read-only) ==='
Run-Py @('-m', 'unittest', 'discover', '-s', 'tests', '-q')

Write-Host '=== STEP 1: derive missing deliverables from existing artifacts ==='
foreach ($p in @(
    (Join-Path $Out 'epoch1_smoke.json'),
    (Join-Path $Out 'v3_b1_s42_compare.json'),
    (Join-Path $Out 'pilot1_supplement\khs_decomposition_val.json'),
    (Join-Path $Out 'pilot1_supplement\equal_recall_pareto_val.json'),
    (Join-Path $Out 'pilot1_supplement\v3_pilot_s42_compare.json'),
    (Join-Path $Out 'pilot1_supplement\b2_label20_prereq.json'),
    (Join-Path $Out 'pilot1_supplement\supplement_index.json'),
    (Join-Path $Out 'V3_第二张任务单_回传\00_V3第二张任务单汇总.md'))) { Remove-IfExists $p }
Run-Py @($Supplement)

Write-Host '=== STEP 2: verify derived deliverables ==='
Run-Py @($Verify)

Pop-Location
Write-Host 'DONE. All missing deliverables derived; no training, no inference, no test access.'
