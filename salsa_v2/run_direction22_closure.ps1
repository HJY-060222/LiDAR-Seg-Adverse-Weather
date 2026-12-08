# Direction 22 logic-closure runner: read-only, no training, no inference, no test.
# Pure ASCII on purpose: avoids PowerShell 5.1 GBK corruption with Chinese paths.
$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$Py = 'D:\Compiler\Anaconda\APP\python.exe'
if (-not (Test-Path -LiteralPath $Py)) { throw ('python not found: ' + $Py) }

$Salsa = $PSScriptRoot
$Out = $env:DIRECTION22_CLOSURE_OUT
if (-not $Out) { $Out = Join-Path $Salsa 'outputs\direction22_closure' }
New-Item -ItemType Directory -Force -Path $Out | Out-Null
Push-Location -LiteralPath $Salsa

$Audit = Join-Path $Salsa 'v3_b1_closure_audit.py'
$Report = Join-Path $Salsa 'v3_b1_closure_report.py'
$AuditJson = Join-Path $Out 'direction22_closure_audit.json'
$ClosureJson = Join-Path $Out 'direction22_closure.json'
$ClosureMd = Join-Path $Out 'direction22_closure_report.md'
$EvidenceCsv = Join-Path $Out 'direction22_evidence_table.csv'
$GateCsv = Join-Path $Out 'direction22_gate_table.csv'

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

Write-Host '=== STEP 1: direction-22 closure audit ==='
Remove-IfExists $AuditJson
Run-Py @($Audit, '--out-dir', $Out)

$audit = [System.IO.File]::ReadAllText($AuditJson, [System.Text.Encoding]::UTF8) | ConvertFrom-Json
if (-not $audit.all_pass) {
    $failed = ($audit.checks.PSObject.Properties | Where-Object { -not $_.Value } | ForEach-Object { $_.Name }) -join ', '
    throw ('closure audit failed: ' + $failed)
}

Write-Host '=== STEP 2: direction-22 paper-facing closure report ==='
Remove-IfExists $ClosureJson
Remove-IfExists $ClosureMd
Remove-IfExists $EvidenceCsv
Remove-IfExists $GateCsv
Run-Py @($Report, '--out-dir', $Out)

$closure = [System.IO.File]::ReadAllText($ClosureJson, [System.Text.Encoding]::UTF8) | ConvertFrom-Json
Write-Host ('CLOSURE=' + $closure.closure_status)
Write-Host ('REPORT=' + $ClosureMd)
Pop-Location
Write-Host 'DONE. No training, no inference, no test access.'
