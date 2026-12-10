param(
    [Parameter(Mandatory=$true)][string]$ExpRoot,
    [string]$LegacyInputDir,
    [switch]$RunCorrected
)
$ErrorActionPreference = 'Stop'
$Here = $PSScriptRoot
$Py = 'D:\Compiler\Anaconda\APP\python.exe'
if (-not (Test-Path -LiteralPath $Py)) { $Py = 'python' }
$env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $Here

function Run-Step([string[]]$ArgsList) {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try { & $Py @ArgsList } finally { $ErrorActionPreference = $prev }
    if ($LASTEXITCODE -ne 0) { throw ("FAILED: " + ($ArgsList -join " ")) }
}
Run-Step @('-m','unittest','discover','-s','tests','-v')
if ($LegacyInputDir) {
    Run-Step @('main.py','audit-floor','--exp-root',$ExpRoot,'--input-dir',$LegacyInputDir,'--device','cpu')
    Write-Host "Legacy audit complete. Read gate0.json. No intervention executed."
    exit 0
}
if (-not $RunCorrected) { throw "Choose -LegacyInputDir for CPU audit or -RunCorrected for a new corrected pilot." }
$hash = & $Py -c "import main; from types import SimpleNamespace; print(main.out_root(SimpleNamespace(config=None))[0])"
if ($LASTEXITCODE -ne 0) { throw "Cannot resolve output directory" }
$dst = $hash.Trim()
$prior = Join-Path $dst "gate0.json"
if (Test-Path -LiteralPath $prior) {
    $old = Get-Content -LiteralPath $prior -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($old.status -ne "CONTINUE") { throw "Existing gate is not CONTINUE; stop and report gate0.json." }
}
Run-Step @('main.py','smoke','--exp-root',$ExpRoot,'--device','cuda')
Run-Step @('main.py','parity','--exp-root',$ExpRoot,'--split','val','--device','cuda')
$parity = Get-Content -LiteralPath (Join-Path $dst 'parity.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if ($parity.parity_ok -ne $true) { throw "Parity failed" }
Run-Step @('main.py','extract','--exp-root',$ExpRoot,'--splits','train','val','--device','cuda')
Run-Step @('main.py','audit-floor','--exp-root',$ExpRoot,'--device','cpu')
$gate = Get-Content -LiteralPath (Join-Path $dst 'gate0.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if ($gate.status -eq 'CONTINUE') {
    Run-Step @('main.py','probe','--exp-root',$ExpRoot,'--phase','interventions','--splits','train','val','--device','cuda')
    Run-Step @('main.py','fit-verifier','--exp-root',$ExpRoot,'--split','train','--device','cpu')
    Run-Step @('main.py','val-report','--exp-root',$ExpRoot,'--split','val','--device','cpu')
}
Run-Step @('main.py','pack','--exp-root',$ExpRoot)
Write-Host "Completed. No test or student training."
