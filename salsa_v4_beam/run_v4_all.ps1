$ErrorActionPreference = 'Stop'
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass | Out-Null

$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Py = 'D:\Compiler\Anaconda\APP\python.exe'
if (-not (Test-Path -LiteralPath $Py)) { $Py = 'python' }
$env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $Here

function Run-Step([string[]]$a, [string]$label) {
    Write-Host ("`n=== " + $label + " ===")
    & $Py @a
    if ($LASTEXITCODE -ne 0) { throw ("FAILED " + $label + " code=" + $LASTEXITCODE) }
}

# 0) 封箱方向21/22（只读）
Run-Step @('seal_directions21_22.py') 'SEAL directions 21/22'

# 1) 自检单测
Run-Step @('-m','unittest','discover','-s','tests','-v') 'UNIT TESTS'

# 2) V4 Gate0：smoke / parity / extract / probe(coverage)
Run-Step @('main.py','smoke','--device','cuda') 'SMOKE'
Run-Step @('main.py','parity','--split','val','--seed','42','--device','cuda') 'PARITY val'
$parityPath = Join-Path $Here 'outputs\v4_beam\86973b3233fb\s42\parity.json'
$parity = Get-Content -LiteralPath $parityPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($parity.parity_ok -ne $true) { throw "Gate0 parity failed: $parityPath" }
Run-Step @('main.py','extract','--splits','train','val','--seed','42','--device','cuda') 'EXTRACT candidates'
Run-Step @('main.py','probe','--phase','coverage','--seed','42') 'PROBE coverage'

# 3) Gate 0 已通过（parity_ok=true），继续冻结权重干预与验证器
Run-Step @('main.py','probe','--phase','interventions','--splits','train','val','--seed','42','--device','cuda') 'PROBE interventions'
Run-Step @('main.py','fit-verifier','--split','train','--seed','42') 'FIT verifier'
Run-Step @('main.py','val-report','--split','val','--seed','42','--device','cuda') 'VAL report'
Run-Step @('main.py','pack','--seed','42') 'PACK'

Write-Host "`nDONE. Seal + unit tests + Gate0 + interventions + verifier + val-report + pack complete. No test access."
