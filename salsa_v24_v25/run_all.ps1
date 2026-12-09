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

Run-Step @('-m','unittest','discover','-s','tests','-v') 'UNIT TESTS'
Run-Step @('main.py','d24','--device','cuda') 'DIRECTION 24'
Run-Step @('main.py','d25','--device','cuda') 'DIRECTION 25'
Write-Host "`nDONE. d24 + d25 complete. No test access."
