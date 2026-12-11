# One-shot runner for direction 27/24/29 finalization (CPU only, ~1-2 min)
#
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass; & "<this file's full path>\run_all.ps1"
#
# Options: -Only 24   (comma separated: 24,27,29)
# NOTE: This file is ASCII-only so Windows PowerShell 5.1 can parse it regardless of BOM.
#       Chinese text is emitted by the Python scripts (PYTHONUTF8=1).
param([string[]]$Only = @())

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
chcp 65001 | Out-Null
$env:PYTHONUTF8 = '1'

$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
function Want($id) { if ($Only.Count -eq 0) { return $true }; return ($Only -contains $id) }

# Python: prefer any available interpreter (scripts are CPU-only; no torch needed)
$Cand = @()
if ($env:EXP_PYTHON) { $Cand += $env:EXP_PYTHON }
$Cand += 'D:\Compiler\Anaconda\APP\python.exe'
$c = Get-Command python -ErrorAction SilentlyContinue
if ($c) { $Cand += $c.Source }
$Py = $null
foreach ($p in $Cand) { if ($p -and (Test-Path $p)) { $Py = $p; break } }
if (-not $Py) { throw 'Python not found; set $env:EXP_PYTHON' }
Write-Host "Python: $Py"

Push-Location $Here
try {
    Write-Host "==== 0. Unit tests (stop on failure) ===="
    & $Py 'tests\test_finalize.py'
    if ($LASTEXITCODE -ne 0) { throw 'Unit tests failed; stop per discipline' }

    $steps = @(
        @{ Id='24'; Name='D24 recall ceiling / frontier'; Script='finalize_d24.py' },
        @{ Id='29'; Name='D29 close underpowered';        Script='finalize_d29.py' },
        @{ Id='27'; Name='D27 gold gate';                 Script='finalize_d27.py' }
    )
    foreach ($s in $steps) {
        if (-not (Want $s.Id)) { continue }
        Write-Host "==== [$($s.Id)] $($s.Name) ===="
        & $Py $s.Script
        if ($LASTEXITCODE -ne 0) { throw "Stage failed: $($s.Name)" }
    }

    Write-Host "==== Summary ===="
    foreach ($id in @('24','29','27')) {
        if (-not (Want $id)) { continue }
        $p = Join-Path $Here "finalize_outputs\d$id\finalize.json"
        if (Test-Path $p) {
            $j = Get-Content $p -Raw -Encoding UTF8 | ConvertFrom-Json
            Write-Host ("Direction {0}: {1} -- {2}" -f $id, $j.status, $j.reason)
        } else { Write-Host "Direction $id : no output" }
    }
    Write-Host "Done. Outputs: finalize_outputs\d24,d27,d29\finalize.json (.md)"
} finally { Pop-Location }
