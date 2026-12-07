param(
    [string]$SourceDir = 'E:\大三\论文\Scratch_Experiment\03_code（2）\salsa_shape_v1',
    [string]$ExpRoot   = 'E:\大三\论文\Scratch_Experiment',
    [string]$Python    = 'D:\Compiler\Anaconda\APP\python.exe'
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $Python)) { $Python = 'python' }
& (Join-Path $PSScriptRoot 'run_2024.ps1') -SourceDir $SourceDir -ExpRoot $ExpRoot -Python $Python
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
