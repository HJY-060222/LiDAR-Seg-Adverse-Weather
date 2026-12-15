param(
    [Parameter(Mandatory=$true)][ValidateSet("observe","full")][string]$Stage,
    [Parameter(Mandatory=$true)][string]$ExpRoot,
    [string]$Python="python",
    [string]$RawRoot,
    [string]$WeightsRoot,
    [string]$OriginalZip,
    [string]$OutputDir
)
$ErrorActionPreference="Stop"
$repo=Split-Path -Parent $PSScriptRoot
if (!$OutputDir) { $OutputDir=Join-Path $repo ('backed_results/v7_'+(Get-Date -Format 'yyyyMMdd_HHmmss')) }
if (!$RawRoot) { $RawRoot=Join-Path $ExpRoot '01_data/SemanticSTF' }
if (!$WeightsRoot) { $WeightsRoot=Join-Path $repo 'salsa_v2/outputs' }
if (!$OriginalZip) { $OriginalZip=Join-Path $repo 'backed_results/salsa_v62_20261214_211236.zip' }
$env:PYTHONIOENCODING='utf-8'
$env:OMP_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
function Invoke-WeatherResearch([string[]]$Arguments) {
    $prev=$ErrorActionPreference
    $ErrorActionPreference='Continue'
    try { & $Python @Arguments } finally { $ErrorActionPreference=$prev }
    if ($LASTEXITCODE -ne 0) { throw "V7 failed ($LASTEXITCODE). Preserve results and first traceback." }
}
$Stage=$Stage.ToLowerInvariant()
Write-Host "V7 $Stage Output=$OutputDir"
Write-Host "Synthetic tests only. Ignore all temporary scores."
Invoke-WeatherResearch @('-B','-m','unittest','discover','-s',$PSScriptRoot,'-p','test_*.py','-v')
Write-Host "REAL FOUR-WEATHER TRAIN AND VALIDATION ONLY"
Invoke-WeatherResearch @('-B','-u',(Join-Path $PSScriptRoot 'main.py'),$Stage,'--root',$ExpRoot,
    '--raw-root',$RawRoot,'--weights',$WeightsRoot,'--original',$OriginalZip,'--out',$OutputDir)
