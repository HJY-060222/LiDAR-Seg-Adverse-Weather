param(
    [Parameter(Mandatory=$true)][string]$ExpRoot,
    [string]$Python="python",
    [string]$RawRoot,
    [string]$WeightsRoot,
    [string]$OriginalZip,
    [string]$CoreZip,
    [string]$OutputDir
)
$ErrorActionPreference='Stop'
$repo=Split-Path -Parent $PSScriptRoot
if (!$RawRoot) { $RawRoot=Join-Path $ExpRoot '01_data/SemanticSTF' }
if (!$WeightsRoot) { $WeightsRoot=Join-Path $repo 'salsa_v2/outputs' }
if (!$OriginalZip) { $OriginalZip=Join-Path $repo 'backed_results/salsa_v62_20261214_211236.zip' }
if (!$CoreZip) { $CoreZip=Join-Path $repo 'backed_results/v7_20261215_124715_core5json.zip' }
if (!$OutputDir) { $OutputDir=Join-Path $repo ('backed_results/v8_probe_'+(Get-Date -Format 'yyyyMMdd_HHmmss')) }
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:PYTHONIOENCODING='utf-8'
function Invoke-ProbePython([string[]]$Arguments) {
    $saved=$ErrorActionPreference
    $ErrorActionPreference='Continue'
    try { & $Python @Arguments } finally { $ErrorActionPreference=$saved }
    if ($LASTEXITCODE -ne 0) { throw "Probe failed ($LASTEXITCODE). Preserve the first traceback." }
}
Write-Host "Output=$OutputDir"
Write-Host 'Synthetic tests only. Ignore synthetic scores.'
Invoke-ProbePython @('-B','-m','unittest','discover','-s',$PSScriptRoot,'-p','test_*.py','-v')
$scriptFile=Join-Path $PSScriptRoot 'audit_v8.py'
if (!(Test-Path -LiteralPath "$OutputDir.zip")) {
    Write-Host 'REAL VAL ONLY: frozen V2b and Point'
    Invoke-ProbePython @('-B','-u',$scriptFile,'run','--root',$ExpRoot,'--raw-root',$RawRoot,
        '--original',$OriginalZip,'--core',$CoreZip,'--weights',$WeightsRoot,'--out',$OutputDir)
}
Invoke-ProbePython @('-B',$scriptFile,'verify',"$OutputDir.zip",'--original',$OriginalZip,'--core',$CoreZip)
