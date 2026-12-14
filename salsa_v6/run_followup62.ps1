param(
    [Parameter(Mandatory=$true)][string]$ExpRoot,
    [Parameter(Mandatory=$true)][string]$OriginalZip,
    [string]$WeightsRoot,
    [string]$ReferenceDir,
    [string]$RawRoot,
    [string]$Python='python',
    [string]$OutputDir
)
$ErrorActionPreference='Stop'
$repo=Split-Path -Parent $PSScriptRoot
if (!$WeightsRoot) { $WeightsRoot=Join-Path $repo 'salsa_v2/outputs' }
if (!$RawRoot) { $RawRoot=Join-Path $ExpRoot '01_data/SemanticSTF' }
if (!$OutputDir) { $OutputDir=Join-Path $repo ('backed_results/salsa_v62_followup_'+(Get-Date -Format 'yyyyMMdd_HHmmss')) }
if (Test-Path -LiteralPath "$OutputDir.zip") { throw 'ZIP exists. Verify and return that ZIP.' }
$env:OMP_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
$env:PYTHONIOENCODING='utf-8'
function Invoke-ValidationPython([string[]]$Arguments) {
    $saved=$ErrorActionPreference
    $ErrorActionPreference='Continue'
    try { & $Python @Arguments } finally { $ErrorActionPreference=$saved }
    if ($LASTEXITCODE -ne 0) { throw "Failed ($LASTEXITCODE). Return first traceback and context." }
}
Write-Host "Original=$OriginalZip Output=$OutputDir"
Invoke-ValidationPython @('-B',(Join-Path $PSScriptRoot 'check_v62_package.py'),$OriginalZip)
Invoke-ValidationPython @('-B','-c',"import torch; assert torch.cuda.is_available(), 'CUDA required'; print(torch.cuda.get_device_name())")
Write-Host 'Synthetic tests only. Ignore synthetic scores.'
Invoke-ValidationPython @('-B','-m','unittest','discover','-s',$PSScriptRoot,'-p','test_*.py','-v')
$opts=@('-B','-u',(Join-Path $PSScriptRoot 'followup62.py'),'run','--original',$OriginalZip,
    '--root',$ExpRoot,'--out',$OutputDir,'--raw-root',$RawRoot,'--weights-root',$WeightsRoot)
if ($ReferenceDir) { $opts+=@('--reference-dir',$ReferenceDir) }
Write-Host 'Real dense_fog train/val controls and benchmark'
Invoke-ValidationPython $opts
