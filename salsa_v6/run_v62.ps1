param(
    [Parameter(Mandatory=$true)][string]$ExpRoot,
    [Parameter(Mandatory=$true,ParameterSetName='Reuse')][string]$Point42,
    [Parameter(Mandatory=$true,ParameterSetName='Rebuild')][switch]$Refit42,
    [string]$WeightsRoot,
    [string]$ReferenceDir,
    [string]$RawRoot,
    [string]$Python='python',
    [string]$OutputDir
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
if (!$WeightsRoot) { $WeightsRoot = Join-Path $repo 'salsa_v2/outputs' }
if (!$RawRoot) { $RawRoot = Join-Path $ExpRoot '01_data/SemanticSTF' }
if (!$OutputDir) {
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $OutputDir = Join-Path $repo "backed_results/salsa_v62_$stamp"
}
if ($PSCmdlet.ParameterSetName -eq 'Rebuild' -and !$Refit42) { throw 'Specify -Point42 or -Refit42' }
if ($Point42 -and !(Test-Path -LiteralPath $Point42 -PathType Leaf)) { throw "Missing point.pth: $Point42" }
if (!(Test-Path -LiteralPath (Join-Path $RawRoot 'dense_fog/velodyne') -PathType Container)) {
    throw "Missing dense_fog/velodyne under $RawRoot"
}
if (Test-Path -LiteralPath "$OutputDir.zip") { throw 'Complete ZIP exists. Return the existing file.' }

function Invoke-Confirmation([string[]]$Arguments) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try { & $Python @Arguments } finally { $ErrorActionPreference = $previous }
    if ($LASTEXITCODE -ne 0) { throw "V6.2 failed during $($Arguments[0]). Return the first error and frame ID." }
}
$env:OMP_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
$env:PYTHONIOENCODING='utf-8'
Invoke-Confirmation @('-c',"import torch; assert torch.cuda.is_available(), 'CUDA required on host'; print(torch.cuda.get_device_name(0))")
Write-Host 'Synthetic test stage. Ignore synthetic metrics.'
Invoke-Confirmation @('-B','-m','unittest','discover','-s',$PSScriptRoot,'-p','test_*.py','-v')
$runArgs = @('-B','-u',(Join-Path $PSScriptRoot 'confirm62.py'),'--root',$ExpRoot,'--raw-root',$RawRoot,
             '--weights-root',$WeightsRoot,'--device','cuda','--out',$OutputDir)
if ($Point42) { $runArgs += @('--point42',$Point42) }
if ($ReferenceDir) { $runArgs += @('--reference-dir',$ReferenceDir) }
Write-Host "Real V6.2 run. Output: $OutputDir"
Invoke-Confirmation $runArgs
$files = @('manifest.json','three_seed_val_v62.json')
foreach ($seed in @(42,123,2024)) {
    foreach ($file in @('complete.json','frames.npz','result.json','comparison.csv','point.pth')) {
        $files += "s$seed/$file"
    }
}
foreach ($name in $files) {
    if (!(Test-Path -LiteralPath (Join-Path $OutputDir $name) -PathType Leaf)) { throw "Missing $name" }
}
$report = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $OutputDir 'three_seed_val_v62.json') | ConvertFrom-Json
if ($report.test_access -ne $false -or $report.primary -ne 'point_vs_v2b') { throw 'Unexpected report' }
# Whitelist only the 17 declared artifacts; avoid scooping up unrelated files.
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$archive = "$OutputDir.zip"
$partial = "$OutputDir.$([guid]::NewGuid().ToString('N')).tmp"
$zip = [System.IO.Compression.ZipFile]::Open($partial,[System.IO.Compression.ZipArchiveMode]::Create)
try {
    foreach ($name in $files) {
        [void][System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip,(Join-Path $OutputDir $name),$name)
    }
} finally { $zip.Dispose() }
[System.IO.File]::Move($partial,$archive)
Write-Host "Point vs V2b: $($report.comparisons.point_vs_v2b.evidence)"
Write-Host "Return: $archive"
