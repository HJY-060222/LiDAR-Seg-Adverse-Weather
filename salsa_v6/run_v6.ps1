param(
    [Parameter(Mandatory=$true)][string]$ExpRoot,
    [string]$Checkpoint,
    [string]$ReferenceCM,
    [string]$RawRoot,
    [string]$Python = 'python',
    [string]$OutputDir,
    [switch]$Capacity
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
if (!$Checkpoint) { $Checkpoint = Join-Path $repo 'salsa_v2/outputs/v2b_seed42/best_full_lovasz_v2b_s42.pth' }
if (!$ReferenceCM) { $ReferenceCM = Join-Path $repo 'backed_results/salsa_v5_20261212/frames.npz' }
if (!$RawRoot) { $RawRoot = Join-Path $ExpRoot '01_data/SemanticSTF' }
if (!$OutputDir) {
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $prefix = if ($Capacity) { 'salsa_v61_capacity' } else { 'salsa_v6' }
    $OutputDir = Join-Path $repo "backed_results/${prefix}_s42_$stamp"
}
if (Test-Path -LiteralPath $OutputDir) { throw "Output already exists: $OutputDir" }
foreach ($file in @($Checkpoint, $ReferenceCM, (Join-Path $ExpRoot '02_processed/splits/dense_fog_split.json'))) {
    if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing input: $file" }
}
if (!(Test-Path -LiteralPath (Join-Path $RawRoot 'dense_fog/velodyne') -PathType Container)) {
    throw "Expected dense_fog/velodyne under $RawRoot"
}
function Invoke-V6Python([string[]]$Arguments) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try { & $Python @Arguments } finally { $ErrorActionPreference = $previous }
    if ($LASTEXITCODE -ne 0) { throw "V6 failed during $($Arguments[0]). Return the first error." }
}
Invoke-V6Python @('-c', "import torch; assert torch.cuda.is_available(), 'CUDA is required on the host'; print(torch.cuda.get_device_name(0))")
$env:OMP_NUM_THREADS = '2'
Invoke-V6Python @('-B','-m','unittest','discover','-s',$PSScriptRoot,'-p','test_*.py','-v')
$pilotArgs = @('-B',(Join-Path $PSScriptRoot 'pilot.py'),'--root',$ExpRoot,'--raw-root',$RawRoot,
               '--weights',$Checkpoint,'--reference',$ReferenceCM,'--out',$OutputDir,'--device','cuda')
if ($Capacity) { $pilotArgs += '--capacity' }
Invoke-V6Python $pilotArgs
foreach ($name in @('coverage.json','comparison.csv','frames.npz','result.json')) {
    if (!(Test-Path -LiteralPath (Join-Path $OutputDir $name) -PathType Leaf)) { throw "Missing result: $name" }
}
$summary = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $OutputDir 'result.json') | ConvertFrom-Json
if (!$summary.decision -or $summary.test_access -ne $false) { throw 'Invalid V6 decision or split' }
if ($Capacity -and $summary.variant -ne 'v6.1_capacity') { throw 'Expected a V6.1 capacity report' }
$archive = "$OutputDir.zip"
if (Test-Path -LiteralPath $archive) { throw "Archive already exists: $archive" }
Compress-Archive -Path (Join-Path $OutputDir '*') -DestinationPath $archive
Write-Host "V6 $($summary.decision). Return: $archive"
