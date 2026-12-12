param(
    [Parameter(Mandatory=$true)][string]$ExpRoot,
    [string]$RawRoot,
    [string]$Checkpoint,
    [string]$ReferenceCM,
    [string]$Python = 'python',
    [string]$OutputDir = (Join-Path $PSScriptRoot 'outputs\dense_fog_s42')
)
$ErrorActionPreference = 'Stop'
$v2 = Join-Path $PSScriptRoot '..\salsa_v2\outputs\v2b_seed42'
if (!$Checkpoint) { $Checkpoint = Join-Path $v2 'best_full_lovasz_v2b_s42.pth' }
if (!$ReferenceCM) { $ReferenceCM = Join-Path $v2 'val_cm_full_lovasz_v2b_s42.npz' }
if (!$RawRoot) { $RawRoot = Join-Path $ExpRoot '01_data\SemanticSTF' }
if (Test-Path -LiteralPath $OutputDir) { throw "Output directory already exists: $OutputDir" }
foreach ($file in @($Checkpoint, $ReferenceCM, (Join-Path $ExpRoot '02_processed\splits\dense_fog_split.json'))) {
    if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing file: $file" }
}
if (!(Test-Path -LiteralPath (Join-Path $RawRoot 'dense_fog\velodyne') -PathType Container)) {
    throw "Expected dense_fog\velodyne under $RawRoot"
}
function Invoke-V5Python([string[]]$Arguments) {
    $prior = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try { & $Python @Arguments } finally { $ErrorActionPreference = $prior }
    if ($LASTEXITCODE -ne 0) { throw "V5 failed during $($Arguments[0]). Return the first error." }
}
Invoke-V5Python @('-c', "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0))")
Invoke-V5Python @('-m','unittest','discover','-s',$PSScriptRoot,'-p','test_v5.py','-v')
Invoke-V5Python @((Join-Path $PSScriptRoot 'pilot.py'),'--root',$ExpRoot,'--raw-root',$RawRoot,
                  '--weights',$Checkpoint,'--reference',$ReferenceCM,'--out',$OutputDir,'--device','cuda')
$summary = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $OutputDir 'result.json') | ConvertFrom-Json
if (!$summary.decision) { throw 'Missing V5 decision' }
Write-Host "V5 $($summary.decision) -- return artifacts in $OutputDir"
