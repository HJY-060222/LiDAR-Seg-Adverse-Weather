param(
    [Parameter(Mandatory=$true)][string]$ExpRoot,
    [Parameter(Mandatory=$true)][string]$Checkpoint,
    [Parameter(Mandatory=$true)][string]$ReferenceCM,
    [string]$Python = 'python',
    [string]$SourceDir = (Join-Path $PSScriptRoot '..\salsa_v2'),
    [string]$OutputDir = (Join-Path $PSScriptRoot 'outputs\phase_s42_val_run1')
)
$ErrorActionPreference = 'Stop'
foreach ($path in @($Checkpoint, $ReferenceCM, (Join-Path $SourceDir 'data.py'),
                    (Join-Path $SourceDir 'models\salsa_full.py'),
                    (Join-Path $ExpRoot '02_processed\splits\dense_fog_split.json'))) {
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing input: $path" }
}
if (Test-Path -LiteralPath $OutputDir) { throw "Output exists: $OutputDir. Inspect it before starting another run." }
& $Python -c "import numpy, torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw 'Python/CUDA preflight failed' }
& $Python -m unittest discover -s $PSScriptRoot -p test_phase.py -v
if ($LASTEXITCODE -ne 0) { throw 'Unit tests failed' }
& $Python (Join-Path $PSScriptRoot 'phase_pilot.py') --source $SourceDir --root $ExpRoot --weights $Checkpoint --reference $ReferenceCM --device cuda --out $OutputDir
if ($LASTEXITCODE -ne 0) { throw 'Pilot failed. Return the first error and frame ID.' }
foreach ($name in @('result.json', 'frames.npz')) {
    $file = Join-Path $OutputDir $name
    if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing result: $file" }
    Write-Output $file
}
