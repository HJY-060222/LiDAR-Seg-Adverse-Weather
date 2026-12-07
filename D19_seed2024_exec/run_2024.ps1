param(
    [Parameter(Mandatory=$true)][string]$SourceDir,
    [Parameter(Mandatory=$true)][string]$ExpRoot,
    [string]$Python = "python",
    [string]$OutputRoot,
    [string]$RawRoot
)
$ErrorActionPreference = "Stop"
$src = (Resolve-Path -LiteralPath $SourceDir).Path
$env:EXP_ROOT = (Resolve-Path -LiteralPath $ExpRoot).Path
if (!$OutputRoot) { $OutputRoot = Join-Path $src "outputs" }
if (!$RawRoot) { $RawRoot = Join-Path $env:EXP_ROOT "01_data\SemanticSTF" }
$env:STF_RAW_ROOT = (Resolve-Path -LiteralPath $RawRoot).Path
$env:SHAPE_OUT = (Resolve-Path -LiteralPath $OutputRoot).Path
$env:PYTHONPATH = "$src;$env:PYTHONPATH"
$env:PYTHONUTF8 = "1"
$env:AUDIT_DIR = "full_pair_audit_2024_v2"
function Invoke-Python([string[]]$ArgList) {
    & $Python @ArgList
    if ($LASTEXITCODE -ne 0) { throw "Python failed: $($ArgList[0]) ($LASTEXITCODE)" }
}
foreach ($f in @("best_full_s42.pth","ablation_full_pair/best_full_pair_s42.pth",
                  "seed123/best_full_s123.pth","seed123/best_full_pair_s123.pth")) {
    if (!(Test-Path -LiteralPath (Join-Path $env:SHAPE_OUT $f))) { throw "Missing $f in SHAPE_OUT" }
}
Invoke-Python -ArgList @("-c","import torch; assert torch.cuda.is_available(), 'CUDA unavailable'")
$sd = Join-Path $env:SHAPE_OUT "seed2024"
$summary = Join-Path $sd "fit_pair_summary_s2024.json"
if (!(Test-Path -LiteralPath $summary)) {
    if ((Test-Path -LiteralPath $sd) -and (Get-ChildItem -Force -LiteralPath $sd | Select-Object -First 1)) {
        throw "Partial seed2024 output exists; inspect and archive it before restarting."
    }
    Invoke-Python -ArgList @((Join-Path $src "main.py"),"fit-s123","--seed","2024","--weather","dense_fog",
                              "--batch","8","--epochs","50","--patience","10","--lr","1e-3","--wd","1e-4","--device","cuda")
}
$config = Get-Content -Raw -Encoding UTF8 -LiteralPath $summary | ConvertFrom-Json
if ($config.seed -ne 2024 -or !$config.shared_tensors_equal_at_init -or $config.weather -ne "dense_fog" -or
    $config.frozen_protocol.batch -ne 8 -or $config.frozen_protocol.epochs -ne 50 -or $config.frozen_protocol.patience -ne 10) {
    throw "Seed 2024 training summary disagrees with frozen protocol."
}
foreach ($seed in @(42,123,2024)) {
    $env:AUDIT_SEED = "$seed"
    Invoke-Python -ArgList @((Join-Path $PSScriptRoot "full_pair_val_audit.py"))
}
Invoke-Python -ArgList @((Join-Path $PSScriptRoot "aggregate.py"),(Join-Path $env:SHAPE_OUT $env:AUDIT_DIR))
