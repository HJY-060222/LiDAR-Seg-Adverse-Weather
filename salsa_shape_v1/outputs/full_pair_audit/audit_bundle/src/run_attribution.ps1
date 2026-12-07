# 玻尔归因链：零训练偏置检验 + 两组消融 + 汇总判据
# 前置：已跑过 run_all.ps1（需要 init_full/best_full/逐帧CM/perm_control/fit_pair_summary）。
# 顺序：export-val-logits -> bias-check -> fit-ablation(full_pair,shape_ce) -> signal-summary
param(
    [string]$ExpRoot = 'E:\大三\论文\Scratch_Experiment',
    [string]$StfRawRoot = 'E:\大三\论文\Scratch_Experiment\01_data\SemanticSTF',
    [string]$Device = 'cuda',
    [int]$Epochs = 50,
    [switch]$SkipAblation,  # 只做偏置检验+汇总（消融已跑过时用）
    [switch]$SkipBias       # 偏置检验已跑过、只需续跑消融+汇总时用
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:EXP_ROOT = $ExpRoot
$env:STF_RAW_ROOT = $StfRawRoot
$env:SHAPE_OUT = Join-Path $PSScriptRoot 'outputs'
$env:PYTHONUTF8 = '1'
$PY = 'D:\Compiler\Anaconda\APP\python.exe'

function Run-Step($name, [scriptblock]$body) {
    Write-Host "`n===== $name ====="
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'   # 避免外部命令 stderr 被误判为终止错误
    try { & $body } finally { $ErrorActionPreference = $old }
    if ($LASTEXITCODE -ne 0) { Write-Host "!! $name failed (exit $LASTEXITCODE)"; exit 1 }
}

# 前置产物检查
$need = @('init_full_s42.pth','best_full_s42.pth','best_shape_s42.pth',
          'fit_pair_summary.json','val_report_s42.json','perm_control.json')
foreach ($f in $need) {
    if (-not (Test-Path (Join-Path $env:SHAPE_OUT $f))) {
        Write-Host "!! MISSING prerequisite: $f —— 请先跑 run_all.ps1"; exit 1
    }
}

# 主实验产物哈希快照：归因链绝不能覆盖这些文件
$protected = @('init_full_s42.pth','best_full_s42.pth','best_shape_s42.pth',
               'fit_pair_summary.json','perm_control.json','val_report_s42.json')
$before = @{}
foreach ($f in $protected) {
    $before[$f] = (Get-FileHash -Algorithm SHA256 (Join-Path $env:SHAPE_OUT $f)).Hash
}

if (-not $SkipBias) {
    Run-Step 'export-val-logits (full, 零训练)' { & $PY main.py export-val-logits --seed 42 --weather dense_fog --device $Device }
    Run-Step 'bias-check (校准/评价帧严格分离)' { & $PY main.py bias-check --seed 42 --weather dense_fog --device $Device }
} else {
    # 续跑模式：确认 bias_check.json 已存在且有效
    if (-not (Test-Path (Join-Path $env:SHAPE_OUT 'bias_check.json'))) {
        Write-Host "!! -SkipBias 需要已有 bias_check.json"; exit 1
    }
    Write-Host '[SkipBias] 跳过导出/偏置检验，复用已有 bias_check.json'
}
if (-not $SkipAblation) {
    Run-Step 'fit-ablation (full_pair + shape_ce, seed42)' { & $PY main.py fit-ablation --seed 42 --weather dense_fog --batch 8 --epochs $Epochs --device $Device }
}
Run-Step 'signal-summary (情况A/B/C/INCONCLUSIVE判读)' { & $PY main.py signal-summary }

# 校验主实验产物未被覆盖
$overwritten = @()
foreach ($f in $protected) {
    $p = Join-Path $env:SHAPE_OUT $f
    if (-not (Test-Path $p)) { $overwritten += "$f (deleted)"; continue }
    $after = (Get-FileHash -Algorithm SHA256 $p).Hash
    if ($after -ne $before[$f]) { $overwritten += $f }
}
if ($overwritten.Count -gt 0) {
    Write-Host "!! 主实验产物被覆盖: $($overwritten -join ', ')"; exit 1
}
Write-Host "主实验产物未被覆盖 (校验 $($protected.Count) 个文件哈希一致)"

Write-Host "`n===== ATTRIBUTION DONE ====="
Write-Host ('outputs -> ' + $env:SHAPE_OUT)
