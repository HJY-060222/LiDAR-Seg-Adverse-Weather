# run_full_gate2.ps1 - 新口径(gate2) 阶段2->3->4 一键：训练 -> 评估 -> 封箱
# 断点续跑：中断后重跑本脚本，s27/s23/s17 按 .progress_*.json 继续；s08 评估默认跳过已评。
# 只控制执行顺序，不改训练数学（batch/lr/epochs 已按 configs/train.yaml 冻结）。

$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
$PY = "D:\Compiler\Anaconda\APP\python.exe"
$logDir = Join-Path (Split-Path $PSScriptRoot) "05_results\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir "full_gate2_run.log"

function Log($msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $msg
    Write-Host $line
    Add-Content -Path $log -Value $line
}

$failed = @()

Log "===== 阶段2 START: 核心矩阵 ====="
Log "---- s27 核心矩阵 ----"
& $PY s27_gate2_queue.py --all *>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -ne 0) { Log "FAIL s27 exit=$LASTEXITCODE"; $failed += "s27" }
Log "---- s23 SALSA ----"
& $PY s23_train_method_baseline.py --all *>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -ne 0) { Log "FAIL s23 exit=$LASTEXITCODE"; $failed += "s23" }
Log "---- s17 CAP10x ----"
& $PY s17_train_heavy_baseline.py --all *>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -ne 0) { Log "FAIL s17 exit=$LASTEXITCODE"; $failed += "s17" }

Log "===== 阶段3 START: 评估 ====="
$steps3 = @("s33_eval_gate2.py", "s16_calibration.py", "s20_selective_prediction.py",
            "s28_export_assets.py", "s29_uncertainty_compare.py",
            "s31_correctability.py", "s22_sensors_figures.py")
foreach ($s in $steps3) {
    Log ("---- " + $s + " ----")
    & $PY $s *>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) { Log ("FAIL " + $s + " exit=" + $LASTEXITCODE); $failed += $s }
}

Log "===== 阶段4 START: 封箱 ====="
& $PY s32_freeze_results.py --exps B1,B2c,O1,A8,B5,B3,M01,A1,A2,A3,SALSA,HEAVY *>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -ne 0) { Log "FAIL s32 exit=$LASTEXITCODE"; $failed += "s32" }

if ($failed.Count -gt 0) {
    Log ("===== 完成，但有失败: " + ($failed -join ", "))
    exit 1
} else {
    Log "===== 阶段2-4 全部完成 ====="
}
