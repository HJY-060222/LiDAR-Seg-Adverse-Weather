# run_gate2.ps1 - 阶段2 一键跑完：s27 核心矩阵(48) -> s23 SALSA(3) -> s17 CAP10x(3)
# 断点续跑：中断后重跑本脚本，各脚本按 .progress_*.json 自动从下一个未完成 job 继续。
# 只控制执行顺序，不改任何训练数学（batch/lr/epochs 已冻结）。

$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = '1'
$PY  = "D:\Compiler\Anaconda\APP\python.exe"
$logDir = Join-Path (Split-Path $PSScriptRoot) "05_results\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir "gate2_run.log"

function Log($msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $msg
    Write-Host $line
    Add-Content -Path $log -Value $line
}

Log "===== 阶段2 START（s27 -> s23 -> s17，断点续跑）====="

$failed = 0

Log "==== START s27 核心矩阵 48 job ===="
& $PY s27_gate2_queue.py --all *>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -ne 0) { Log "!!!! FAIL s27 exit=$LASTEXITCODE（重跑本脚本会从断点续）"; $failed++ } else { Log "---- DONE s27" }

Log "==== START s23 SALSA 3 种子 ===="
& $PY s23_train_method_baseline.py --all *>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -ne 0) { Log "!!!! FAIL s23 exit=$LASTEXITCODE"; $failed++ } else { Log "---- DONE s23" }

Log "==== START s17 CAP10x 3 种子 ===="
& $PY s17_train_heavy_baseline.py --all *>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -ne 0) { Log "!!!! FAIL s17 exit=$LASTEXITCODE"; $failed++ } else { Log "---- DONE s17" }

if ($failed -gt 0) {
    Log "===== 阶段2 结束，有 $failed 个阶段未完成（重跑本脚本从断点续）====="
    exit 1
} else {
    Log "===== 阶段2 全部完成 ====="
}
