# 一条命令跑完方向二十七至三十一
#
# 用法（在 PowerShell 里）：
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass; & "E:\大三\论文\Scratch_Experiment\03_code（2）\s64_s68_directions\run_all.ps1"
#
# 常用开关：
#   -Only 27,29        只跑指定方向
#   -SkipModel         跳过需要 GPU/torch 的阶段（只跑纯 NumPy 部分）
#   -Quick             冒烟：配额压到最小，几分钟跑完全链路（数字不可入稿）
#
param(
    [string[]]$Only = @(),
    [switch]$SkipModel,
    [switch]$Quick
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
chcp 65001 | Out-Null
$env:PYTHONUTF8 = '1'

$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$LogDir = Join-Path $Here 'logs'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$RunLog = Join-Path $LogDir "run_$Stamp.log"

function Say($msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $msg
    Write-Host $line
    Add-Content -Path $RunLog -Value $line -Encoding UTF8
}

function Want($id) {
    if ($Only.Count -eq 0) { return $true }
    return ($Only -contains $id)
}

# ---- Python 解析：优先用装好 torch 的 3.13 解释器 ----
$Candidates = @()
if ($env:EXP_PYTHON) { $Candidates += $env:EXP_PYTHON }
$Candidates += 'D:\Compiler\Anaconda\APP\python.exe'
$cmd = Get-Command python -ErrorAction SilentlyContinue
if ($cmd) { $Candidates += $cmd.Source }
$Python = $null
foreach ($c in $Candidates) {
    if (-not $c) { continue }
    if (-not (Test-Path $c)) { continue }
    $v = & $c -c "import sys;print(sys.version_info[:2])" 2>$null
    if ($LASTEXITCODE -ne 0) { continue }
    $hasTorch = & $c -c "import importlib.util;print(1 if importlib.util.find_spec('torch') else 0)" 2>$null
    if ("$v".Trim() -eq '(3, 13)' -and "$hasTorch".Trim() -eq '1') { $Python = $c; break }
    if (-not $Python) { $Python = $c }
}
if (-not $Python) { throw '找不到可用的 Python；请设置 $env:EXP_PYTHON 指向 3.13 + torch 的解释器' }

Say "Python : $Python"
Say "工作目录: $Here"
Say "开关    : Only=[$($Only -join ',')] SkipModel=$SkipModel Quick=$Quick"

# ---- 预检：实验根目录 ----
Push-Location $Here
try {
    $root = & $Python -c "import common;print(common.exp_root())"
    if ($LASTEXITCODE -ne 0) { throw 'common.exp_root() 失败：找不到 02_processed/splits' }
    $env:EXP_ROOT = "$root".Trim()
} finally {
    Pop-Location
}
Say "EXP_ROOT: $env:EXP_ROOT"

# ---- 阶段表（每次运行按 -Quick 计算参数，避免空数组传参歧义）----
$StepDefs = @(
    @{ Id = '27'; Name = '阶段1 空洞单元表';        Script = 's64a_void_cells.py';        Args = $(if ($Quick) { @('--quick') } else { @() }); Torch = $false },
    @{ Id = '27'; Name = '阶段2 分类头训练';        Script = 's64b_void_train.py';        Args = @(); Torch = $true },
    @{ Id = '27'; Name = '阶段3 金标评估';          Script = 's64c_void_eval.py';         Args = @(); Torch = $false },
    @{ Id = '28'; Name = '阶段0 WADS 标签审计';     Script = 's65a_wads_label_audit.py';  Args = $(if ($Quick) { @('--quick') } else { @() }); Torch = $false },
    @{ Id = '28'; Name = '阶段2 LOSO 训练';         Script = 's65b_snowcover_train.py';   Args = $(if ($Quick) { @('--folds', '11,12', '--seeds', '42') } else { @() }); Torch = $true },
    @{ Id = '28'; Name = '阶段3 LOSO 评估';         Script = 's65c_snowcover_eval.py';    Args = @(); Torch = $false },
    @{ Id = '28'; Name = '阶段4 STF 描述性迁移';    Script = 's65d_snowcover_transfer.py'; Args = $(if ($Quick) { @('--frames', '12') } else { @() }); Torch = $true },
    @{ Id = '29'; Name = '阶段0/1 标签与特征';      Script = 's66a_seqfp_build.py';       Args = @(); Torch = $true },
    @{ Id = '29'; Name = '阶段2 LOSO 训练';         Script = 's66b_seqfp_train.py';       Args = @(); Torch = $true },
    @{ Id = '29'; Name = '阶段3 判决';              Script = 's66c_seqfp_eval.py';        Args = @(); Torch = $false },
    @{ Id = '30'; Name = '阶段1 可信度头训练';      Script = 's67a_reliability_train.py'; Args = @(); Torch = $true },
    @{ Id = '30'; Name = '阶段2 加权 ICP 主评估';   Script = 's67b_weighted_icp_eval.py'; Args = $(if ($Quick) { @('--pairs', '4', '--seeds', '42') } else { @() }); Torch = $true },
    @{ Id = '30'; Name = '阶段3 STF 一致性';        Script = 's67c_stf_consistency.py';   Args = $(if ($Quick) { @('--pairs', '3') } else { @() }); Torch = $true },
    @{ Id = '31'; Name = '阶段0 雾合成复核';        Script = 's68a_fogsim_audit.py';      Args = $(if ($Quick) { @('--frames', '5') } else { @() }); Torch = $false },
    @{ Id = '31'; Name = '阶段1/2 Δr 回归与评估';   Script = 's68b_rangecorr_train.py';   Args = $(if ($Quick) { @('--frames', '60', '--seeds', '42') } else { @() }); Torch = $true },
    @{ Id = '31'; Name = '阶段3 STF 代理验证';      Script = 's68c_stf_proxy.py';         Args = $(if ($Quick) { @('--frames', '6') } else { @() }); Torch = $true }
)

Say '==== 0. 单元测试（不通过就不训练）===='
Push-Location $Here
try {
    & $Python 'tests\test_d27_d31.py' 2>&1 | ForEach-Object { Write-Host $_; Add-Content -Path $RunLog -Value $_ -Encoding UTF8 }
    if ($LASTEXITCODE -ne 0) { throw '单元测试未通过，按口径不得继续' }
} finally {
    Pop-Location
}

$Failed = @()
$DeadDirs = @{}
$T0 = Get-Date
foreach ($s in $StepDefs) {
    if (-not (Want $s.Id)) { continue }
    if ($DeadDirs.ContainsKey($s.Id)) { Say "跳过（该方向前序阶段已失败）：$($s.Name)"; continue }
    if ($SkipModel -and $s.Torch) {
        Say "跳过（-SkipModel）：$($s.Name)"
        # 下游非 Torch 阶段依赖被跳过的训练产物，标记该方向死亡避免无前置产物空跑
        $DeadDirs[$s.Id] = $true
        continue
    }
    Say "==== [$($s.Id)] $($s.Name) :: $($s.Script) ===="
    Push-Location $Here
    try {
        $argv = @($s.Script) + @($s.Args)
        & $Python @argv 2>&1 | ForEach-Object { Write-Host $_; Add-Content -Path $RunLog -Value $_ -Encoding UTF8 }
        if ($LASTEXITCODE -ne 0) { throw "退出码 $LASTEXITCODE" }
    } catch {
        $msg = "失败 [$($s.Id)] $($s.Name): $($_.Exception.Message)"
        Say $msg
        $Failed += $msg
        $DeadDirs[$s.Id] = $true
        Say '该方向后续阶段中断（预注册不允许失败后挑数据重跑）'
    } finally {
        Pop-Location
    }
}

# ---- 判决汇总 ----
Say '==== 判决汇总 ===='
$DecisionFiles = @(
    @{ D = '27'; P = 'outputs\d27\decision.json' },
    @{ D = '28'; P = 'outputs\d28\decision.json' },
    @{ D = '28'; P = 'outputs\d28\eval.json' },
    @{ D = '28'; P = 'outputs\d28\transfer_stf.json' },
    @{ D = '29'; P = 'outputs\d29\decision.json' },
    @{ D = '30'; P = 'outputs\d30\decision.json' },
    @{ D = '31'; P = 'outputs\d31\decision_stage0.json' },
    @{ D = '31'; P = 'outputs\d31\decision_stage2.json' },
    @{ D = '31'; P = 'outputs\d31\decision_stage3.json' }
)
foreach ($d in $DecisionFiles) {
    $p = Join-Path $Here $d.P
    if (-not (Test-Path $p)) { continue }
    try {
        $j = Get-Content $p -Raw -Encoding UTF8 | ConvertFrom-Json
        $st = if ($j.status) { $j.status } elseif ($j.stage) { $j.stage } else { '?' }
        Say ("方向 {0} :: {1} :: {2}" -f $d.D, $st, $d.P)
    } catch {
        Say ("方向 {0} :: 解析失败 :: {1}" -f $d.D, $d.P)
    }
}

$Elapsed = (Get-Date) - $T0
Say ("总耗时 {0:hh\:mm\:ss}" -f $Elapsed)
Say "日志: $RunLog"
if ($Failed.Count -gt 0) {
    Say "有 $($Failed.Count) 个阶段失败："
    $Failed | ForEach-Object { Say "  - $_" }
    exit 1
}
Say '全部阶段完成（判定见上面各方向的 decision.json / decision.md）'
exit 0
