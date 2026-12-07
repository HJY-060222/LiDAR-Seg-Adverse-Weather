# SALSA-shape 一键脚本：smoke -> parity -> audit -> fit --pair -> val-report
# 输入根 EXP_ROOT / STF_RAW_ROOT 只读；所有输出写 SHAPE_OUT（新版独立目录）。
param(
    [string]$ExpRoot = 'E:\大三\论文\Scratch_Experiment',
    [string]$StfRawRoot = 'E:\大三\论文\Scratch_Experiment\01_data\SemanticSTF',
    [string]$LegacyCode = 'E:\大三\论文\Scratch_Experiment\03_code',
    [string]$Device = 'cuda',
    [int]$Epochs = 50,
    [switch]$SkipFit  # 只跑 smoke/parity/audit/测试，不启动 50 轮训练
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:EXP_ROOT = $ExpRoot
$env:STF_RAW_ROOT = $StfRawRoot
$env:SHAPE_OUT = Join-Path $PSScriptRoot 'outputs'
$env:PYTHONUTF8 = '1'
New-Item -ItemType Directory -Force $env:SHAPE_OUT | Out-Null
$PY = 'D:\Compiler\Anaconda\APP\python.exe'

function Run-Step($name, [scriptblock]$body) {
    Write-Host "`n===== $name ====="
    # 外部命令（unittest 等）会把进度写 stderr；ErrorActionPreference=Stop 会误判为终止错误。
    # 执行期间临时降为 Continue，成败只以 $LASTEXITCODE 判定。
    $oldPref = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try { & $body } finally { $ErrorActionPreference = $oldPref }
    if ($LASTEXITCODE -ne 0) { Write-Host "!! $name failed (exit $LASTEXITCODE)"; exit 1 }
}

Run-Step 'unit tests' { & $PY -m unittest discover -s tests -v }
Run-Step 'smoke' { & $PY main.py smoke --device $Device }
Run-Step 'parity' { & $PY main.py parity --legacy-code $LegacyCode --seed 42 --weather dense_fog --device $Device }
Run-Step 'audit' { & $PY main.py audit --seed 42 --weather dense_fog --device $Device }
if ($Device -eq 'cuda') {
    Run-Step 'bench-1epoch (开训前硬门：耗时与峰值显存)' { & $PY main.py bench-1epoch --seed 42 --weather dense_fog --batch 8 --device cuda }
    $benchPath = Join-Path $env:SHAPE_OUT 'bench_1epoch.json'
    if (Test-Path $benchPath) {
        $b = [System.IO.File]::ReadAllText($benchPath, [System.Text.Encoding]::UTF8) | ConvertFrom-Json
        Write-Host ("1-epoch 外推50轮 = " + $b.projected_50_epochs_hours + " h; 峰值reserved = " + $b.peak_reserved_MiB + " MiB")
        if (-not $b.gate.within_5h -or -not $b.gate.within_vram) {
            Write-Host '!! 开训前门未过：耗时>5h 或显存逼近8188MiB。请改用静态预缓存或 SHAPE_CHUNK=2048，或手动确认后重跑。'
            exit 1
        }
    }
}
if (-not $SkipFit) {
    Run-Step 'fit --pair (seed 42)' { & $PY main.py fit --pair --seed 42 --weather dense_fog --batch 8 --epochs $Epochs --device $Device }
    Run-Step 'val-report' { & $PY main.py val-report --seed 42 --weather dense_fog --device $Device }
    Run-Step 'perm-control (冻结几何负对照)' { & $PY main.py perm-control --seed 42 --weather dense_fog --device $Device }
} else {
    Write-Host "`n[SkipFit] 跳过 50 轮训练；fit/val-report 需另行运行。"
}
Run-Step 'manifest' { & $PY main.py manifest }
Write-Host "`n===== ALL STEPS DONE ====="
Write-Host ('outputs -> ' + $env:SHAPE_OUT)
