# 交给宿主机 Agent ｜ V6.2 Point 补实验

任务是复查已完成的 V6.2，单独训练七组机制对照并测真实推理。只用 dense_fog train / val，禁止读取 test 样本或改划分。不要重跑 V2b、Point、V5、V6.1 或旧 run_v62.ps1。只使用 experiment/v6-column-evidence 分支的本次交付或对应离线包。不要覆盖旧工程。

## 预期产物与回传验收

先读 [详细回传清单](V62_RETURN.md)，该清单是本指南的一部分。交两份 ZIP 和一份文字回执。旧包默认在原工程 backed_results/salsa_v62_20261214_211236.zip，共 17 件。新包默认在运行代码根目录 backed_results/salsa_v62_followup_yyyyMMdd_HHmmss.zip，-OutputDir 可指定无扩展名目录，压缩包在同级。下方命令主动指定原工程的 backed_results，避免离线解压位置分散结果。

~~~text
旧 ZIP   manifest.json、three_seed_val_v62.json
         s42、s123、s2024 各有 result.json、comparison.csv、frames.npz、point.pth、complete.json
新 ZIP   manifest.json、audit.json、comparisons.json、bench.json、timing.npz、sha256.json
         s42、s123、s2024 各有 result.json、comparison.csv、frames.npz、heads.pth、complete.json
~~~

新包共 21 件。每种子 9 个模型、36 行逐类数据、78 张逐帧 CM/模型，七个独训小头各 12 轮。新旧 CM 轴都是 [帧,预测,真值]。F / global 均为 0 至 1 的 mIoU，差值乘 100 为百分点。测速四路径各 390 次，单位毫秒。详细字段、分母、哈希、验收命令、成功模板和失败条件见回传清单。任何阴性结果都需交付。只有失败才交 PARTIAL，不把部分结果改名为完成包。

## 一、准备

1. 首选离线 ZIP，解压至全新目录，进入能同时看到 salsa_v6、salsa_v2、references 的那一级打开 PowerShell。不要将新目录覆盖旧工程。若从 Git 获取，使用上述分支，进入仓库根，记录 git rev-parse HEAD 和 git status --short。远程仓库没有随附真实数据或模型。
2. 使用旧实验同一 Python、CUDA 与 RTX 4070。关闭其他 GPU 任务。检查下面变量是否与真实盘符相符。$exp 含 01_data 与 02_processed，$hostRepo 是保留原权重和 V6.2 结果的代码目录，名称使用全角括号。$py 指向 python.exe。$ref 必须是直接包含三份 val_cm_full_lovasz_v2b_s*.npz 的目录。离线包自带这三份。Git 模式下若原权重目录没有 CM，则将 $ref 改为旧回传包中的 03_逐帧CM 绝对路径。
3. -RawRoot 指向含 dense_fog/velodyne 的目录。-WeightsRoot 指向含 v2b_seed42、v2b_seed123、v2b_seed2024 的目录。-OriginalZip 指向原 17 件包。-OutputDir 不要加 .zip。禁止修改源码内哈希、学习率、阈值、种子或训练轮数。

~~~powershell
$ErrorActionPreference = 'Stop'
$py = 'D:/Compiler/Anaconda/APP/python.exe'
$exp = 'E:/大三/论文/Scratch_Experiment'
$hostRepo = Join-Path $exp '03_code（2）'
$raw = Join-Path $exp '01_data/SemanticSTF'
$weights = Join-Path $hostRepo 'salsa_v2/outputs'
$results = Join-Path $hostRepo 'backed_results'
$oldDir = Join-Path $results 'salsa_v62_20261214_211236'
$old = "$oldDir.zip"
$out = Join-Path $results ('salsa_v62_followup_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
$ref = if (Test-Path -LiteralPath './references') { (Resolve-Path './references').Path } else { $null }
foreach ($p in @($py,$weights,$raw,$results,'./salsa_v6/run_followup62.ps1','./salsa_v2/data.py',(Join-Path $exp '02_processed/splits/dense_fog_split.json'))) {
    if (!(Test-Path -LiteralPath $p)) { throw "Missing $p" }
}
foreach ($s in @(42,123,2024)) {
    $w = Join-Path $weights "v2b_seed$s/best_full_lovasz_v2b_s$s.pth"
    if (!(Test-Path -LiteralPath $w)) { throw "Missing $w" }
    if ($ref -and !(Test-Path -LiteralPath (Join-Path $ref "val_cm_full_lovasz_v2b_s$s.npz"))) { throw "Missing reference $s" }
}
Write-Host "Old=$old Output=$out"
& $py -B -c "import numpy,torch; print(numpy.__version__,torch.__version__,torch.version.cuda,torch.cuda.get_device_name())"
if ($LASTEXITCODE -ne 0) { throw 'Check the CUDA environment' }
~~~

## 二、先保住原件

若 ZIP 存在，直接验包。若 ZIP 不在但同名目录完整，下面代码只按白名单重封旧结果，不重新训练。若两者都缺，停止，回报搜索过的路径。旧包损坏时保留原件，不能静默替换。

~~~powershell
if (!(Test-Path -LiteralPath $old -PathType Leaf)) {
    if (!(Test-Path -LiteralPath $oldDir -PathType Container)) { throw 'Missing V6.2 originals' }
    & $py -B ./salsa_v6/followup62.py recover $oldDir
    if ($LASTEXITCODE -ne 0) { throw 'Recovery failed' }
}
& $py -B ./salsa_v6/check_v62_package.py $old
if ($LASTEXITCODE -ne 0) { throw 'Invalid original' }
Get-FileHash -LiteralPath $old -Algorithm SHA256
~~~

## 三、只运行这个入口

沿用上方同一窗口。记录打印的 Output 完整路径，方便恢复。不要并行启动两个脚本。

~~~powershell
$params = @{ExpRoot=$exp; Python=$py; OriginalZip=$old; WeightsRoot=$weights; RawRoot=$raw; OutputDir=$out}
if ($ref) { $params.ReferenceDir = $ref }
& ./salsa_v6/run_followup62.ps1 @params
if (!(Test-Path -LiteralPath "$out.zip")) { throw 'No completed ZIP' }
& $py -B ./salsa_v6/followup62.py verify "$out.zip" --original $old
if ($LASTEXITCODE -ne 0) { throw 'Pair verification failed' }
Get-FileHash -Algorithm SHA256 -LiteralPath $old,"$out.zip"
~~~

脚本先验旧包、检查 CUDA、跑合成单测。合成阶段出现的分数和 REPLAY_OK 不能填入回执。以 Real dense_fog train/val controls and benchmark 为真实运行起点。之后依次出现 AUDIT_OK、三次 REPLAY_OK 及每组 F、BENCH_START、PASS_FOLLOWUP_ARTIFACTS。验包后按[回传清单](V62_RETURN.md)交付并停止。不得按 F 高低换主方法、挑种子、再搜索参数或自行进入 test。

## 四、实际计算与判读

原包重算包括原始 split、源码哈希（允许 LF/CRLF）、三个基线权重、参考逐帧 CM、旧汇总及区间。每个种子开始前，原始 Point 头需复现旧 CM 和迁移张量。每个种子共用一次训练特征提取，之后独立拟合下表七个头，共 21 次小头训练。主干冻结，每个头 1,972 个参数、相同种子、AdamW、学习率 0.002、权重衰减 0.0001、batch 8、12 轮，同一可改集合和候选类别。无 val 早停。旧 Point 为已冻结的比较对象。

| 对照名 | 与 Point 的区别 |
|---|---|
| local | 16 维上下文全部置零，保留局部 d1 和残差 |
| mismatch | 同帧距离段及上下支持模式内错配整个上下文，训练和验证都错配，单例保留自身 |
| geometry | 保留两侧几何，置零两侧各四维语义 |
| height | 语义改成每个非空高度层等权 |
| inclusive | 各有支持的侧在算语义均值时加入查询点整层，空侧仍为空 |
| undirected | 同柱异层语义合并，复制给各有支持侧 |
| pillar | 同柱所有回波语义合并，复制给各有支持侧，仍保留方向几何 |

测速仅 seed 42。V2b 和 Point 交替先后，FP32 和主干 AMP FP16 分开。预加载内存 Nx5 浮点点云，上传、投影、前向、Point 所需运算、回射、CPU 标签与同步计时。row=63−ring，水平环绕，最近深度并列取最小原始索引，强度除 255，越界点输出 0。不计磁盘。每路径预热 50 次，78 帧重复 5 次。核对原始投影与缓存、各路径精度。p95 ≤30 ms 是工程目标，阳性与否不改变交付要求。[原创性与预设解释](V62_NOVELTY.md)列明分数如何判断。

## 五、异常与恢复

- 旧包校验或来源哈希失败，检查是否选错目录、文件是否被改、是否复用旧版脚本。禁止放宽检查。若只有旧摘要，不能继续。
- 中断后先保留一份当前目录。原路径、命令、环境和输入不变，重开窗口时重新设置变量，手动把 $out 改回原目录绝对路径，再执行第三节。程序核对 manifest 和 complete.json 后跳过完成种子，未完成种子从头运行，测速重新开始。已生成 ZIP 时仅验包。若有不匹配或缺件，保留现场，另选新目录。
- 遇到 OOM、非有限值、基线或 Point 回放不一致、无效帧、校验错误，立即停止并按失败模板报告。不能换 CPU 交正式结果。若只有速度慢或实时路径与缓存有差异，正常交完整包并明确标注。
