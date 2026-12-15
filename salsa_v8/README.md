# 空间证据诊断 ｜ 宿主机 Agent 执行入口

分支 experiment/v8-evidence-audit。先读 [立项审查与假设](REVIEW.md)。本次叫 V8 先导，**不训练新算法**。保持 V2b、V6.2 Point、原投影与划分冻结。只读取四天气 val 样本。训练 ID 仅用于划分检查。禁用 test，不运行旧版训练、旧版 full 或参数搜索。

## 预期产物与回传验收

先读 [逐项回传清单、字段与判读](RETURN.md)。只交一份原始 ZIP 加人工回执，允许阴性与缺支持结果。脚本默认在代码根目录 backed_results/v8_probe_yyyyMMdd_HHmmss，-OutputDir 接受无扩展名目录前缀。命令示例将结果放回原宿主工程。ZIP 与工作目录同级。

~~~text
v8_probe_时间戳.zip    共 9 件
  manifest.json       环境、权重与数据哈希
  summary.json        E1 至 E4 的指标、区间、覆盖和 clean 复核
  sha256.json         其余八件的 SHA-256
  s42/frames.npz      250 帧，基础 CM [帧,预测,真值]、分层和覆盖
  s42/events.csv      配对中心、预测、间隔、匹配条件
  s123/frames.npz
  s123/events.csv
  s2024/frames.npz
  s2024/events.csv
~~~

工作目录各 s*/complete.json 只用于续跑，不进 ZIP。E2 主量是树干与最强对手的分数间隔变化，单位 logit。E1、E3 与 E4 正确率或误报率差用比例，乘 100 为百分点。分母、面板差异、回执模板和失败分支均见 RETURN.md。PASS_V8_AUDIT 只表示文件验证通过，不能解释为假设成立。

## 1　准备

在新目录检出该分支，或把离线包解压到全新目录。不要覆盖旧宿主机的 03_code（2），无需安装 Git LFS。已有对应代码包就跳过克隆，进入解压后能看到 salsa_v8、salsa_v7、salsa_v6、salsa_v2、backed_results 的目录。不要复制单个 py 到旧目录运行。

~~~powershell
git clone --single-branch --branch experiment/v8-evidence-audit https://github.com/HJY-060222/LiDAR-Seg-Adverse-Weather.git LiDAR_V8_audit
if ($LASTEXITCODE -ne 0) { throw 'Clone failed' }
Set-Location -LiteralPath ./LiDAR_V8_audit
git rev-parse HEAD
git status --short
~~~

沿用 V7.1 同一 Python 和 GPU 环境。两份旧 ZIP 随分支与离线包提供。第一份是原始 17 件 ZIP，第二份是 5 JSON 小包。不要用 326 MB full 包替代。

~~~powershell
$ErrorActionPreference = 'Stop'
$exp = 'E:/大三/论文/Scratch_Experiment'
$hostRepo = Join-Path $exp '03_code（2）'
$py = 'D:/Compiler/Anaconda/APP/python.exe'
$raw = Join-Path $exp '01_data/SemanticSTF'
$weights = Join-Path $hostRepo 'salsa_v2/outputs'
$old = Join-Path (Get-Location).Path 'backed_results/salsa_v62_20261214_211236.zip'
$core = Join-Path (Get-Location).Path 'backed_results/v7_20261215_124715_core5json.zip'
$out = Join-Path $hostRepo ('backed_results/v8_probe_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
foreach ($p in @($py,$hostRepo,$weights,$raw,$old,$core,'./salsa_v8/run_v8.ps1','./salsa_v7/experiment.py','./salsa_v6/evidence.py','./salsa_v2/data.py')) {
    if (!(Test-Path -LiteralPath $p)) { throw "Missing $p" }
}
foreach ($s in @(42,123,2024)) {
    $w = Join-Path $weights "v2b_seed$s/best_full_lovasz_v2b_s$s.pth"
    if (!(Test-Path -LiteralPath $w)) { throw "Missing $w" }
}
foreach ($weather in @('dense_fog','light_fog','rain','snow')) {
    foreach ($p in @((Join-Path $exp "02_processed/splits/${weather}_split.json"),(Join-Path $exp "02_processed/rangeview/$weather"),(Join-Path $raw "$weather/velodyne"))) {
        if (!(Test-Path -LiteralPath $p)) { throw "Missing $p" }
    }
}
& $py -B -c "import torch,numpy; print(torch.__version__,numpy.__version__,torch.cuda.get_device_name())"
if ($LASTEXITCODE -ne 0) { throw 'CUDA environment required' }
Write-Host "Keep this output path for resume: $out"
~~~

## 2　一次启动

在同一窗口执行。单测会模拟打包，仅 REAL VAL ONLY 之后属于正式运行。不要跳过单测。脚本不依赖通用名称 main 的导入。若用标准交付包，两个参考 ZIP 应存在，参考测试不应跳过。

~~~powershell
$params = @{ExpRoot=$exp; Python=$py; RawRoot=$raw; WeightsRoot=$weights; OriginalZip=$old; CoreZip=$core; OutputDir=$out}
& ./salsa_v8/run_v8.ps1 @params
if (!(Test-Path -LiteralPath "$out.zip")) { throw 'Missing completed ZIP' }
Get-FileHash -LiteralPath "$out.zip" -Algorithm SHA256
~~~

每颗种子 250 帧，浓雾 78、轻雾 78、雨 16、雪 78。正式运行需执行最多 84,753 次单帧前向（750 次原图、3 次空操作、每帧最多 112 次干预）。这是研究开销，不是部署时延。不要并发开多个任务。每 10 帧打印一次进度，每种子完成后验证浓雾原始矩阵和四天气 V7.1 中的 V2b、Point 基准数据。首次完整运行应有三次 REPLAY_OK，最终出现 PASS_V8_AUDIT。按 [回传模板](RETURN.md) 交原包与文字即可停止。

## 3　异常与恢复

- 自检失败、投影缺 point_idx、hash 不符、原始距离与 XYZ 不匹配、重建票不一致或基准回放失败时停止。保留首个完整 traceback，绝不放宽哈希、改阈值、改种子或另取数据替换。
- 中断后先保留原工作目录。重建相同环境和第一节变量，再把 $out 设回原先无扩展名的绝对路径，重跑第二节。脚本会按 manifest 及每个 complete.json 检查已完成种子，未完成种子从头运行。已有 ZIP 时只会自检及验包。源码、路径或数据变更时另选新输出目录，保留旧目录。
- 匹配稀少、E2 主量为负或 null 都属于有效回传。不可扩大容差或追加天气后覆盖。

## 4　实际测量

1. E1 在同一帧内，真实植被中心按距离 [0,15)、[15,35)、[35,+∞) 米，原始最大概率以 0.6/0.9 为界，是否为四邻域真值边界，同柱异层真实植被邻居数以 3/8 为界分层。对比中心被错判树干与中心正确时，邻居也被判树干的比例。两组都存在才入统计。
2. E2 在原判植被、Point 改判树干的可编辑位置，按帧 ID 固定随机次序最多尝试 128 个，取至多 32 个配对。两个干预各单独把一个像素的距离和强度同时置零。第一种遮挡中心。第二种在以中心为中心的 9×9 区域内选不同柱、原判植被、距离差不超过 max(1 m,10% 中心距离) 的回波，让其到全部供票邻居的像素距离与原中心尽量接近，平均绝对差 ≤1.5 像素。保持原中心 logits、d1、几何、候选、投票集合不变，只更新供票者的四类概率。计算 D = |原间隔−中心遮挡间隔| − |原间隔−对照遮挡间隔|。主量是误伤组 D 均值减纠正组 D 均值。另在同序列、距离、边界、置信度和原始异层支持数分层后复核。
3. E3/E4 使用另一批中心。对 V2b 预测植被、整帧允许树干且有跨高度支持的回波独立采样，不按 Point 改判结果选。每帧最多尝试 128 个，保留最多 24 个。随机决定先看上方或下方，要求同一侧至少 4 个回波。从至多 12 个随机候选中寻找紧邻对（像素距离 ≤√2）和分散对（≥3），两组到中心的平均三维距离差 ≤0.4 m、平均最大预测概率差 ≤0.1。随机取一个可行组合，允许共享一个回波。E3 仅替换这一侧的语义均值，其余条件相同。像素间距按网络实际平面计算，不跨图像接缝。
4. E4 使用 E3 同一中心，从输入中去掉紧邻的两个供票回波或同侧均匀随机的两个回波，随机组允许偶然抽中同一对。重新计算其余供票者语义，保留原始几何和原中心通路。比较残差读出对两种缺失的敏感性。输入置零会改变局部观测，不能直接当作真实天气变化。

E2 的“误伤”指真实植被，“纠正”指真实树干。真值在计划和干预之后才用于评分。E3/E4 仅是候选位置的局部诊断，没有对完整图应用新算法。不因局部分数升高就声称超越 SALSA。下一步判据见 REVIEW.md。
