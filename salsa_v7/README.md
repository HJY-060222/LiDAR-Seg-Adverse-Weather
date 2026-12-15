# V7.1 ｜ 天气与空间语义关系的四天气先导

宿主机 Agent 入口。分支 experiment/v7-weather-relations，继承 V6 的原始双包提交 1dd5a98。先看 [原创性审查和研究判据](NOVELTY.md)，再依本页操作。禁止运行 test、重划分、重训 V2b / Point、修改阈值或选择最优分支替换主比较。无需跑旧版训练脚本。

**修订说明**　[关联模型反例与原创性边界](ASSOCIATION_REVIEW.md)。V7.0（4e23847）可能把两侧类别组成同时变化误认为天气改变了空间关联。V7.1 先拟合共同条件关联。新运行请使用独立输出目录，不要覆盖 V7.0。若已经拿到旧 ZIP，不必重训，先按第 1 节中的旧包说明用 CPU 复核。

## 预期产物与回传验收

[逐文件字段、单位、数量、独立验包和回执](RETURN.md) 是本操作指南的一部分。**有数据和 CUDA 时直接运行 full，一次完成全部实验。** observe 是缺少权重或 GPU 时的独立科学观测阶段。不能把 observe 当作分割结果。完整包阴性也要交。

默认位于本代码根目录 backed_results/v7_yyyyMMdd_HHmmss，-OutputDir 指定无扩展名的工作目录，ZIP 在同一级。下面命令明确写到原工程 backed_results 下。每个 ZIP 另含 sha256.json，工作目录 progress.json 仅供续跑。

~~~text
v7_a/
  manifest.json        协议、环境、数据及代码指纹
  observations.npz     1,576 帧占用、可见性与 19×19 邻接表
  tables.npz           逐序列训练表、传感器权重、验证损失
  transitions.csv      四个中心类别的 5,472 条长表数据
  relations.json       异层关系变化及负对照，单位 nat
  progress.json        中间进度
  s42.npz              full，250 帧 × 13 臂的 CM 与候选分数
  s123.npz             full
  s2024.npz            full
  segmentation.json    full，固定工作点精度与区间
  equal_recall.json    full，匹配树干召回后的植被误报
v7_a_full.zip          正式必交 11 件，另附文字回执
v7_a_observe.zip       仅运行 observe 才有，6 件
~~~

已有旧版结果时，额外交付原始 ZIP 和同目录下的 v71_compare_时间戳.json。后者只重算空间关系，字段及失败处理见 [回传清单](RETURN.md)。V7.1 的新分割分数必须由本版 full 前向产生，两版不能拼表。

CM 为 [帧,预测,真值]，误报是有效像素总量。F 和 global 为 0…1，差值乘 100 得百分点。先导仅限四天气 train / val。dense_fog 403/78，light_fog 397/78，rain 66/16，snow 460/78。验证样本的语义标签只做观测统计与评价。

## 1　准备位置

取新分支的完整代码，或把离线包解压至全新目录。保留老工程及权重。打开 PowerShell，当前目录必须能看到 salsa_v7、salsa_v6、salsa_v2 和 backed_results。Git 用户使用全新克隆时可执行下段，已有完整代码或离线包则跳过。

~~~powershell
git clone --branch experiment/v7-weather-relations --single-branch https://github.com/HJY-060222/LiDAR-Seg-Adverse-Weather.git LiDAR_V7
if ($LASTEXITCODE -ne 0) { throw 'Clone failed' }
Set-Location -LiteralPath ./LiDAR_V7
git rev-parse HEAD
git status --short
~~~

### 仅在已有 V7.0 结果时先做 CPU 对比

在新版代码根目录执行。$archive 改为实际旧版 full 或 observe ZIP 的绝对路径，不能使用 V6.2 的 ZIP，也不能使用离线代码 ZIP。先保护旧输出，尚在运行的 V7.0 无需中断。如果只有 ZIP 而无数据，回传这份对比和旧包即可，无需运行其余步骤。若已有原始数据，仍按下文另开目录运行 V7.1 full。没有旧包则跳过此段。

~~~powershell
$py = 'D:/Compiler/Anaconda/APP/python.exe'
$archive = 'E:/大三/论文/Scratch_Experiment/03_code（2）/backed_results/替换为旧版原始结果.zip'
$compare = Join-Path (Split-Path -Parent $archive) ('v71_compare_' + (Get-Date -Format 'yyyyMMdd_HHmmss') + '.json')
$env:OPENBLAS_NUM_THREADS='2'
$env:OMP_NUM_THREADS='2'
& $py -B ./salsa_v7/main.py compare $archive --output $compare
if ($LASTEXITCODE -ne 0) { throw 'Archive comparison failed' }
Get-FileHash -Algorithm SHA256 -LiteralPath $archive,$compare
~~~

### 全新 V7.1 运行准备

使用 V6.2 原 Anaconda 环境，不需要新训练框架。原 ZIP 必须与提交中的字节一致，优先使用代码自带的原件。$exp 下有 02_processed/splits 与 02_processed/rangeview，各天气 NPZ 需含 range、intensity、mask、label、point_idx。$raw 下有各天气的 velodyne，原始 bin 为 float32 Nx5。不要误用缺 point_idx 的历史投影。$weights 直接包含 v2b_seed42、v2b_seed123、v2b_seed2024。

~~~powershell
$ErrorActionPreference = 'Stop'
$exp = 'E:/大三/论文/Scratch_Experiment'
$py = 'D:/Compiler/Anaconda/APP/python.exe'
$hostRepo = Join-Path $exp '03_code（2）'
$raw = Join-Path $exp '01_data/SemanticSTF'
$weights = Join-Path $hostRepo 'salsa_v2/outputs'
$old = Join-Path (Get-Location).Path 'backed_results/salsa_v62_20261214_211236.zip'
$out = Join-Path $hostRepo ('backed_results/v7_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
foreach ($p in @($py,$hostRepo,$raw,'./salsa_v7/run_v7.ps1','./salsa_v6/evidence.py','./salsa_v2/data.py')) {
    if (!(Test-Path -LiteralPath $p)) { throw "Missing $p" }
}
foreach ($w in @('dense_fog','light_fog','rain','snow')) {
    foreach ($p in @((Join-Path $exp "02_processed/splits/${w}_split.json"),(Join-Path $exp "02_processed/rangeview/$w"),(Join-Path $raw "$w/velodyne"))) {
        if (!(Test-Path -LiteralPath $p)) { throw "Missing $p" }
    }
}
& $py -B -c "import numpy,torch; print(numpy.__version__,torch.__version__,torch.cuda.is_available())"
if ($LASTEXITCODE -ne 0) { throw 'Check Python' }
Write-Host "SAVE THIS OUTPUT PATH $out"
~~~

## 2　有 4070 和三份权重时直接执行

同一窗口粘贴。程序先跑合成测试。只有 REAL FOUR-WEATHER TRAIN AND VALIDATION ONLY 后的输出属于实际实验。full 从头运行时会先算观测部分。三个种子各只前向 250 帧，13 臂共用前向，无梯度训练。数据校验和统计在 CPU 上执行。

~~~powershell
foreach ($s in @(42,123,2024)) {
    $file = Join-Path $weights "v2b_seed$s/best_full_lovasz_v2b_s$s.pth"
    if (!(Test-Path -LiteralPath $file)) { throw "Missing $file" }
}
if (!(Test-Path -LiteralPath $old)) { throw "Missing $old" }
& ./salsa_v7/run_v7.ps1 -Stage full -ExpRoot $exp -RawRoot $raw -Python $py -WeightsRoot $weights -OriginalZip $old -OutputDir $out
if (!(Test-Path -LiteralPath "${out}_full.zip")) { throw 'No completed full archive' }
& $py -B ./salsa_v7/main.py verify "${out}_full.zip" --original $old
if ($LASTEXITCODE -ne 0) { throw 'Verification failed' }
Get-FileHash -LiteralPath "${out}_full.zip" -Algorithm SHA256
~~~

出现 PASS_V7_FULL 后，将完整 ZIP 与 [回执](RETURN.md) 一起交给项目负责人。到此停止。不要额外运行第三节。

## 3　仅在缺少权重或 CUDA 时执行

仍需 NumPy、PyTorch、全部四天气原始点云和已处理数据。沿用第一节的变量。此阶段只拟合与检验空间关系。

~~~powershell
& ./salsa_v7/run_v7.ps1 -Stage observe -ExpRoot $exp -RawRoot $raw -Python $py -OutputDir $out
if (!(Test-Path -LiteralPath "${out}_observe.zip")) { throw 'No completed observation archive' }
& $py -B ./salsa_v7/main.py verify "${out}_observe.zip"
if ($LASTEXITCODE -ne 0) { throw 'Verification failed' }
Get-FileHash -LiteralPath "${out}_observe.zip" -Algorithm SHA256
~~~

## 4　失败与恢复

- 某划分哈希不一致、缺 point_idx、原始点云与缓存距离不一致、原包或权重哈希不一致、Point 浓雾逐帧回放失败，停止并回传首个错误。四天气指纹来自历史机器清单。旧任务书的 rain 字符串多一个字符，不得照该文本修改程序。
- 断电或中断后先保留原工作目录。在同一机器、同一解释器和相同输入下，重新执行第一节变量，再把 $out 手动改成上次打印的目录绝对路径，重跑原命令。已完成步骤按 progress.json 验哈希后跳过。若同名 ZIP 已存在，只做 verify。换机或改变环境、输入、代码后选择新目录。进度文件和已生成 JSON 不可手改。
- 若观测完成而 CUDA 后续失败，可以在相同路径单独执行 observe 导出已有统计，连同失败现场回传。验包失败不得把工作目录手工压缩成 PASS 包。

## 5　算法和对照

取同一 0.35 m × 0.35 m 柱，在 0.40 m 高度带内排除自身，另取下方、上方两组。每个中心每种有标签支持的关系只投一票，按邻居类别比例分配。所有物理邻居参与支持统计，标签 0 和 20 不进入真值共现。按 0/15/35 m 分层。验证每个序列都从所有天气 train 去掉同前缀帧，拟合以下表。

- P 汇总四天气，每格加 0.5 平滑。M 使用天气、中心、邻居三维表，每单元加 0.125 票，同时匹配天气×中心、天气×邻居、中心×邻居三套二维边际。不同天气共享条件优势比，允许两侧频率同时改变。
- T 是各天气条件计数加 128 个 M 伪计数后逐行归一化。比较 M 与 T 在未参与拟合的验证帧上预测邻居类别的交叉熵。帧内置换期望表使用相同距离、方向的行列边际乘积除以总数，训练、验证两端均替换后重新拟合。
- 取 D=log(T/M)。在邻居维减去按 P 中四个中心条件分布的均值加权得到的行均值，再减去候选中心类维度的列均值。若 D 只是行和列偏置的和，此项归零。每帧使用占用率、距离及强度 10/50/90 分位数和近距比例，与训练集中天气原型按标准化平方距离计算 softmax 权重。主候选对各天气的交互矩阵加权，裁剪至 [−2,2]。
- 仅用 V2b 的非零类预测概率构造邻居分布，按有支持方向平均，与中心化矩阵相乘，乘 0.5 加回 Point 四类分数。保留原 Point 候选集合及可编辑位置。分割时不使用邻居真值。这里的权重是传感器特征相似度，不能解释为校准后的真实天气概率。

| 臂 | 作用 |
|---|---|
| v2b / point | 原模型与 V6.2 冻结基准 |
| blind | 主候选，推理时不用天气标签 |
| blind_prior / blind_marginal / blind_raw | 同传感器权重下只加中心类别先验、只加 log(M/P)、直接加 log(T/P) |
| uniform | 四个天气交互矩阵等权 |
| same_only / cross_only | 拆分 blind 的同层和异层残差，沿用同一总方向数分母，只分解新增部分 |
| weather / wrong | 已知天气或固定错误配对，浓雾与轻雾交换，雨雪交换 |
| prior / marginal | 已知天气下的中心先验、邻居边际项 |

不要把额外三天气标签带来的收益全部算成结构贡献。分割的关键对照是同样使用四天气训练数据的 blind_raw、blind_marginal、blind_prior、uniform。equal_recall 在验证集事后匹配点上诊断排序，不能将匹配阈值用于最终预测。
