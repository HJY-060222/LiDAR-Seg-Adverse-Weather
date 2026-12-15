# V7.1 预期产物与回传验收

适用 experiment/v7-weather-relations。先读此页，再按 [README](README.md) 启动。正式交付是 full 包及文字回执。仅在缺权重、缺 CUDA 或先做观测时回传 observe 包。full 本身包含观测，不要求跑两遍。所有产物仅限四天气 train/val。

## 目录与数量

默认输出前缀为代码根目录 backed_results/v7_yyyyMMdd_HHmmss。用 -OutputDir 指定无扩展名的新目录作为前缀。下例前缀为 v7_a。程序自动创建目录，进度文件仅供本机恢复。不要在运行时拷贝临时文件。

~~~text
backed_results/
  v7_a/
    manifest.json
    observations.npz
    tables.npz
    transitions.csv
    relations.json
    progress.json              只在工作目录
    s42.npz                    full 增加以下五件
    s123.npz
    s2024.npz
    segmentation.json
    equal_recall.json
  v7_a_observe.zip             仅运行 observe 时生成，前五件加 sha256.json 共 6 件
  v7_a_full.zip                仅运行 full 时生成，前五件加五件 full 加 sha256.json 共 11 件
~~~

ZIP 根目录直接含文件，不套目录。完整包自带全部统计量，无须附原始点云、权重、训练缓存或旧包。回执另交，阴性、区间跨零、某天气退化和缺支持必须如实报告。文件完整不意味着算法有效。

## 已有旧 ZIP 时的额外交付

[运行指南](README.md) 中的 compare 接受已完成的 V7.0 或 V7.1 原始 ZIP，另写一个由 --output 指定的新 JSON，拒绝覆盖已有文件。无需 GPU 或原始点云。验收时看 PASS_V71_COMPARISON，交原 ZIP、JSON 及两份 SHA-256。若已提交原包，附上原包提交号及路径即可。若未跑过 V7.0，直接交 V7.1 full 即可，接收端可以反向对比。

- archive_sha256、data_sha、source_version、verified 标明源包和校验状态。test_access、segmentation_recomputed 均为 false。此路径不读取新权重、不回放新分割分数。
- reports.V7.0 与 reports.V7.1 为相同观测、相同逐序列剔除下两种模型的 relations.json。逐项反馈 cross.macro 下的 marginal_minus_weather、excess_over_null、wrong_minus_weather 和对应区间，单位 nat。若新版证据消失，撤回旧版空间关联解释。
- synthetic_population 仅为总体频率反例与阳性对照，不能写作数据集实测。失败时回传版本、原 ZIP 哈希、首个 traceback；不要手工改写版本字段。

## 数组与字段契约

按 dense_fog、light_fog、rain、snow 的顺序。各天气先 train 再 val，各组内按 ID 排序。训练帧 403/397/66/460，验证帧 78/78/16/78，合计 1,326 + 250 = 1,576。V 表示按 observations.train 为 false 取出的 250 行，S 为验证序列数，序列 ID 取最后一个下划线之前的部分。距离段为 [0,15)、[15,35)、[35,+∞) 米。关系依次为同层排除自身、下方、上方。条件表轴 0…18 对应真实类别 1…19。分割 CM 保留 0 行，轴直接用 0…19。

| 文件 | 用途与检查 |
|---|---|
| manifest.json | UTF-8。test_access=false，variant=V7.1、joint_pseudocount、joint_tolerance、split 中的哈希与帧数、data_sha（按读取顺序连接选中 NPZ 和 bin 的 SHA-256 二进制摘要后再散列）、code、source_sha、expected_weights、root、raw_root、Python、torch、CUDA、GPU、arms、seeds、距离与模型常数。observe 中的模型指纹只表示预期输入 |
| observations.npz | N=1,576。ids、seq、weather、train 各 [N]。signature[N,8] 为占用比例、距离的 10%、50%、90% 分位数、强度的相应分位数、15 m 内占比。anchors[N,3,19] 为有效中心数，physical[N,3,3,19] 为有物理支持的中心数。counts[N,3,3,19,19] 的轴为帧、距离、关系、中心、邻居，每个有标签邻居的中心对每个方向贡献总质量 1。它不是原始点对数 |
| tables.npz | fold[V] 对应 fold_sequence[S]，train_n[S,4] 与 anchors[S,4,3,19] 为同前缀剔除后的训练量。shared、marginal、conditional 均为 [S,4,3,3,19,19] 条件概率。sensor_weights[V,4] 仅由回波统计及训练原型产生。observed 和 shuffled 各 [V,3,3,19,5]，末轴为有效中心方向数与 shared、marginal、conditional、错误天气四种累计交叉熵，单位 nat。shuffled 使用帧内置换期望重新拟合 |
| transitions.csv | UTF-8，5,472 行数据加表头。2 划分 × 4 天气 × 3 距离 × 3 方向 × 4 中心类 × 19 邻居类。valid_centers、raw_supported、labeled_supported、neighbor_mass、p_raw_support、p_neighbor_given_support。条件频率分母为 labeled_supported，空分母留空。不同邻居行重复列示同一组分母，请勿再次相加 |
| relations.json | cross 为主，same 与 cross_targets 为诊断。by_weather、macro、macro_ci95。marginal_minus_weather 为边际模型损失减条件模型损失，正值更好。另报相对共享表、错误天气、置换期望及 excess_over_null。sensor_accuracy 是传感器原型分类命中比例。matched_cross 只取四天气验证集每组均至少 32 个有效中心方向的同一距离、方向和中心类，按分层与天气等权。cells.by_weather 顺序为支持数、损失差及扣除置换差后的值。没有共同支持时宏平均为 null |
| s42.npz、s123.npz、s2024.npz | 每种子一个文件。13 臂各 [V,20,20]，轴为验证帧、预测、真值。offset[V+1] 指向可调树干阈值的有效像素。truth[M] 是这些点的真值，margin、trunk 为 [M,12] 的树干分数减最强可用对手分数、固定工作点是否判树干，列顺序见 manifest.arms 去掉 v2b。M 随种子变化，非全帧点数 |
| segmentation.json | primary=blind_vs_point。by_weather.metrics 的每臂按种子 42/123/2024 列出 F、global、vegetation_to_trunk、vegetation_to_trunk_rate，以及四个类别的 TP/FP/FN、IoU、召回、缺席帧数和缺席误报像素总数。by_weather.deltas 记录逐种子差、序列区间、clean_F。macro 按天气等权，delta_F、delta_global 和 F_ci95 |
| equal_recall.json | 每种子每天气，Point 原工作点树干 TP 为匹配目标。各头的 threshold、TP_bounds、vegetation_FP_bounds、tie_fraction、expected_vegetation_FP、expected_rate。按分数从高到低取达到目标的最紧边界，边界并列时按比例插值，包含不可修改部分。rate 的分母是全部有效植被真值像素。null 表示无支持或无需选入可调点的阈值。仅作诊断，不回写模型 |
| sha256.json | 包内其余 5 或 10 项相对路径到 SHA-256。ZIP 本身哈希另写回执 |
| progress.json | 同目录已完成的步骤文件哈希。每个种子完成后更新，不进入 ZIP。未完成的步骤需重做 |

F 是每帧并集非空的 1…19 类 IoU 宏平均再对帧平均。global 在每种子每天气汇总 CM 后计算。同一有效区域为 mask 且标签 1…19，预测 0 计错。均值差乘 100 为百分点。单天气采用配对序列自助法，跨天气宏平均用同一采集前缀共享的指数随机权重，10,000 次，种子 20261215。固定种子不当独立帧。少于两个可用序列不报该区间。多项次要分析是探索性的，无择优显著性保证。clean 仅表示该前缀未出现在原四天气训练帧中。

## 验收命令

沿用 README 的变量。full 传入原 ZIP 以额外核对三个种子浓雾 V2b 和 Point 全部逐帧 CM。无 CUDA 也可执行验包，需 Python、NumPy 和 PyTorch。

~~~powershell
& $py -B ./salsa_v7/main.py verify "${out}_full.zip" --original $old
if ($LASTEXITCODE -ne 0) { throw 'Full verification failed' }
Get-FileHash -Algorithm SHA256 -LiteralPath "${out}_full.zip"
~~~

仅有 observe 包时执行下段。

~~~powershell
& $py -B ./salsa_v7/main.py verify "${out}_observe.zip"
if ($LASTEXITCODE -ne 0) { throw 'Observation verification failed' }
Get-FileHash -Algorithm SHA256 -LiteralPath "${out}_observe.zip"
~~~

验包重算条件表、CSV、分割汇总与等召回统计，检查矩阵守恒和哈希。不会重新运行网络。预期出现 PASS_V7_FULL 或 PASS_V7_OBSERVE。验包后停止，不自行解锁 test。

## 人工回执

~~~text
状态 PASS_V7_FULL / PASS_V7_OBSERVE / PARTIAL
代码分支与 commit 或离线包名和哈希，执行命令、改动、起止时间、恢复记录
GPU、驱动、Python、torch、NumPy、CUDA，四天气帧数与 test_access
回传 ZIP 原件、字节数、SHA-256
逐天气及宏平均 cross 的主差、区间、错误天气差、excess_over_null、matched_cross 方向
full 时列出 blind−point 与 blind−v2b 的 ΔF、Δglobal、区间，各天气和三种子
full 时列出 blind_raw、blind_marginal、blind_prior、uniform、已知天气和方向对照
树干召回匹配的真实植被误报率，路牌与树干缺席误报总像素及帧数
异常、缺项、首个错误与影响范围
~~~

失败时保留现场，回传原始命令、首个完整 traceback、失败天气/种子/帧号（若有）、环境和已生成的 manifest、progress、阶段 JSON 及文件清单。标为 PARTIAL，不能补零或伪造验收标记。恢复方法见 README。
