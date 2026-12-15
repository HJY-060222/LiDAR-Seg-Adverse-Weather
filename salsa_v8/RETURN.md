# V8 先导 ｜ 预期产物与回传验收

适用 experiment/v8-evidence-audit。执行 [运行说明](README.md)。仅使用四天气 val 样本和冻结权重。只从原划分读取训练 ID 用于判断序列是否重叠。所有实验性遮挡和选点都在评估阶段，不能作为部署分割成绩。

## 必交文件

脚本默认使用代码根目录 backed_results/v8_probe_yyyyMMdd_HHmmss。-OutputDir 覆盖该目录前缀，不含扩展名。工作目录旁的同名 ZIP 是交付件，包内 9 个文件，无包装层。另交人工回执。负数、零、样本不足和区间跨零同样保留。

~~~text
backed_results/
  v8_probe_时间戳/
    manifest.json
    summary.json
    s42/
      events.csv
      frames.npz
      complete.json        仅本地进度
    s123/                  同样三件
    s2024/                 同样三件
  v8_probe_时间戳.zip       两个根 JSON + 三组 CSV/NPZ + sha256.json
~~~

| 文件 | 用途和字段 |
|---|---|
| manifest.json | UTF-8。variant=V8-probe、test_access=false、argv、Python、NumPy、torch、CUDA、GPU、脚本及依赖哈希、splits、val_sha、core、original、weights、seeds、cell、limits、bootstrap_draws。val_sha 为按扫描顺序分别对 NPZ 与 bin 取 SHA-256 后连接二进制摘要再取哈希 |
| summary.json | primary=E2_harm_minus_repair，audit 下各种子的 replay_F 与 coverage_by_weather。results 是全验证统计，clean_results 是未共享任何天气训练序列前缀的子集。每项均有 macro、macro_ci95、by_weather。单天气下 by_seed、denominators、supported_sequences 按 42、123、2024 排列，还有 mean 与 ci95。缺支持为 null |
| s*/frames.npz | 每个种子一份。ids、seq、clean、weather 各 [250]，weather 的 0/1/2/3 分别表示浓雾 78、轻雾 78、雨 16、雪 78。v2b、point 各 [250,20,20]，轴为帧、预测、真值，mask 且真值 1…19 计分，预测 0 计错。F 为每帧按并集非空的 1…19 类算 mIoU 再平均，global 先累加单天气 CM。均以 0…1 记，只有冻结基线有完整 CM |
| s*/frames.npz 的 strata | [250,54,4]，每帧 54 层。层号由距离档、置信档、边界 0/1、邻居数档依次按 3×3×2×3 排列。末轴为中心正确数、其邻居误报率总和、中心误判树干数、其邻居误报率总和。统计仅用中心及异层邻居真值均为植被且有合格邻居的情况 |
| s*/frames.npz 的 coverage | [250,6]，前三列是 E2 候选、尝试、成功配对数，后三列是 E3/E4 候选、尝试、成功配对数。每帧每面板最多尝试 128 个中心，E2 最多入选 32 个，E3/E4 最多入选 24 个；均为真值过滤前计数 |
| s*/events.csv | 每个种子一份，行数为 coverage 第 3 与第 6 列总和，至多 14,000 行，不含表头。frame 为同 NPZ 的 0 起始行号，pixel 为原距离图行×2048+列。panel=2 是 E2，panel=3 是 E3/E4。truth 为中心真值，0 表示未评价，boundary 为四邻域有效真值边界，distance 为米，confidence 为 V2b 最大概率，below/above 为原始异层回波数。真值只在干预后写入 |
| events.csv 条件列 | E2 的 control 是假遮挡像素，pixel_difference 为匹配距离误差（像素），center_donor_l1 和 placebo_donor_l1 为供票邻居四类概率 L1 变化的邻居均值。E3/E4 的 side 为下 0 上 1，compact/spread/random 的 a、b 为选中像素，small、large 是对应两票间 RV 距离（像素），distance_difference 是两组到中心平均三维距离之差的绝对值（米），confidence_difference 为平均置信度绝对差。每臂 pred 为类别 ID，margin 为树干 logit 减允许的其他类别最大值。无关分支空白是设计行为 |
| sha256.json | ZIP 内其余 8 个相对路径与哈希，整包 SHA-256 另附 |
| s*/complete.json | 本地各种子另外两份文件的哈希，验收包不含。在一颗种子完成并核对基准后才写入 |

## 指标读法

- E1_error_gap 为中心误判树干组减中心正确组的邻居误报率，单位比例，正值只说明同向错误聚集。按同帧共同分层中较小组的样本数加权。
- E2_harm_minus_repair 为两组超额绝对变化之差，单位 logit，分母按 [误伤,纠正] 展示。E2_stratified 为同序列和共同分层匹配的敏感性分析。E2_harm_abs / E2_repair_abs 为两组各自的超额绝对变化，signed 为假遮挡间隔减中心遮挡间隔，donor_L1 为中心遮挡减假遮挡的邻居概率变化。E2_undo_harm 与 E2_undo_repair 分别是两组中遮挡中心相对遮挡对照导致撤销树干决策的比例差。撤销误报不保证恢复正确类别。
- E3_spread_accuracy_gain 为分散两票减紧邻两票的条件正确率。E3_spread_veg_FP_change 和 E3_spread_trunk_TP_change 为真实植被和真实树干各自被判树干的比例差，前者越低越好、后者越高越好。
- E4_block_accuracy_loss 为随机删除减紧邻删除的条件正确率，正值表示紧邻删除损害更大。E4_block_abs_sensitivity 为紧邻删除减随机删除的间隔绝对变化，E4_block_veg_FP_change 为对应植被误报率差。
- 上述 E2/E3/E4 仅统计入选的真值 15 或 16，分组率分别用本组有效中心数作分母。E2_stratified 以每个匹配层中较小组的样本量加权。准确率和误报率均为比例，乘 100 得百分点。不能把这些条件准确率解释为整帧 mIoU。
- 每个天气每个种子先按上述规则汇总，种子等权，四天气等权。按序列共享指数随机权重做 10,000 次配对重采样，随机种子 20261215。同一前缀跨天气与种子共享权重。任一必要单元无样本则对应均值为 null，少于两个有支持的序列则对应区间为 null。不填零，不剔除困难天气后重报。除主比较外均属探索性诊断。

## 验收及恢复

在代码根目录沿用 README 的变量。独立验包仅需 CPU 环境及两份旧参考包。传输前和接收后都运行。

~~~powershell
& $py -B ./salsa_v8/audit_v8.py verify "$out.zip" --original $old --core $core
if ($LASTEXITCODE -ne 0) { throw 'V8 verification failed' }
Get-FileHash -LiteralPath "$out.zip" -Algorithm SHA256
~~~

预期 PASS_V8_AUDIT。核查文件名、CRC、内部哈希、逐帧真值支持、浓雾 CM、四天气基准、匹配条件、样本数和由 CSV/NPZ 重算的汇总。验包不重新执行网络。回传原 ZIP 及以下文字。

~~~text
PASS_V8_AUDIT 或 PARTIAL
branch / commit 或离线包 SHA-256，源码变化
完整命令与时间、设备、驱动、Python、PyTorch、CUDA、NumPy
原始输出目录、ZIP 名称、字节数、SHA-256、三颗种子 REPLAY_OK
val 250 帧，test_access=false，是否恢复及警告
E2 主差、95% 区间、逐天气逐种子与两组覆盖、E2_stratified 和 clean
E1、E3、E4 的方向与分母；空单元原样写 null
~~~

出错保留整个工作目录和首个完整 traceback，附失败种子、帧 ID、环境、已有文件清单、manifest 与已完成的 complete.json。标明 PARTIAL，不把残件冒充完整包。恢复步骤见 README。
