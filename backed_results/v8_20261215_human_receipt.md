# V8 空间证据诊断 · 人工回执（按 salsa_v8/RETURN.md 模板）

## 状态

**PASS_V8_AUDIT**

## 代码与源码变化

- branch / commit：`experiment/v8-evidence-audit` @ `995b687a815a93eb38edcf0a395c2c7429ae4efb`（Probe center influence on frozen Point votes with matched masks and equal-count controls）
- 源码变化：无。salsa_v8 的 8 个文件按用户指定地址放在 `03_code（2）/salsa_v8`（README 原建议克隆新目录，用户要求本地地址不变；依赖 salsa_v7/v6/v2 恰在同目录，运行与验包均通过）。本地单测 7 项全过。

## 完整命令与时间、环境

- 正式运行（PowerShell，`03_code（2）` 下）：`& ./salsa_v8/run_v8.ps1 @{ExpRoot=$exp; Python=$py; RawRoot=$raw; WeightsRoot=$weights; OriginalZip=$old; CoreZip=$core; OutputDir=$out}`，随后 verify。
- 验包：`python -B ./salsa_v8/audit_v8.py verify <zip> --original <old> --core <core>` → PASS_V8_AUDIT。
- 时间：2026-12-15 23:56 输出目录时间戳，运行完成并验包于同日。
- 设备：NVIDIA GeForce RTX 4070 Laptop GPU；驱动/环境从 manifest：CUDA 11.8、torch 2.7.1+cu118、Python 3.13.9（Anaconda）、NumPy 2.5.4。

## 产物

- 原始输出目录：`backed_results/v8_probe_20261215_235603`
- ZIP：`backed_results/v8_probe_20261215_235603.zip`，字节数 **3,585,436**
- SHA-256：**0d45fd200d0dcdffcd8ecaeb408fea61e5dfd5e539e9818ea15320257660c41a**（与 verify 输出一致）
- 三颗种子 REPLAY_OK：浓雾原始矩阵回放 F 全部复现 V7.1 基准——s42 v2b 0.332377/point 0.337095；s123 0.318623/0.322724；s2024 0.327669/0.331326。
- 包内 9 件：manifest.json、summary.json、sha256.json、s{42,123,2024}/frames.npz、s{42,123,2024}/events.csv。

## 数据与访问

- val 250 帧：浓雾 78、轻雾 78、雨 16、雪 78；三种子（42/123/2024）。
- **test_access = false**；未开启 test、未训练、未运行旧版 full 或参数搜索。
- 恢复情况：无中断、无恢复、无警告；full 一次跑完。

## 统计结果（宏平均 ± 95%序列区间；比例×100为百分点，E2为logit）

- **E2 主（harm−repair）**：+0.000003 logit，CI [−0.006576, +0.007250] —— 跨零，主终点不成立。
- 逐天气 mean：浓雾 −0.006266 [−0.020953,+0.011070]、轻雾 −0.001476 [−0.012657,+0.007877]、雨 +0.004244 [−0.009824,+0.025234]、雪 +0.003510 [−0.008671,+0.015077]；各天气逐种子值见 summary.json 的 by_seed。
- 两组覆盖（误伤/纠正配对数，三种子）：浓雾 [335/292, 502/361, 529/331]、轻雾 [534/215, 771/227, 780/270]、雨 [109/82, 112/79, 129/68]、雪 [304/292, 373/383, 419/371]。
- E2_stratified：−0.003621 [−0.012306,+0.008745]；clean_results 的 E2_harm_minus_repair：macro +0.000686，macro_ci95=null（共同支持序列少于两个，按规则留 null，不填零）。
- E1_error_gap：+0.298401 [+0.274720,+0.320526]（中心误判树干组减正确组的邻居误报率，只作相关性描述）。
- E3_spread_accuracy_gain：−0.000251 [−0.002313,+0.001671]；E3_spread_veg_FP_change：−0.001352 [−0.002866,+0.000065]；E3_spread_trunk_TP_change：−0.008937 [−0.021357,+0.001702]，部分天气/种子缺支持按 null 保留。
- E4_block_accuracy_loss：+0.001949 [−0.001291,+0.004791]；E4_block_abs_sensitivity：+0.014092 [+0.010987,+0.017982]；E4_block_veg_FP_change：−0.000348 [−0.003324,+0.002215]。
- 空单元（null）与缺支持均原样保留，未扩大容差、未追阳性。

## 结论与边界

PASS_V8_AUDIT 仅表示文件验证通过，**不表示假设成立**。E2 主终点跨零，按 REVIEW 预设停止以"中心信息重复利用导致误报"为立项理由；V8 归入方向四十一（跨高度留层证据）的阴性先导诊断，不进 test、不升级为方法贡献。
