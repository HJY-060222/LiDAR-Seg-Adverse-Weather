# V6.2 补实验 · 预期产物与回传验收

分支 experiment/v6-column-evidence。仅 dense_fog 403 train / 78 val，种子顺序 42、123、2024，所有报告 test_access=false。按[运行指南](V62_RUN.md)执行。通过验包表示产物可复算，不代表实验成功。

## 必交两包及一份文字回执

旧包为原工程 backed_results/salsa_v62_20261214_211236.zip，共 17 件。原样保留。旧包不存在而原目录完整时，用运行指南的 recover 重封并注明。目录内 manifest.json、three_seed_val_v62.json 各一份，s42、s123、s2024 各含 complete.json、result.json、comparison.csv、frames.npz、point.pth。用途与旧六臂口径见 [原清单](V6_2.md)。没有原始材料就报告缺件，严禁根据摘要造包。

新包默认在启动脚本所在仓库的 backed_results/salsa_v62_followup_yyyyMMdd_HHmmss.zip。指定 -OutputDir 时使用该目录及其同级的“目录名.zip”，不嵌套外层目录。输出目录供恢复，ZIP 用于交付。共 6 + 3×5 = 21 件，精度差、超时延或区间跨零仍然要交全。

~~~text
manifest.json
audit.json
comparisons.json
bench.json
timing.npz
sha256.json
s42/
    result.json
    comparison.csv
    frames.npz
    heads.pth
    complete.json
s123/    同上五件
s2024/   同上五件
~~~

| 文件 | 验收要点 |
|---|---|
| manifest.json | UTF-8。variant、seeds、arms、原包 original_sha256、split_sha、三套 weights 和 references 哈希、code、argv、Python、torch、CUDA、GPU、平台、训练参数。原始命令含本地路径，仅发给项目内接收人 |
| audit.json | validated 应为 true，original_sha256 同上，original_manifest 和 original_metrics 保存旧配置与重算的八组比较，核对原 point_vs_v2b |
| comparisons.json | primary 为 point_vs_local。八个 contrasts 均为 Point 减对手，含原基准加七个独训对照。all_seeds 三种子，replication 仅 123/2024，by_sequence_F 为每个序列内先按帧、再按种子求平均的差值。family_sequence_F_CI95 是七组 F 的 Bonferroni 校正区间，原基准为 null |
| bench.json | seed=42，warmup=50，repeats=5。paths 含 v2b_fp32、point_fp32、v2b_amp、point_amp。各自 n=390，p50_ms、p95_ms、p99_ms、peak_allocated_mib、F、global_iou、projection_mismatch_pixels、changed_cm_frames、timing_le_30ms、exact_cm_and_index。显存为进程已分配峰值，含常驻模型 |
| timing.npz | ids[78]，每条路径的 _ms[5,78]、_cm[78,20,20]、_projection[78,3]。三列依次为掩码或最近回波索引不一致的像素数、最大距离绝对差（米）、最大归一化强度绝对差。CM 按原验证像素打分，未对原始 N 个点另行计算精度 |
| sha256.json | 其余 20 项相对路径到 SHA-256。ZIP 自身 SHA-256 另写回执 |
| s*/result.json | seed、point_replay、training_loss（七组各 12 个 epoch 均值）、arms（9 组 F、global_iou、iou、counts、blank 等）。本文件内 delta 均相对 V2b，勿与 comparisons.json 方向混淆 |
| s*/comparison.csv | UTF-8，每份 36 数据行，9 组乘 4 类。class_id 15 植被、16 树干、18 杆、19 路牌。tp/fp/fn 为像素数，blank_frames 为该类真值缺席帧数，blank_fp_pixels_total 为这些帧内误报像素总和，blank_frames_with_fp 为触发帧数。路牌检查 32 帧，绝不能除以 78 后仍写成总像素 |
| s*/frames.npz | ids、seq、clean 各 [78]。v2b、point、local、mismatch、geometry、height、inclusive、undirected、pillar 各 [78,20,20]，轴为帧、预测、真值。除 v2b 外各含 transitions_模型名[20,20,20]，按原预测、新预测、真值计数，限有效且可编辑像素，包含未改判者 |
| s*/heads.pth | PyTorch CPU state_dict 按七个对照名索引。Point 头保留在旧包 s*/point.pth。无主干、无优化器 |
| s*/complete.json | 同目录其余四件的 SHA-256，恢复时逐件核对 |

F 是每帧按 union>0 的 1 至 19 类求 mIoU 后对 78 帧等权平均，非 F-beta。global 先累加该种子的 CM，再算同口径 mIoU。有效区域为 mask 且真值在 1 至 19，预测 0 计错。每种子先求差，再等权平均，绝对差 ×100 得百分点。all_seeds 和 replication 均含 delta_F、delta_global、by_seed_F、by_seed_global、四组帧/序列 F/global CI95、clean_delta_F、loso_min_delta_F。10,000 次配对重采样，同次抽样跨种子共用，序列抽样保留完整帧。21 个序列，clean 为未与训练共享前缀的 5 个序列共 11 帧。帧、序列与种子不可混充独立样本。

## 独立验收

接收端和运行端都执行。沿用运行指南的 $py、$old、$out，从代码包根目录运行。两包一起核验可以另查源 ZIP 哈希和三种子的 ids、seq、clean、V2b、Point、Point 迁移张量是否逐项一致。无 GPU 也可验包，需要 NumPy 与 PyTorch。

~~~powershell
& $py -B ./salsa_v6/check_v62_package.py $old
if ($LASTEXITCODE -ne 0) { throw 'Original failed' }
& $py -B ./salsa_v6/followup62.py verify "$out.zip" --original $old
if ($LASTEXITCODE -ne 0) { throw 'Follow-up failed' }
Get-FileHash -Algorithm SHA256 -LiteralPath $old,"$out.zip"
~~~

预期分别出现 PASS_ARTIFACTS 和 PASS_FOLLOWUP_ARTIFACTS。脚本核对文件集合、CRC、内部哈希、矩阵守恒、统计复算和测速分位数。校验不等于已亲自在另一台 GPU 重跑。回传使用原始附件，别只给截图、文字或 Git LFS 指针。禁止连带上传原始点云、全目录或主干权重。

## 回执模板

~~~text
状态 PASS_ARTIFACTS / PASS_FOLLOWUP_ARTIFACTS 或 FAILED
仓库分支和 commit 或离线包名及 SHA-256，代码改动清单
机器、Python、torch、CUDA、GPU、驱动、精度与并行负载
原始命令、数据及输出路径、开始和结束时间、是否断点恢复
旧 ZIP 文件名/字节/SHA-256/原封或重封，新 ZIP 文件名/字节/SHA-256
test_access=false，403/78，三次 REPLAY_OK，clean 5 序列 11 帧
Point−V2b、Point−local 和其余六组逐项给出三种子差、平均 ΔF/Δglobal、序列区间、校正区间、clean、LOSO
四类缺席帧误报总像素和触发帧，注明分母与种子
四条路径的 p50/p95/p99、峰值显存、F/global、投影不一致像素和 CM 变化帧数
异常、版本差异、是否存在未完成步骤
~~~

失败时只回传已存在的原包、启动命令、控制台首个完整 traceback、失败阶段/种子/帧号（若有）、环境与文件清单。附已产生的 manifest、audit、完成的种子目录及日志（如有），标作 PARTIAL，单独归档。若报错在训练前，可能没有新文件。不要补零，不要更改 complete.json，不要删除部分结果，不要继续 test。
