# 方向十九 Seed 2024 宿主机执行说明

## 1. 一键运行命令
将本压缩包解压到一个**独立干净目录**（不要覆盖原 `salsa_shape_v1/`），在该目录打开 PowerShell 执行：

```powershell
.\run_host_2024.ps1
```

如果主机路径有变化，也可手动传参调用：

```powershell
.\run_2024.ps1 `
  -SourceDir 'E:\大三\论文\Scratch_Experiment\03_code（2）\salsa_shape_v1' `
  -ExpRoot 'E:\大三\论文\Scratch_Experiment' `
  -Python 'D:\Compiler\Anaconda\APP\python.exe'
```

## 2. 脚本会自动完成的内容（预计约 50 分钟）
1. 校验 Seed 42 与 Seed 123 已有 `full` / `full_pair` 权重完整存在，且 `outputs/seed2024` 无残余半成品；
2. 用冻结配置训练 Seed 2024 的 `full` 与 `full_pair`（50 轮、batch 8、patience 10、`dense_fog` train 403 帧 / val 78 帧，共享初始化）；
3. 用同一套 `full_pair_val_audit.py`（已将 `loo_min_ge_005` 接入 `enter_part3`，`clean_reversal` 仅作诊断）重新复评三颗种子 `42 / 123 / 2024`；
4. 运行 `aggregate.py` 汇总输出到：
   - `outputs/full_pair_audit_2024_v2/three_seed_val.json`

## 3. 红线纪律
- **严禁访问 `test` 划分**；
- 不得修改 Seed 42 / 123 已有权重与旧 `outputs/full_pair_audit/` 目录；
- 若 `outputs/seed2024/` 下已有未完成的残余目录，先检查并移走/清理后再启动。

## 4. 跑完后请回传的文件
1. **必传**：`salsa_shape_v1/outputs/full_pair_audit_2024_v2/three_seed_val.json`
2. **建议一并附带**：
   - `salsa_shape_v1/outputs/full_pair_audit_2024_v2/part2_recheck_s2024.json`
   - `salsa_shape_v1/outputs/seed2024/fit_pair_summary_s2024.json`
