# Scratch Experiment / 方向十九实验代码

本仓库收录论文实验「方向十九"相关的两套代码，以及可复现实验所需的脚本、配置、结果报告和日志。

## 目录说明

| 目录 | 内容 |
|---|---|
| `salsa_shape_v1/` | SALSA-shape 独立新版工程：模型、数据处理、指标、训练与 CLI 入口。详细说明见 `salsa_shape_v1/README.md`。 |
| `D19_seed2024_exec/` | 方向十九 seed 2024 复核执行脚本与汇总逻辑。 |
| `experiment_record_builder/` | 由 `实验操作流程.docx` 纯文本重建「一方向一页」实验数据记录 xlsx 的解析与建表脚本。 |

## 运行入口

在 PowerShell 中执行：

```powershell
& ".\salsa_shape_v1\run_all.ps1"
```

输入数据根目录通过环境变量 `EXP_ROOT` / `STF_RAW_ROOT` 指定，输出统一写入 `salsa_shape_v1/outputs`。实验依赖本机已有的 SemanticSTF 数据与旧版 `03_code` 权重，代码本身不包含数据集。

## 入库范围

- 入库：Python 源码、PowerShell 脚本、README/报告文档、小型 JSON/CSV 结果、运行日志。
- 不入库：`.idea/` 工程配置、`__pycache__/` 缓存、`.npz` logits / `.pth` 模型权重等大型二进制产物（见 `.gitignore`）。原始数据和训练权重请按实验记录单独保管。
