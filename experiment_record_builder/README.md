# 实验数据记录（按方向）建表脚本

从 `实验操作流程.docx` 的纯文本转储解析 22 个方向，重建「一方向一页」的 `实验数据记录_按方向重构.xlsx`。

## 文件

| 文件 | 作用 |
|---|---|
| `doc_latest_plain.txt` | `实验操作流程.docx` 的 UTF-8 纯文本转储（唯一叙述源）。 |
| `parse_directions.py` | 解析纯文本，输出 `directions.json`。 |
| `directions.json` | 22 个方向的结构化中间数据（目的/过程/结果/判定/明细行）。 |
| `build.py` | 由 `directions.json` 生成 xlsx：总览页 + 22 方向页 + 口径纪律页，共 24 sheet。 |

所有路径均相对本脚本所在目录解析，不依赖临时目录或 `.ref` 目录。

## 运行（PowerShell）

```powershell
$dir = "E:\大三\论文\Scratch_Experiment\03_code（2）\experiment_record_builder"
python "$dir\parse_directions.py"
python "$dir\build.py"
```

默认输出：`E:\大三\论文\实验数据记录_按方向重构.xlsx`。

验证或另存时可覆盖输出路径：

```powershell
$env:DIRECTIONS_JSON_OUT = "E:\tmp\directions_verify.json"
python "$dir\parse_directions.py"
Remove-Item Env:\DIRECTIONS_JSON_OUT

$env:EXPERIMENT_RECORD_XLSX = "E:\tmp\实验数据记录_按方向重构_verify.xlsx"
python "$dir\build.py"
Remove-Item Env:\EXPERIMENT_RECORD_XLSX
```

## 更新流程

1. 从最新版 `实验操作流程.docx` 重新导出 UTF-8 纯文本，覆盖 `doc_latest_plain.txt`。
2. 运行 `parse_directions.py` 重新生成 `directions.json`（核对输出为 22 个方向）。
3. 运行 `build.py` 重建工作簿（核对输出为 24 个 sheet）。

依赖：`openpyxl>=3.1.0`（缺失时 `build.py` 会自动尝试安装）。
