# salsa_v4_beam — 方向二十三（V4 同一扫描跨束证据验证）

按 GPT `给宿主机Agent_V4跨束证据验证_自建代码与操作指南.md`（2026-12-09）实现。首批只做：自建独立代码、冻结 V2b 先导、封箱方向 21/22；**只读 train/val，不训练新骨干，不访问 test**。

## 一键运行

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass; & "E:\大三\论文\Scratch_Experiment\03_code（2）\salsa_v4_beam\run_v4_all.ps1"
```

按顺序执行：封箱 21/22 → 16 项单测 → smoke → parity（三项硬门含 blank FP，runner 再读 `parity.json` 断言）→ extract → probe(coverage) → probe(interventions) → fit-verifier → val-report → pack。

## 关键约束

- `adapter.load_model` 校验 seed42 冻结 V2b 权重 SHA（`07d1c9bf...`）、140 keys、475,060 params、无 shape_head。
- `adapter.frame_ids` 校验 dense_fog split SHA，且 split 只能是 train/val；test 路径在读取任何帧前被拒。
- parity 必须复现 F2=0.332377、global=0.327866（tol 1e-6）；空白帧 sign FP=808（32 帧）。
- 指标口径：`cm[pred,true]`，只清 true=0 列（ignore）；pred=0 行保留（漏报计入 union）。
- 空白帧 FP 固定三单位：整数总像素 / 每无牌帧均值 / 触发帧数，禁止跨单位比较。

## 目录

- `config.json`：本单默认值（冻结权重/split/门槛，均为预设非实测）。
- `adapter.py`：split/帧对齐、ring 契约、权重加载、CM 口径。
- `regions.py`：argmax=19 的 8 邻域连通域（列环绕、行不环绕）、窗口膨胀。
- `intervene.py`：真实 ring 奇偶删束 + 距离桶匹配随机删点、锚点保护、margin 读出。
- `verifier.py`：Base/Random/Beam 三种同容量 L2 逻辑回归、序列分组折外、像素级召回阈值。
- `metrics.py`：F2/global/FP 三单位/序列块 bootstrap/LOSO。
- `main.py`：smoke/parity/extract/probe/fit-verifier/val-report/pack。
- `seal_directions21_22.py`：方向 21/22 只读封箱 + 前沿表 FP 单位勘误归档。
- `tests/test_v4.py`：连通域、干预对照、指标单位、阈值、test 红线自检。

## 产物

`outputs/seal/s21_s22/`：方向 21/22 封箱 JSON + 勘误。
`outputs/v4_beam/<config_hash>/s42/`：parity/coverage/regions/oracle/interventions/calibration/val_cm/val_report/manifest/decision。

## 边界

- 本轮不写阶段二（学生头/跨种子复核），runner 不自动执行。
- `decision.md` 初始为 `INCONCLUSIVE`：首批只建代码与冻结先导，不足以判定真实束有效。
- V2b 终考结果不得用于决定本轮设置；val 的 78 帧含与 train 重叠序列（16 条），须在报告中披露。
