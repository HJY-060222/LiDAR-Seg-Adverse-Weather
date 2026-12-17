# 第二步：最小可审查复现包 · 运行说明（2026-12-17）

按《提升Sensors录用率行动清单》第二步。全部零训练、零新前向、不访问新 test 样本。
代码在 `03_code（2）/repro_pack/`，产物在 `05_results/final/d3e/repro_pack_out/`，ZIP 在 `05_results/reanalysis/`。

## 四个脚本

| 脚本 | 作用 |
|---|---|
| `recompute_tables.py` | 从冻结文件重算 Table 3/4/5（三子 AUPRC 从 ledger 逐点现算，派生量现算） |
| `run_invariant_tests.py` | 4项不变量：156→74映射、20类CM保留invalid=20、各基线自身冻结阈值、proxy≠原生DSOR |
| `reproduce_figure.py` | 重绘 Figure 4 三面板（PR / val τ扫描 / test 参考点） |
| `compare_with_paper.py` | 重算值与论文DOCX逐格比对（容差1e-4，不一致退出码非0） |
| `build_pack.py` | 打包全部冻结文件+脚本+产物+SHA256SUMS成ZIP（不覆盖旧包） |

## 一条指令（顺序执行，全部约2分钟）

```powershell
cd "E:\大三\论文\Scratch_Experiment\03_code（2）\repro_pack"; $env:EXP_ROOT="E:\大三\论文\Scratch_Experiment"; $py="D:\Compiler\Anaconda\APP\python.exe"; & $py -u recompute_tables.py; & $py -u run_invariant_tests.py; & $py -u reproduce_figure.py; & $py -u compare_with_paper.py; & $py -u build_pack.py
```

## 完成判据

- `recompute_tables.py` 输出 Table3 seed42/123/2024 AUPRC 与论文 0.729052/0.742893/0.743101 一致
- `run_invariant_tests.py` 打印"全部4项不变量测试通过"
- `compare_with_paper.py` 打印"Table 3/4/5 与论文逐格一致"（若失败会列出差异，不自动改论文）
- `build_pack.py` 生成 `d3e_repro_pack_*.zip`，CRC PASS

## 包体积说明

`d3e_repro_pack_*.zip` 约 596 MB，主要是 frozen 目录的两个逐点 NPZ（test_points.npz 448 MB 三seed拼接、frozen_output_ledger.npz 148 MB）。**超过 GitHub 单文件 100 MB 上限，不适合直接传 GitHub**——适合作为投稿系统的 Supplementary / 审稿人私密链接。若只需文本级复核，可只分发 `out/*.json` + `scripts/`（<1 MB），逐点 NPZ 按数据许可再分发条款单独提供。

## 边界与诚信

- 零训练、零前向；test 只在冻结工作点评一次（既有结果），本轮只重算分组与派生量。
- density proxy 标 protocol-inconsistent 禁作阳性；R3 500次bootstrap粗估、R5 旧CI已撤回——均如实标注。
- 数据受 SemanticSTF 再分发条款约束；Data Availability 的公开链接需作者本人决定后填入论文（本包不替你发布）。
