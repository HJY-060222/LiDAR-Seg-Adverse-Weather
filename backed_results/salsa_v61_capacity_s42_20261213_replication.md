# V6.1 同帧限额下的点级重分配 · 本地运行结果（2026-12-13）

## 摘要

在本地以 seed 42 冻结 V2b 主干运行 SALSA V6.1（`--capacity`，分支 `experiment/v6-column-evidence`），**决策为 `STOP_ACCURACY`**。主候选 `rank_cap` 的 ΔF=+0.001807 < 预注册门槛 +0.005，不晋级。所有判据按 `V6_1.md` 顺序裁决，无 test 访问（`test_access=false`），无代码错误。

## 环境与产物

- 代码：`03_code（2）/salsa_v6/`（pilot.py SHA `8d33a078…`、evidence.py SHA `685c9b82…`；V6.1 新增 `test_capacity.py`）
- 结果：`backed_results/salsa_v61_capacity_s42_20261213/`（coverage.json、result.json、comparison.csv、frames.npz、point/rank/local/shuffled 四份权重）
- 核验：V6 8项 + capacity 5项 unittest 通过；V2b 基线 F=0.332377、global=0.327866 逐帧对拍通过；21序列、11 clean 帧、eligible=427485、different_contexts=427466；test_access=false。
- 说明：按项目纪律由数据主机直接执行 `pilot.py --capacity`（未用 `run_v6.ps1` 的打包步骤），因此本轮**未生成 ZIP**；散文件产物完整可复算，JSON 内已含全部源码哈希与资产哈希。

## 机制（V6 之后的三重控制）

V6 的 height 臂 ΔF=+0.003749、point 臂 +0.004717 均未过 +0.005，且路牌空白帧 FP 由 808 升到 880。V6.1 固定主候选 `rank_cap`：语义特征沿用 point 的按回波数加权；新增排序辅助损失（同帧内让误报竞争者让位真值候选，权重 0.10）；推理时对每个细结构类（树干16/杆18/标志19）限制保留数不超过原预测该类数量，超额按优势回退植被。八臂配对消融：point/point_cap（限额单独效果）、rank/rank_cap（排序+限额，主候选）、local/local_cap（上下文置零）、shuffled/shuffled_cap（错配上下文）。

## 判据结果

| 臂 | F | ΔF（相对 V2b） | Δglobal | 树干空白FP | 标志空白FP |
|---|---:|---:|---:|---:|---:|
| v2b | 0.332377 | — | — | 1882 | 808 |
| point | 0.337095 | +0.004717 | +0.002226 | 1769 | 884 |
| point_cap | 0.336092 | +0.003714 | +0.001991 | 1743 | 790 |
| local | 0.332228 | −0.000149 | +0.000806 | 1967 | 1015 |
| local_cap | 0.332187 | −0.000191 | +0.000220 | 1747 | 828 |
| shuffled | 0.333331 | +0.000954 | +0.000895 | 1990 | 988 |
| shuffled_cap | 0.333301 | +0.000924 | +0.000401 | 1816 | 821 |
| rank | 0.335486 | +0.003109 | +0.002271 | 2009 | 1003 |
| **rank_cap（主候选）** | 0.334184 | **+0.001807** | +0.001804 | 1931 | 796 |

裁决顺序与结果：

- 理想诊断（利用真值，仅 DEVICE）：ΔF=+0.073054、CI[+0.056448,+0.091420]、72胜0负 —— 支持区存在大修正空间，筛查通过。
- **STOP_ACCURACY**：rank_cap ΔF=+0.001807 < +0.005，第一道硬门未过。
- rank_cap vs 对照：对 point ΔF=−0.002910（CI[−0.006319,−0.000059] 下界<0）、vs point_cap −0.001907、vs rank −0.001302、vs local_cap +0.001997 —— 主候选不敌原 point 臂。
- 限额代价（cap_effect）：对 rank 加限额 ΔF=−0.001302（changed_frames=74、fallback_pixels=5202）；对 point 加限额 −0.001003 —— **限额本身带来净损失**，无成本收益。
- 空白帧 FP：rank_cap 树干 1931 > V2b 1882（HOLD_BLANK_FP 条件本会触发），标志 796 < 808。

## 结论边界

- 按预注册停止：不补其他种子、不扫 val 参数、不访问 test；不宣称跨种子、跨骨干或跨域优势。
- V6.1 的三重控制显示：排序辅助与同帧限额都没有兑现 V6 未达标的 +0.005；限额的净效应为负，路径失败。
- 本结果是本地真实运行产物。方向归属：这是**方向二十一 → V5/V6（方向41线）→ V6.1** 的冻结主干后续读出线第4步，不是独立新方向；方向二十一主判定 `PASS_BEYOND_SALSA_V2B` 不变。
