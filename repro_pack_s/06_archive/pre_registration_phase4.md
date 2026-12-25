# 方向四预注册（阶段4 冻结版）

> 状态：**待冻结**（s47 确认前必须填好并 SHA-256 封存）。
> 依据：玻尔 2026-12-04 阶段 0–6；s42 的 snow_split_v2；s44 的训练头；s45 的校准阈值。

## 唯一主要假设
在雪天确认集、things 覆盖率 C_T=90% 时，D-invalid 的残余 things-to-stuff 误判率低于开发集预先选定的最佳基线。

## 主要终点
Δr = r_T→S(D-invalid) − r_T→S(best baseline)。负值表示 D-invalid 更优。

## 三档判定
1. **stat_and_engineering**：配对 bootstrap 95%CI 上限 < 0，且点估计 Δr ≤ −3 个百分点。
2. **stat_only**：CI 上限 < 0，但 Δr > −3 个百分点（正文写小效应）。
3. **negative**：点估计不利或 CI 跨零（停止安全主线）。

## 冻结项
- 模型：s44 的 D-invalid / D-correctness / invalid20（种子 42/123）。
- 阈值：s45 在校准集按 C_T=90% 定的阈值（不得在确认集上重调）。
- 基线：开发集选定的最佳基线（msp 或 ent）。
- 指标：Δr、AUPRC、recall@5%FPR、things 保留率、person/bicycle 覆盖率、正确 things 保留率、拦截召回。
- 统计：帧级或序列块 bootstrap 10,000 次、ddof=1、Holm 校正。

## 确认集
- 必须来自**未参与建模/调参**的新数据：s39/s40 已用全部 snow 帧（460/78/156），现有数据不存在独立确认集。
- 确认集只评一次。
- 若确认集为空，s47 必须报错，不得用 dev 冒充确认。

## 冻结记录（冻结时填写）
- 冻结时间：______
- 本文件 SHA-256：______
- 关联 s42 的 snow_split_v2.json SHA-256：______
- 关联 s45 的 safety_summary.json SHA-256：______
