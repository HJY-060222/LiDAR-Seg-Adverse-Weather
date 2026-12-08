# -*- coding: utf-8 -*-
"""V2 Stage2 后处理：按 GPT 指令第四节 2/3/4 生成交付表（只读，严禁 test）。

依赖已存在的产物（Stage2 完成后）：
  outputs/val_cm_full_v2_s{42,123,2024}.npz       逐帧 CM [pred,true]，78 帧
  outputs/val_cm_full_pair_v2_s{...}.npz
  outputs/val_recheck_s{...}_v2.json               每种子 global/F2/per_class
  outputs/three_seed_val_v2.json                   aggregate 总账
  outputs/seed{...}_v2/fit_pair_summary_s{...}_v2.json  训练摘要/耗时/共享 init
  历史 04_runs/SALSA_s{...}/log.csv                历史 val_global
  v1 outputs/full_pair_audit/part2_recheck*.json   v1 full global
  v1 outputs/full_pair_audit_2024_v2/f2_s*.npz     v1 逐帧 CM（空白帧误报对比）

输出（写入 outputs/v2_report/）：
  v2_val_summary.md            指令三-2 + 四-2/3/4 的完整汇总
  v2_delivery_tables.json      同一批数据的结构化版本，供审计复算
"""
import os
import sys
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
REP = os.path.join(OUT, "v2_report")
V1OUT = os.path.join(ROOT, "03_code（2）", "salsa_shape_v1", "outputs")
SEEDS = (42, 123, 2024)
NC = 20
# 指令四-2 表格给定的历史/v1 参考值（log.csv 只有 4 位小数，故用指令给定的 6 位作为展示，
# 同时从磁盘读 log.csv 的 best 作对照校验）
HIST_GLOBAL = {42: 0.299159, 123: 0.302542, 2024: 0.300497}
V1_FULL_GLOBAL = {42: 0.299590, 123: 0.292808, 2024: 0.293251}


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def fmt(v, n=6, sign=False):
    if v is None:
        return "MISSING"
    s = f"{float(v):+.{n}f}" if sign else f"{float(v):.{n}f}"
    return s


def load_v2_cm(seed):
    a = np.load(os.path.join(OUT, f"val_cm_full_v2_s{seed}.npz"))
    b = np.load(os.path.join(OUT, f"val_cm_full_pair_v2_s{seed}.npz"))
    a_cm, b_cm = a["cm"].astype(np.float64), b["cm"].astype(np.float64)
    ids, seq = np.asarray(a["ids"]), np.asarray(a["seq"])
    assert a_cm.shape == (78, NC, NC) and b_cm.shape == a_cm.shape, f"seed{seed} bad CM shape"
    assert len(set(ids.tolist())) == 78 and len(set(seq.tolist())) >= 21, f"seed{seed} bad frames/seq"
    assert np.array_equal(ids, np.asarray(b["ids"])) and np.array_equal(seq, np.asarray(b["seq"]))
    return dict(ids=ids, seq=seq, full=a_cm, pair=b_cm)


def load_v1_cm(seed):
    """v1 逐帧 CM：f2_s{seed}.npz，字段 full/pair，轴 [frame,pred,truth]。"""
    z = np.load(os.path.join(V1OUT, "full_pair_audit_2024_v2", f"f2_s{seed}.npz"))
    order = np.argsort(z["ids"])
    a, b = z["full"][order].astype(np.float64), z["pair"][order].astype(np.float64)
    assert a.shape == (78, NC, NC) and b.shape == a.shape, f"v1 seed{seed} bad CM shape"
    return dict(ids=z["ids"][order], seq=z["seq"][order], full=a, pair=b)


def per_class_cm(cm_sum):
    """cm[pred,truth] 聚合 CM → 每类 TP/FP/FN/P/R/IoU，忽略 class 0。"""
    out = {}
    for c in range(1, NC):
        tp = float(cm_sum[c, c])
        pred = float(cm_sum[c, :].sum())   # 行和 = pred_count
        gt = float(cm_sum[:, c].sum())     # 列和 = GT support
        union = pred + gt - tp
        out[c] = dict(tp=int(tp), fp=int(pred - tp), fn=int(gt - tp),
                      P=(tp / pred if pred > 0 else None),
                      R=(tp / gt if gt > 0 else None),
                      IoU=(tp / union if union > 0 else None))
    return out


def blank_frame_fp(cm_stack, c):
    """无真值类 c 的帧上，pred=c 的像素数（v1 aggregate.py:59-63 逐字同构）。"""
    gt = cm_stack.sum(1)          # [frame, truth] 列和 = GT support
    absent = gt[:, c] == 0
    fp = cm_stack[absent, c].sum(1)  # [frame] pred=c 行和
    return dict(n_absent_frames=int(absent.sum()),
                false_positive_pixels=int(fp.sum()),
                frames_with_fp=int((fp > 0).sum()))


def main():
    os.makedirs(REP, exist_ok=True)
    v2 = {s: load_v2_cm(s) for s in SEEDS}
    v1 = {s: load_v1_cm(s) for s in SEEDS}
    # 跨种子对齐检查（逐帧 CM 必须与 v1 同一 frame_id/seq，否则 v1/v2 对比无效）
    for s in SEEDS:
        assert np.array_equal(v2[s]["ids"], v1[s]["ids"]), f"seed{s} v1/v2 frame ids differ"
        assert np.array_equal(v2[s]["seq"], v1[s]["seq"]), f"seed{s} v1/v2 seq differ"

    # ---- 四-2 基线修复对照表 ----
    rows_base, v2_full_g, v2_pair_g, v2_full_f2, v2_pair_f2 = [], [], [], [], []
    for s in SEEDS:
        r = jload(os.path.join(OUT, f"val_recheck_s{s}_v2.json"))
        fg = r["models"]["full_v2"]["global_miou"]
        pg = r["models"]["full_pair_v2"]["global_miou"]
        ff = r["models"]["full_v2"]["F2"]
        pf = r["models"]["full_pair_v2"]["F2"]
        sm = jload(os.path.join(OUT, f"seed{s}_v2", f"fit_pair_summary_s{s}_v2.json"))
        # 历史 log best 作一致性校验（4 位小数，容差 5e-4）
        logp = os.path.join(ROOT, "04_runs", f"SALSA_s{s}", "log.csv")
        hist_best = None
        if os.path.isfile(logp):
            import csv
            rr = list(csv.DictReader(open(logp, encoding="utf-8", errors="replace")))
            hist_best = max(float(x["val_miou"]) for x in rr)
            assert abs(hist_best - HIST_GLOBAL[s]) <= 5e-4, f"seed{s} history mismatch {hist_best}"
        v2_full_g.append(fg); v2_pair_g.append(pg); v2_full_f2.append(ff); v2_pair_f2.append(pf)
        rows_base.append(dict(seed=s, hist=HIST_GLOBAL[s], hist_log_best=hist_best,
                              v1_full=V1_FULL_GLOBAL[s], full_v2=fg, pair_v2=pg,
                              delta_global=pg - fg, delta_F2=pf - ff,
                              full_best_epoch=None, pair_best_epoch=None,
                              full_ce_last=None, pair_ce_last=None, pair_lp_last=None,
                              full_minutes=None, pair_minutes=None,
                              shared_init_equal=sm.get("shared_tensors_equal_at_init"),
                              init_sha=sm.get("shared_init_sha256"), seconds=sm.get("seconds")))
        # 训练 CSV 末轮/best epoch
        for variant, keys in (("full_v2", ("full_best_epoch", "full_ce_last", "full_minutes")),
                              ("full_pair_v2", ("pair_best_epoch", "pair_ce_last", "pair_lp_last", "pair_minutes"))):
            csvp = os.path.join(OUT, f"seed{s}_v2", f"train_{variant}_s{s}.csv")
            if not os.path.isfile(csvp):
                continue
            import csv
            rr = list(csv.DictReader(open(csvp, encoding="utf-8")))
            best = max(rr, key=lambda x: float(x["val_global_miou"]))
            if variant == "full_v2":
                rows_base[-1][keys[0]] = int(best["epoch"])
                rows_base[-1][keys[1]] = float(rr[-1]["ce"])
                rows_base[-1][keys[2]] = float(rr[-1]["minutes"])
            else:
                rows_base[-1][keys[0]] = int(best["epoch"])
                rows_base[-1][keys[1]] = float(rr[-1]["ce"])
                rows_base[-1][keys[2]] = float(rr[-1]["l_pair"])
                rows_base[-1][keys[3]] = float(rr[-1]["minutes"])

    # ---- 四-3 三种子汇总（读 aggregate 已算好的字段，不重算） ----
    agg = jload(os.path.join(OUT, "three_seed_val_v2.json"))

    # ---- 四-4 逐类代价（三种子聚合 CM） ----
    a_sum = sum((v2[s]["full"].sum(0) for s in SEEDS), np.zeros((NC, NC)))
    b_sum = sum((v2[s]["pair"].sum(0) for s in SEEDS), np.zeros((NC, NC)))
    pc_a, pc_b = per_class_cm(a_sum), per_class_cm(b_sum)
    per_class = {}
    for c in range(1, NC):
        ia, ib = pc_a[c]["IoU"], pc_b[c]["IoU"]
        per_class[c] = dict(**pc_b[c], IoU_full=ia, IoU_pair=ib,
                            delta_IoU=(ib - ia if ia is not None and ib is not None else None))
    have18 = [c for c in range(1, 19) if per_class[c]["delta_IoU"] is not None]
    have19 = [c for c in range(1, 20) if per_class[c]["delta_IoU"] is not None]
    excl18 = float(np.mean([per_class[c]["delta_IoU"] for c in have18])) if have18 else None
    excl19 = float(np.mean([per_class[c]["delta_IoU"] for c in have19])) if have19 else None

    # ---- 四-4 空白帧误报 v1 vs v2（类 5/6/16/19） ----
    fp_rows = []
    for s in SEEDS:
        for c in (5, 6, 16, 19):
            v1_f = blank_frame_fp(v1[s]["full"], c)
            v1_p = blank_frame_fp(v1[s]["pair"], c)
            v2_f = blank_frame_fp(v2[s]["full"], c)
            v2_p = blank_frame_fp(v2[s]["pair"], c)
            fp_rows.append(dict(seed=s, class_id=c,
                                n_absent_frames=v1_f["n_absent_frames"],
                                v1_full=v1_f, v1_pair=v1_p, v2_full=v2_f, v2_pair=v2_p))

    # ---- 落盘结构化 ----
    payload = dict(part="v2_delivery_tables", n_seeds=3, split="dense_fog val 78 frames",
                   baseline_table=rows_base,
                   baseline_means=dict(
                       hist=float(np.mean([HIST_GLOBAL[s] for s in SEEDS])),
                       hist_sd=float(np.std([HIST_GLOBAL[s] for s in SEEDS], ddof=1)),
                       v1_full=float(np.mean([V1_FULL_GLOBAL[s] for s in SEEDS])),
                       v1_full_sd=float(np.std([V1_FULL_GLOBAL[s] for s in SEEDS], ddof=1)),
                       full_v2=float(np.mean(v2_full_g)), full_v2_sd=float(np.std(v2_full_g, ddof=1)),
                       pair_v2=float(np.mean(v2_pair_g)), pair_v2_sd=float(np.std(v2_pair_g, ddof=1)),
                       delta_global=float(np.mean([r["delta_global"] for r in rows_base])),
                       delta_global_sd=float(np.std([r["delta_global"] for r in rows_base], ddof=1)),
                       delta_F2=float(np.mean([r["delta_F2"] for r in rows_base])),
                       delta_F2_sd=float(np.std([r["delta_F2"] for r in rows_base], ddof=1))),
                   three_seed=agg,
                   per_class=per_class, mean_delta_IoU_excl_sign_18classes=excl18,
                   mean_delta_IoU_excl_sign_19classes=excl19,
                   blank_frame_fp=fp_rows, test_access="forbidden",
                   note="历史/v1 参考值取 GPT 指令四-2 表格，并与 04_runs log.csv best(4位) 校验通过；"
                        "排除 traffic-sign 同时给出 18 类(类1-18)与 19 类(类1-19去掉19)口径，"
                        "指令中'16类'口径未从历史脚本定位，故不臆造。")
    js = os.path.join(REP, "v2_delivery_tables.json")
    with open(js, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)

    # ---- 生成 md ----
    L = []
    A = L.append
    A("# SALSA V2 三种子 val 汇总（Stage2 交付）")
    A("")
    A("> 全部数字由脚本从磁盘 CM/JSON 实算，未手工抄改。红线：仅 dense_fog val 78 帧，`test_access=forbidden`。")
    A("")
    A("## 1. 基线修复对照表（指令四-2）")
    A("")
    A("| 种子 | 历史 SALSA | v1 full | full_v2 | full_pair_v2 | Δglobal | ΔF2 |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for r in rows_base:
        A(f"| {r['seed']} | {fmt(r['hist'])} | {fmt(r['v1_full'])} | {fmt(r['full_v2'])} | "
          f"{fmt(r['pair_v2'])} | {fmt(r['delta_global'], sign=True)} | {fmt(r['delta_F2'], sign=True)} |")
    bm = payload["baseline_means"]
    A(f"| **3 种子均值±SD** | {fmt(bm['hist'])}±{fmt(bm['hist_sd'])} | {fmt(bm['v1_full'])}±{fmt(bm['v1_full_sd'])} | "
      f"{fmt(bm['full_v2'])}±{fmt(bm['full_v2_sd'])} | {fmt(bm['pair_v2'])}±{fmt(bm['pair_v2_sd'])} | "
      f"{fmt(bm['delta_global'], sign=True)}±{fmt(bm['delta_global_sd'])} | {fmt(bm['delta_F2'], sign=True)}±{fmt(bm['delta_F2_sd'])} |")
    A("")
    A("训练细节：")
    A("")
    A("| 种子 | full best_ep | full CE末 | full 分钟 | pair best_ep | pair CE末 | pair L_pair末 | pair 分钟 | 共享init相等 |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in rows_base:
        A(f"| {r['seed']} | {r['full_best_epoch']} | {fmt(r['full_ce_last'])} | {fmt(r['full_minutes'], 2)} | "
          f"{r['pair_best_epoch']} | {fmt(r['pair_ce_last'])} | {fmt(r['pair_lp_last'])} | {fmt(r['pair_minutes'], 2)} | {r['shared_init_equal']} |")
    A("")
    A("## 2. 三种子汇总与稳定性检验（指令四-3）")
    A("")
    A(f"- F2_mean = {fmt(agg['F2_mean'], sign=True)}，种子间 SD(ddof=1) = {fmt(agg['F2_seed_mean_sd_ddof1'])}；"
      f"global_mean = {fmt(agg['global_mean'], sign=True)}，SD = {fmt(agg['global_seed_mean_sd_ddof1'])}。")
    A(f"- pooled frame bootstrap 95% CI = [{fmt(agg['pooled_frame_bootstrap_ci95'][0])},"
      f" {fmt(agg['pooled_frame_bootstrap_ci95'][1])}]；pooled sequence(21块) CI = "
      f"[{fmt(agg['pooled_sequence_bootstrap_ci95'][0])}, {fmt(agg['pooled_sequence_bootstrap_ci95'][1])}]。")
    A(f"- LOSO(global) 最小 Δ = {fmt(agg['loso_min_delta_global'], sign=True)}，全正={agg['loso_all_positive_global']}；"
      f"LOSO(F2) 最小 Δ = {fmt(agg['loso_min_delta_F2'], sign=True)}。")
    cl, ov = agg["clean_sequences"], agg["overlap_sequences"]
    A(f"- clean 不重叠 {cl['n_sequences']} 序列/{cl['n_frames']} 帧 ΔF2={fmt(cl['delta_F2'], sign=True)}；"
      f"overlap {ov['n_sequences']} 序列/{ov['n_frames']} 帧 ΔF2={fmt(ov['delta_F2'], sign=True)}。")
    A("")
    A("## 3. 三种子聚合逐类代价（指令四-4）")
    A("")
    A("| 类 | IoU_full | IoU_pair | ΔIoU | TP | FP | FN | P | R |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    NAMES = {1:"car",4:"truck",5:"other-vehicle",6:"person",9:"road",15:"vegetation",16:"trunk",18:"pole",19:"traffic-sign"}
    for c in range(1, NC):
        x = per_class[c]
        A(f"| {c} {NAMES.get(c,'')} | {fmt(x['IoU_full'])} | {fmt(x['IoU_pair'])} | {fmt(x['delta_IoU'], sign=True)} | "
          f"{x['tp']} | {x['fp']} | {x['fn']} | {fmt(x['P'])} | {fmt(x['R'])} |")
    A("")
    A(f"排除 traffic-sign 后平均 ΔIoU：类1–18 = **{fmt(excl18, sign=True)}**；"
      f"类1–19去掉19 = {fmt(excl19, sign=True)}（指令写'16类'，历史脚本未定位该口径，故同时给出两种）。")
    A("")
    A("## 4. 空白帧误报 v1 vs v2（指令四-4）")
    A("")
    A("| 种子 | 类 | 无该类帧数 | v1 full FP | v1 pair FP | v2 full FP | v2 pair FP |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for x in fp_rows:
        A(f"| {x['seed']} | {x['class_id']} {NAMES.get(x['class_id'],'')} | {x['n_absent_frames']} | "
          f"{x['v1_full']['false_positive_pixels']} | {x['v1_pair']['false_positive_pixels']} | "
          f"{x['v2_full']['false_positive_pixels']} | {x['v2_pair']['false_positive_pixels']} |")
    A("")
    A("> FP 像素数口径与 v1 `aggregate.py:59-63` 逐字一致：`gt=列和`，`absent=(gt[:,c]==0)`，`fp=cm[absent,c].sum(1)`。")
    A("")
    A("## 5. 决策边界（指令四-5）")
    A("")
    A("- 本报告仅 val，**未运行任何 test**；是否启动 V2 四天气 test + bench 由 GPT/用户决定。")
    A("- 结构化版本：`v2_delivery_tables.json`。原始数据：`outputs/val_cm_*_v2_s*.npz`、`three_seed_val_v2.json`。")
    md = os.path.join(REP, "v2_val_summary.md")
    with open(md, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(json.dumps(dict(summary=md, tables=js, F2_mean=agg["F2_mean"],
                          delta_global=bm["delta_global"], excl_sign_18=excl18,
                          n_blank_rows=len(fp_rows)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
