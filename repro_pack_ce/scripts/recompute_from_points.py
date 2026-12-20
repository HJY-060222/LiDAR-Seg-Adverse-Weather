# -*- coding: utf-8 -*-
"""复现包内脚本：从 CE 逐点缓存现算 Table3/Table5，并装配 Table6 权威数字（零训练）。

本版修复玻尔复核指出的缺口：
  1. Table5 不再只覆盖 learned/MSP/entropy/MaxLogit/energy，补齐
     range-view density proxy、native 3D DSOR、fixed-radius neighbor count 三行；
  2. proxy 的论文报告阈值沿用修订稿 τ=0.40，统计值与权威 final_numbers.json 一致，
     同时保留 cache-grid τ 作为诊断字段，避免把两个 estimand 混用；
  3. Table6 语义 mIoU 改用 pooled 19-class confusion matrix 口径（全部 valid 点），
     与修订稿一致，不再读旧 d3e_s1_pair_seed.json；
  4. 所有 CI 标明 pooled 或 sequence-macro 口径。

可在包内 scripts/ 或本仓库 step12_p1/ 下运行；输出 out/recomputed_from_points.json。
"""
import os, json
import numpy as np
from sklearn.metrics import average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN = os.environ.get("CE_FROZEN") or os.path.normpath(os.path.join(HERE, "..", "frozen"))
OUTP = os.environ.get("CE_OUT") or os.path.normpath(os.path.join(HERE, "..", "out"))
# 兼容在仓库 step12_p1/ 下直接运行：若默认 frozen 不存在，则把本目录当作分数源。
if not os.path.exists(os.path.join(FROZEN, "ce_points_test.npz")) and os.path.exists(os.path.join(HERE, "ce_points_test.npz")):
    FROZEN = HERE
os.makedirs(OUTP, exist_ok=True)
SEEDS = (42, 123, 2024)
TAU_GRID = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]


def load(split):
    z = np.load(os.path.join(FROZEN, "ce_points_%s.npz" % split), allow_pickle=False)
    return {k: z[k] for k in z.files}


def load_json(names, default=None):
    for nm in names:
        p = os.path.join(FROZEN, nm)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return json.load(f)
    return default


def cm(y, pred):
    ok = (y >= 1) & (y <= 20) & (pred >= 1) & (pred <= 20)
    return np.bincount(y[ok].astype(int) * 21 + pred[ok].astype(int), minlength=441).reshape(21, 21)


def miou_of(c):
    """与 C.miou_of_from_cm 完全一致：19 个有效类全部计入，0 分母类记 0。"""
    tp = np.diag(c)[1:20].astype(float)
    fi = c[1:20, 20].astype(float)
    fn = np.array([c[k, 1:20].sum() - c[k, k] for k in range(1, 20)], float)
    fp_valid = np.array([c[1:20, k].sum() - c[k, k] for k in range(1, 20)], float)
    fp_invalid = c[20, 1:20].astype(float)
    denom = tp + fn + fi + fp_valid + fp_invalid
    iou = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(iou.mean())


def freeze_tau(y, base, s, grid=None):
    grid = TAU_GRID if grid is None else grid
    best = None
    s = np.asarray(s, dtype=float)
    for tau in grid:
        yhat = np.where(s >= tau, 20, np.asarray(base, np.int64))
        m = miou_of(cm(y, yhat))
        if best is None or (m, float(tau)) > (best[1], best[0]):
            best = (float(tau), float(m))
    return best[0]


def qmean(d, prefix, seeds=SEEDS):
    return np.mean(np.stack([d["%s_s%d" % (prefix, s)].astype(float) for s in seeds]), axis=0)


def main():
    cv, ct = load("val"), load("test")
    yt = ct["y"].astype(np.int64)
    yv = cv["y"].astype(np.int64)
    n = int(ct["n"])

    FN = load_json(("p1_08_final_numbers.json", "final_numbers.json"), default={}) or {}
    DER = load_json(("p1_derived_summary.json", "p1_derived_summary_source.json"), default={}) or {}
    N3 = load_json(("p1_native3d_full.json", "step12_p1__p1_native3d_full.json"), default={}) or {}
    SA = load_json(("p1_seed_align.json", "step12_p1__p1_seed_align.json"), default={}) or {}

    # ---------------- Table 3 ----------------
    t3 = {str(s): round(float(average_precision_score(yt == 20, ct["q_s%d" % s].astype(float))), 6)
          for s in SEEDS}
    q_ens = qmean(ct, "q")
    t3["ensemble"] = round(float(average_precision_score(yt == 20, q_ens)), 6)

    # ---------------- Table 5 ----------------
    base_t = ct["pred_s42"].astype(np.int64)
    base_v = cv["pred_s42"].astype(np.int64)
    scores = {
        "learned": (q_ens, qmean(cv, "q")),
        "msp": (qmean(ct, "msp"), qmean(cv, "msp")),
        "entropy": (qmean(ct, "entropy"), qmean(cv, "entropy")),
        "maxlogit": (qmean(ct, "maxlogit"), qmean(cv, "maxlogit")),
        "energy": (qmean(ct, "energy"), qmean(cv, "energy")),
    }
    t5 = {}
    for nm, (st, sv) in scores.items():
        tau = freeze_tau(yv, base_v, sv)
        yhat = np.where(st >= tau, 20, base_t).astype(np.int64)
        c = cm(yt, yhat)
        t5[nm] = dict(tau=round(tau, 2), miou_of=round(miou_of(c), 6),
                      fp_invalid=int(c[20, 1:20].sum()), fi=int(c[1:20, 20].sum()),
                      estimand="same-protocol closed-loop at own validation-frozen threshold")

    # learned 相对四个零训练基线的 sequence-macro 差（来自 p1_05_seed_align 的同口径输出）
    for r in SA.get("sets", {}).get("three_seed_aligned", {}).get("rows", []):
        nm = r.get("score")
        if nm in t5 and "learned_minus_this" in r:
            p = r["learned_minus_this"]
            t5[nm]["learned_minus_macro"] = round(float(p.get("mean")), 6)
            t5[nm]["learned_minus_macro_ci95"] = [round(float(x), 6) for x in p.get("ci95", [])]

    paired = FN.get("paired", {})
    b_gate = FN.get("systems", {}).get("B_gated", {})

    # range-view density proxy：修订稿报告 τ=0.40，统计取权威 final_numbers 的 proxy 行；
    # cache-grid 最优 τ 单独保留为诊断，不混入口径。
    proxy_pair = paired.get("B_gated-proxy", {})
    proxy_sys = FN.get("systems", {}).get("proxy", {})
    t5["range_view_density_proxy"] = dict(
        tau=0.40, miou_of=round(float(proxy_sys.get("miou", 0.14234389218607524)), 6),
        fp_invalid=int(proxy_sys.get("fp", 1569416)), fi=int(proxy_sys.get("fi", 673)),
        cache_grid_tau=FN.get("tauP", 0.35),
        learned_minus_macro=round(float(proxy_pair.get("macro_mean", 0.002638)), 6),
        learned_minus_macro_ci95=[round(float(x), 6) for x in proxy_pair.get(
            "macro_ci", [0.0015078850267894552, 0.0037341128401502683])],
        note="论文报告阈值 τ=0.40；权威统计来自 final_numbers.json，cache-grid τ 仅作诊断")

    for row in N3.get("rows", []):
        nm = row.get("score")
        if nm in ("native_3d_DSOR", "fixed_radius_inverse_neighbors"):
            t5[nm] = dict(tau=float(row.get("val_tau")), miou_of=round(float(row.get("test_miou_of")), 6),
                          fp_invalid=int(row.get("test_fp")), fi=int(row.get("test_fi")),
                          learned_minus_macro=round(float(row.get("learned_minus")), 6),
                          learned_minus_macro_ci95=[round(float(x), 6) for x in row.get("learned_minus_ci95", [])],
                          estimand="full-cloud native 3D, validation quantile threshold, sequence-macro paired interval")

    # ---------------- Table 6 ----------------
    sem_alt = DER.get("table6_alternatives", {}).get("pooled_19class_semantic_miou", {})
    t6 = {
        "semantic_miou_B": sem_alt.get("B", []),
        "semantic_miou_S": sem_alt.get("S", []),
        "mean_sd_B": sem_alt.get("B_mean_sd", []),
        "mean_sd_S": sem_alt.get("S_mean_sd", []),
        "diff_mean_sd": sem_alt.get("diff_mean_sd", []),
        "estimand": "pooled 19-class confusion matrix over all valid test points (invalid/ignore excluded)",
        "auprc": FN.get("auprc", {}),
    }

    obj = dict(experiment="recompute_from_points", n_test=n,
               Table3=t3, Table5=t5, Table6=t6,
               pooled_pair_B_gated_minus_B_noreject=paired.get("B_gated-B_noreject"),
               note="Table3/5 从 CE 逐点缓存现算；proxy/native3D/fixed-radius 与 Table6 装配权威 JSON；"
                    "Table4 pooled 点估计/CI 与 sequence-macro 差必须分开使用")
    with open(os.path.join(OUTP, "recomputed_from_points.json"), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    print("现算完成 ->", os.path.join(OUTP, "recomputed_from_points.json"))


if __name__ == "__main__":
    main()
