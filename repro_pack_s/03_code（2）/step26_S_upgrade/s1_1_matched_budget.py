# -*- coding: utf-8 -*-
"""S1-1 同拒绝预算公平对比（原 B1；零训练，CPU 向量化约 10 秒）。

动机：既有参考分数（MSP/Entropy/MaxLogit/Energy/density）因验证集冻结阈值高，
在测试集仅拒 0–307 个点，而学习分数拒 830,701 点（12.04%）。审稿人易质疑
"只靠删更多点"。本脚本强迫所有分数在相同测试拒点预算 N 下 top-N 拒点，
检验学习分数的排序纯度与有效点保护能力是否仍显著优于常规不确定性。

口径（已在既有 ce_points_test.npz 上实算验证，换 T1 主模型后只改 --points）：
  - q_ens = 三 seed 平均 q = softmax(dec)[1]；在验证集冻结 τ=0.60 下拒 N=830,701 点。
  - 全部 npz 分数已是 "分数越大越该拒绝" 的风险方向，top-N 一律 argpartition(-s, N) 降序取；
    不对 MSP 再取反，也不去掉 MaxLogit/Energy 的负号。
  - 主口径：三 seed 平均分数 + seed-42 语义底图 pred_s42；19 有效类 mIoU_OF
    （类 3 分母为 0 记 0 并计入 19 类均值，复用 C.miou_of_from_cm）。
  - 配对 CI：74 序列块成块 bootstrap（seed=20261215, 10000 次），由未四舍五入值计算。

用法：
  python s1_1_matched_budget.py
  python s1_1_matched_budget.py --points <T1 同构逐点缓存.npz> --out-name s1_1_matched_budget_T1.json
"""
import os
import argparse
import numpy as np
import s26_common as X

RULES = [
    "S1-1 同预算公平对比: post-hoc top-N 诊断, 不冒充验证集冻结规则; 学习分数在验证集冻结 tau 下评估",
    "所有 npz 分数已是 risk 方向(越大越该拒), top-N 降序 np.argpartition(-s, N), 不对 MSP 取反/不去负号",
    "主口径=三 seed 平均分数 + seed-42 语义底图 pred_s42; 19 有效类 mIoU_OF, 类3分母0记0计入均值",
    "N_REJ = 学习分数在验证集冻结 tau 下的测试拒点数(既有 LiteUNet=830701, 12.04%); 换 T1 后按新 tau 重算",
    "配对差 CI = 74 序列块成块 bootstrap(seed=20261215, 10000 次), 由未四舍五入值计算",
    "阴性/CI 跨零如实报; 不挑种子不挑预算; 预先冻结规则再统计",
]

SCORES = ("msp", "entropy", "maxlogit", "energy", "density")


def per_seq_cms(inv_seq, n_seq, y, base, gate):
    """返回 no-reject 与门控后两套逐序列 21x21 混淆矩阵。"""
    ok = (y >= 1) & (y <= 20)
    yhat = np.where(gate, 20, base).astype(np.int64)
    C0 = np.bincount(inv_seq[ok] * 441 + (y[ok] * 21 + base[ok]),
                     minlength=n_seq * 441).reshape(n_seq, 21, 21)
    C1 = np.bincount(inv_seq[ok] * 441 + (y[ok] * 21 + yhat[ok]),
                     minlength=n_seq * 441).reshape(n_seq, 21, 21)
    return C0, C1


def miou_batch(C):
    """逐(批次)混淆矩阵 → mIoU_OF 数组(19 类均值, 0 分母记 0)。"""
    tp = np.diagonal(C, axis1=1, axis2=2)[:, 1:20].astype(float)
    fi = C[:, 1:20, 20].astype(float)
    fn = C[:, 1:20, 1:20].sum(axis=2) - tp
    fpc = C[:, 1:20, 1:20].sum(axis=1) - tp
    fp_inv = C[:, 20, 1:20].astype(float)
    den = tp + fn + fi + fpc + fp_inv
    return np.where(den > 0, tp / np.where(den > 0, den, 1.0), 0.0).mean(axis=1)


def decompose(C):
    """单个 21x21 混淆矩阵 → mIoU_OF / FP_invalid / FI / invalid_suppression。
    C 来自 np.bincount（int64），miou_of_from_cm 内部用 np.zeros_like(tp) 作除法缓冲，
    故须先转 float64，否则触发 ufunc output casting 错误。"""
    C = np.asarray(C, dtype=np.float64)
    r = X.C().miou_of_from_cm(C)
    n_inv = float((C[20, :].sum()))
    return dict(miou_of=float(r["miou_of"]), fp_invalid=float(r["n_fp_invalid"]),
                fi=float(r["n_fi"]),
                invalid_suppression=float(1.0 - r["n_fp_invalid"] / n_inv) if n_inv > 0 else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default=None, help="同构逐点缓存 npz；默认既有 ce_points_test.npz")
    ap.add_argument("--tau", type=float, default=0.60, help="学习分数在验证集冻结的阈值")
    ap.add_argument("--n-rej", type=int, default=None, help="覆盖拒点预算；默认取学习分数在 tau 下的拒点数")
    ap.add_argument("--out-name", default="s1_1_matched_budget.json")
    ap.add_argument("--model-tag", default="LiteUNet-B-mask-CE", help="标注主模型口径")
    a = ap.parse_args()

    sha, prereg = X.freeze("s1_1_matched_budget_" + a.model_tag, RULES)
    d = X.load_cache("test", a.points)
    X.require_cache_keys(d, ["y", "seq", "pred_s42"] + ["q_s%d" % s for s in X.SEEDS]
                         + ["%s_s%d" % (k, s) for k in SCORES for s in X.SEEDS], "S1-1")

    y, seq, base = d["y"].astype(np.int64), d["seq"].astype(np.int64), d["pred_s42"].astype(np.int64)
    useqs, inv_seq = np.unique(seq, return_inverse=True)
    n_seq = len(useqs)
    q_ens = X.qmean(d, "q")
    gate_learned = q_ens >= a.tau
    N_REJ = a.n_rej if a.n_rej is not None else int(gate_learned.sum())
    if a.n_rej is None and a.tau == 0.60 and a.model_tag == "LiteUNet-B-mask-CE":
        # 既有主协议锚点断言：防止读错缓存或点序错位
        assert n_seq == 74 and int((y == 20).sum()) == 1569428
        assert N_REJ == 830701, "既有主协议 N_REJ 应为 830701，实际 %d" % N_REJ
        assert round(decompose(X.C().miou_of_cm(y, base))["miou_of"], 6) == 0.142351

    rng = np.random.default_rng(X.BOOT_SEED)
    idx = rng.integers(0, n_seq, size=(10000, n_seq))
    C0, CL = per_seq_cms(inv_seq, n_seq, y, base, gate_learned)
    L_pool = miou_batch(CL[idx].sum(1))
    d_main = L_pool - miou_batch(C0[idx].sum(1))
    main_ci = X.seq_boot_paired(d_main)  # 既有主协议锚点 [0.003820, 0.007899]

    m0 = decompose(C0.sum(0))["miou_of"]
    learned = decompose(CL.sum(0, keepdims=True)[0])
    learned.update(rejected=N_REJ, budget_frac=float(N_REJ / len(y)),
                   delta_vs_no_reject=float(learned["miou_of"] - m0))
    rows = {"Learned q (val-frozen tau=%.2f)" % a.tau: learned}
    ci_rows = {}
    for nm in SCORES:
        s = X.qmean(d, nm)
        gate = np.zeros(len(y), dtype=bool)
        gate[np.argpartition(-s, N_REJ)[:N_REJ]] = True
        _, CB = per_seq_cms(inv_seq, n_seq, y, base, gate)
        r = decompose(CB.sum(0, keepdims=True)[0])
        r["rejected"] = N_REJ
        r["budget_frac"] = learned["budget_frac"]
        r["delta_vs_no_reject"] = float(r["miou_of"] - m0)
        rows[nm + " (top-N post-hoc)"] = r
        diff = L_pool - miou_batch(CB[idx].sum(1))
        ci_rows[nm] = dict(mean=float(diff.mean()), ci95=X.seq_boot_paired(diff),
                           learned_minus_score=float(diff.mean()),
                           significant_positive=bool(X.seq_boot_paired(diff)[0] > 0))

    obj = dict(experiment="s1_1_matched_budget", model_tag=a.model_tag, prereg_sha=sha,
               points_source=os.path.basename(a.points or X.cache_path("test")),
               n_rej=N_REJ, budget_frac=learned["budget_frac"], tau_learned=a.tau,
               n_points=int(len(y)), n_seq=n_seq, n_invalid=int((y == 20).sum()),
               no_reject_miou_of=decompose(C0.sum(0))["miou_of"],
               learned_pooled_ci=main_ci,
               table=rows, paired_ci_learned_minus_score=ci_rows,
               note="post-hoc top-N 诊断; 基线按相同拒点预算排序取 top-N; 学习分数在验证集冻结 tau",
               boundary="WADS/跨天气标签语义不等价; 本表仅 SemanticSTF snow test, 不改测试冻结阈值")
    p = X.jdump(a.out_name, obj)
    print("S1-1 完成 ->", p)
    print("  no-reject mIoU_OF =", obj["no_reject_miou_of"], "learned CI =", main_ci)
    for nm, r in ci_rows.items():
        print("  %-8s learned-score = %+.6f [%+.6f, %+.6f]" % (nm, r["mean"], *r["ci95"]))


if __name__ == "__main__":
    main()
