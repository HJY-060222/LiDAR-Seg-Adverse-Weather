# -*- coding: utf-8 -*-
"""方向29 功效补足 阶段2：合并序列上的 LOSO 训练（复用 s66b 口径）。

MLP(参数<=0.1M) 按合并序列 LOSO；三基线 prior/first_frame/uncertainty；三种子。
只输出折外分数，判定在 eval.py。
"""
import argparse
import os
import sys

import numpy as np

import dr_common as R

SIBLING = os.path.join(os.path.dirname(R.HERE), "s64_s68_directions")
sys.path.insert(0, SIBLING)
import s66b_seqfp_train as T  # noqa: E402  复用 fit_fold / build_mlp / count_params


def main():
    ap = argparse.ArgumentParser(description="方向29 功效补足：合并序列 LOSO 训练")
    ap.add_argument("--root", default=None)
    args = ap.parse_args()
    R.exp_root(args.root)
    R.stage_banner("方向29 功效补足：合并序列 LOSO 训练")
    R.assert_config_frozen("v29_power")

    z = np.load(R.out_path("features.npz"), allow_pickle=False)
    X, X1, y = z["X"], z["X1"], z["y"].astype(np.int64)
    X5 = z["X5"] if "X5" in z.files else X1
    groups = np.array([str(g) for g in z["groups"]])
    names = [str(n) for n in z["feature_names"]]
    seeds = R.SEEDS
    uniq = sorted(set(groups.tolist()))
    R.log("合并序列=%d 正类=%d 特征维=%d 种子=%s" % (len(uniq), int(y.sum()), X.shape[1], seeds))
    if len(np.unique(y)) < 2:
        raise RuntimeError("只有一个类别，LOSO AUROC 无定义；停止")

    ent_idx = names.index("entropy_mean")
    out = {"seeds": seeds, "groups": uniq, "y": y}
    for seed in seeds:
        s_model = np.full(len(uniq), np.nan)
        s_first = np.full(len(uniq), np.nan)
        s_prior = np.full(len(uniq), np.nan)
        s_unc = np.full(len(uniq), np.nan)
        s_k5 = np.full(len(uniq), np.nan)
        for i, seq in enumerate(uniq):
            te = groups == seq
            tr = ~te
            if len(np.unique(y[tr])) < 2:
                continue
            s_model[i] = T.fit_fold(X[tr], y[tr], X[te], seed)[0]
            s_first[i] = T.fit_fold(X1[tr], y[tr], X1[te], seed)[0]
            s_k5[i] = T.fit_fold(X5[tr], y[tr], X5[te], seed)[0]
            s_prior[i] = float(y[tr].mean())
            s_unc[i] = float(X[te][0, ent_idx])
        out["model_s%d" % seed] = s_model
        out["first_frame_s%d" % seed] = s_first
        out["prior_s%d" % seed] = s_prior
        out["uncertainty_s%d" % seed] = s_unc
        out["model_k5_s%d" % seed] = s_k5
        ok = np.isfinite(s_model)
        R.log("  seed %4d: OOF 覆盖 %d/%d，AUROC=%.4f（仅记录）" %
              (seed, int(ok.sum()), len(uniq), R.auroc(y[ok], s_model[ok])))
    np.savez_compressed(R.out_path("oof_scores.npz"), **out)
    R.jdump(R.out_path("train.json"),
            {"direction": "29", "stage": "stage2_train_power", "seeds": seeds,
             "n_sequences": len(uniq), "n_positive": int(y.sum()),
             "model": {"hidden": int(R.CFGD29["model"]["hidden"]),
                       "epochs": int(R.CFGD29["model"]["epochs"]),
                       "params": T.count_params(T.build_mlp(X.shape[1])),
                       "params_max": int(R.CFGD29["model"]["params_max"])},
             "baselines": ["prior", "first_frame", "uncertainty"],
             "test_access": "forbidden", "device": R.device_report()})
    R.log("完成。下一步：python eval.py")


if __name__ == "__main__":
    main()
