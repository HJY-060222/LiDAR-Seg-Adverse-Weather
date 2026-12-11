# -*- coding: utf-8 -*-
"""方向二十九 阶段2（训练与 LOSO）：s66b_seqfp_train.py

浅层 MLP（参数量 <= 0.1M）按序列 LOSO；三条基线：
  prior       : 训练折正类先验（常数分数）
  first_frame : 只用首帧统计训练的同一 MLP（k=1）
  uncertainty : 序列平均预测熵单标量（不训练）
种子 42/123/2024；只输出折外分数，判定在 s66c。
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C           # noqa: E402

D29 = C.CFG["d29"]


def build_mlp(dim):
    import torch.nn as nn
    h = int(D29["model"]["hidden"])
    return nn.Sequential(nn.Linear(dim, h), nn.ReLU(inplace=True),
                         nn.Dropout(float(D29["model"]["dropout"])), nn.Linear(h, 1))


def count_params(m):
    return int(sum(p.numel() for p in m.parameters()))


def fit_fold(Xtr, ytr, Xte, seed, epochs=None):
    import torch
    import torch.nn as nn
    C.seed_everything(seed)
    dim = Xtr.shape[1]
    model = build_mlp(dim)
    if count_params(model) > int(D29["model"]["params_max"]):
        raise RuntimeError("MLP 参数量 %d 超过上限 %d" % (count_params(model), D29["model"]["params_max"]))
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd[sd < 1e-9] = 1.0
    a = (Xtr - mu) / sd
    b = (Xte - mu) / sd
    xa = torch.as_tensor(a, dtype=torch.float32)
    ya = torch.as_tensor(ytr, dtype=torch.float32).view(-1, 1)
    pos = float((ytr == 1).sum())
    neg = float((ytr == 0).sum())
    pw = torch.as_tensor([neg / max(pos, 1.0)], dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.Adam(model.parameters(), lr=float(D29["model"]["lr"]),
                           weight_decay=float(D29["model"]["weight_decay"]))
    ep = int(epochs or D29["model"]["epochs"])
    model.train()
    for _ in range(ep):
        opt.zero_grad(set_to_none=True)
        out = model(xa)
        loss = lossf(out, ya)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        s = torch.sigmoid(model(torch.as_tensor(b, dtype=torch.float32))).cpu().numpy().reshape(-1)
    return s


def main():
    ap = argparse.ArgumentParser(description="方向二十九 阶段2：LOSO 训练")
    ap.add_argument("--root", default=None)
    ap.add_argument("--seeds", default=None)
    args = ap.parse_args()
    C.exp_root(args.root)
    C.stage_banner("方向二十九 阶段2：序列级早期预警 LOSO 训练")

    d = C.out_path("d29")
    z = np.load(os.path.join(d, "features.npz"), allow_pickle=False)
    X, X1, y = z["X"], z["X1"], z["y"].astype(np.int64)
    X5 = z["X5"] if "X5" in z.files else X1
    groups = np.array([str(g) for g in z["groups"]])
    names = [str(n) for n in z["feature_names"]]
    seeds = C.SEEDS if not args.seeds else [int(s) for s in args.seeds.split(",")]
    uniq = sorted(set(groups.tolist()))
    C.log("序列=%d 正类=%d 特征维=%d 种子=%s" % (len(uniq), int(y.sum()), X.shape[1], seeds))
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
            s_model[i] = fit_fold(X[tr], y[tr], X[te], seed)[0]
            s_first[i] = fit_fold(X1[tr], y[tr], X1[te], seed)[0]
            s_k5[i] = fit_fold(X5[tr], y[tr], X5[te], seed)[0]
            s_prior[i] = float(y[tr].mean())
            # 不确定性标量：平均预测熵越高越像高误报序列
            s_unc[i] = float(X[te][0, ent_idx])
        out["model_s%d" % seed] = s_model
        out["first_frame_s%d" % seed] = s_first
        out["prior_s%d" % seed] = s_prior
        out["uncertainty_s%d" % seed] = s_unc
        out["model_k5_s%d" % seed] = s_k5
        ok = np.isfinite(s_model)
        C.log("  seed %4d: OOF 覆盖 %d/%d 序列，模型 AUROC=%.4f（仅记录，判定在 s66c）" %
              (seed, int(ok.sum()), len(uniq), C.auroc(y[ok], s_model[ok])))
    np.savez_compressed(os.path.join(d, "oof_scores.npz"), **out)
    C.jdump(os.path.join(d, "train.json"),
            {"direction": "29", "stage": "stage2_train", "seeds": seeds,
             "n_sequences": len(uniq), "n_positive": int(y.sum()),
             "model": {"hidden": int(D29["model"]["hidden"]), "epochs": int(D29["model"]["epochs"]),
                       "params": count_params(build_mlp(X.shape[1])),
                       "params_max": int(D29["model"]["params_max"])},
             "baselines": ["prior", "first_frame", "uncertainty"],
             "test_access": "forbidden",
             "device": C.device_report()})
    C.log("完成。下一步：python s66c_seqfp_eval.py")


if __name__ == "__main__":
    main()
