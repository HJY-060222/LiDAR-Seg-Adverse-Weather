# -*- coding: utf-8 -*-
"""方向三十 阶段1（逐点可信度头训练）：s67a_reliability_train.py

监督（预注册）：
  负样本 = 原始标签 20（invalid 回波）；
  弱正样本 = 有效回波且落在局部几何一致的大平面上（5x5 窗口全有效、局部距离标准差 <= 0.15 m）；
  其余有效点不进损失（几何上说不清，不硬塞标签）。

输入只用手工特征（range、intensity、局部密度、ring、局部距离梯度、邻域强度差），
不含任何标签信息；头是 1x1 卷积，参数量极小。种子 42/123/2024，仅 train/val。
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C           # noqa: E402
import wicp as WI            # noqa: E402

D30 = C.CFG["d30"]
H, W = C.H, C.W


def _shift(a, dr, dc):
    """行不环绕、列环绕的平移取样（越界行填 0）。"""
    out = np.zeros_like(a)
    if dr > 0:
        out[dr:, :] = a[:-dr, :]
    elif dr < 0:
        out[:dr, :] = a[-dr:, :]
    else:
        out[:] = a
    return np.roll(out, -dc, axis=1)


def features(rv):
    """(6,H,W) 手工特征。"""
    r = rv["range"].astype(np.float32)
    it = rv["intensity"].astype(np.float32)
    m = rv["mask"]
    rows = np.arange(H, dtype=np.float32)[:, None]
    ring = np.broadcast_to((H - 1 - rows) / float(H - 1), (H, W))
    dens = np.zeros((H, W), dtype=np.float32)
    cnt = np.zeros((H, W), dtype=np.float32)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            dens += _shift(m.astype(np.float32), dr, dc)
    cnt = dens / 9.0
    grad = np.zeros((H, W), dtype=np.float32)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        rn = _shift(r, dr, dc)
        mn = _shift(m.astype(np.float32), dr, dc) > 0.5
        d = np.abs(r - rn)
        grad = np.maximum(grad, np.where(mn & m, d, 0.0))
    mean4 = np.zeros((H, W), dtype=np.float32)
    n4 = np.zeros((H, W), dtype=np.float32)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        mean4 += np.where(_shift(m.astype(np.float32), dr, dc) > 0.5, _shift(it, dr, dc), 0.0)
        n4 += (_shift(m.astype(np.float32), dr, dc) > 0.5)
    itdiff = np.abs(it - np.where(n4 > 0, mean4 / np.maximum(n4, 1), it))
    feats = np.stack([
        np.clip(r / 80.0, 0, 1.5),
        np.clip(it, 0, 1),
        cnt,
        ring,
        np.clip(grad / 5.0, 0, 1),
        np.clip(itdiff, 0, 1),
    ]).astype(np.float32)
    return feats


def labels(rv, planar_std, min_neighbors=2):
    """返回 y：1=弱正（局部几何一致的大平面点），0=invalid 负样本，-1=不进损失。

    平面性判据（按 STF 距离图的稀疏度设计）：STF 一帧只有约 40% 像素有回波，
    要求 3x3 全有效几乎不存在（实测一帧只有 3 个像素满足），所以只要求"轴向邻居"
    （同行左右、同列上下，方位角环绕）里至少 min_neighbors 个有效，且本点到这些邻居
    距离中位数的偏差 <= max(planar_std, 2%*r)——容差随距离放宽，因为同一平面在斜入射
    时相邻 beam 的距离差本身随距离增长。
    """
    m = rv["mask"]
    lab = rv["label"]
    r = rv["range"].astype(np.float64)
    nb = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        mv = _shift(m.astype(np.float64), dr, dc) > 0.5
        nb.append(np.where(mv, _shift(r, dr, dc), np.nan))
    win = np.stack(nb, axis=0)
    cnt = np.sum(~np.isnan(win), axis=0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(win, axis=0)
    dev = np.abs(r - med)
    tol = np.maximum(float(planar_std), 0.02 * np.where(m, r, 0.0))
    weak_pos = m & (cnt >= int(min_neighbors)) & np.isfinite(med) & (dev <= tol)
    neg = (lab == C.VOID_LABEL)
    y = np.full((H, W), -1, dtype=np.int8)
    y[weak_pos & ~neg] = 1
    y[neg] = 0
    return y


def build_model():
    import torch.nn as nn

    h = int(D30["head"]["hidden"])
    return nn.Sequential(
        nn.Conv2d(len(D30["features"]), h, 1), nn.ReLU(inplace=True),
        nn.Conv2d(h, h, 1), nn.ReLU(inplace=True),
        nn.Conv2d(h, 1, 1),
    )


def predict(weights, rv, dev):
    import torch
    model = build_model().to(dev)
    model.load_state_dict(weights)
    model.eval()
    x = torch.as_tensor(features(rv)[None], device=dev)
    with torch.no_grad():
        return torch.sigmoid(model(x))[0, 0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description="方向三十 阶段1：逐点可信度头训练")
    ap.add_argument("--root", default=None)
    ap.add_argument("--seeds", default=None)
    args = ap.parse_args()
    C.exp_root(args.root)
    C.stage_banner("方向三十 阶段1：逐点量测可信度头")

    prereg, prereg_sha = C.freeze_prereg("v30", [
        "# 预注册：方向三十 恶劣天气逐点量测可信度加权的帧间配准",
        "",
        "假设：invalid/低可信度点对配准有害，显式降权优于无权重，也优于纯滤除（滤除会一并删掉有效约束点）。",
        "监督：STF invalid 标注（标签 20）为负；局部几何一致的大平面点为弱正"
        "（轴向邻居>=%d 个有效，且与邻居距离中位数偏差<=max(%.2f m, 2%%*r)）；其余不进损失。"
        % (int(D30["head"]["planar_min_valid"]), float(D30["head"]["planar_std_m"])),
        "阶段0 门控：NumPy SVD 加权 ICP 自实现，单测 >=10 项全过才开始实验（s25 口径：单测不过不训练）。",
        "唯一主终点：KITTI 00-10 位姿真值 + 物理雾增广下的 RPE 平移漂移（m/m）。",
        "对照：无权重 ICP、DSOR 滤除+ICP、强度阈值+ICP；配对帧级 bootstrap，主要比较 Holm 校正。",
        "Go：RPE 相对最优基线配对下降 >= %.0f%% 且 95%% CI 下界>0。" % (100 * float(D30["gates"]["rpe_reduction"])),
        "主结论限仿真基准；STF 实数据只给一致性描述（无位姿真值），不进 Go 判据，不外推整车定位安全。",
        "阴性：与滤除基线无差异即写\"权重不优于滤除\"并停止。",
    ])
    C.log("预注册冻结：%s" % os.path.basename(prereg))

    # 阶段0 实现门控：ICP 单测全过才允许训练（s25 口径）
    cases = WI.selftest()
    passed = all(c["passed"] for c in cases)
    C.jdump(C.out_path("d30", "icp_selftest.json"),
            {"status": "OK" if passed else "FAIL",
             "reason": "加权 ICP 单测门控通过" if passed else "加权 ICP 单测未全过",
             "metrics": {"passed": passed, "n_cases": len(cases), "cases": cases},
             "test_access": "forbidden"})
    if not passed:
        raise RuntimeError("ICP 单测未全过（%d/%d），按 s25 口径不得开始训练" %
                           (sum(1 for c in cases if c["passed"]), len(cases)))
    C.log("ICP 单测门控：%d/%d 通过" % (len(cases), len(cases)))

    dev = C.device()
    seeds = C.SEEDS if not args.seeds else [int(s) for s in args.seeds.split(",")]
    n_frames = int(D30["head"]["frames_per_weather"])
    tr = []
    for weather in ("dense_fog", "snow"):
        fids = C.frame_ids(weather, "train")
        step = max(1, len(fids) // n_frames)
        tr += [(weather, f) for f in fids[::step][:n_frames]]
    va = []
    for weather in ("dense_fog", "snow"):
        fids = C.frame_ids(weather, "val")
        step = max(1, len(fids) // 30)
        va += [(weather, f) for f in fids[::step][:30]]
    C.log("训练帧=%d 验证帧=%d" % (len(tr), len(va)))

    cache_tr = [_prep(*x) for x in tr]
    cache_va = [_prep(*x) for x in va]
    pos = float(sum(c[2] for c in cache_tr))
    neg = float(sum(c[3] for c in cache_tr))
    C.log("弱正像素=%.0f invalid像素=%.0f（比例 %.1f:1）" % (pos, neg, neg / max(pos, 1)))

    import torch
    import torch.nn as nn
    results = []
    neg_ratio = 5.0   # 每帧负样本上限 = max(200, 5*弱正数)；平衡采样，避免 3000:1 把损失压成常数
    for seed in seeds:
        C.seed_everything(seed)
        t0 = time.time()
        model = build_model().to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=float(D30["head"]["lr"]),
                               weight_decay=1e-4)
        lossf = nn.BCEWithLogitsLoss(reduction="sum")
        best = {"auc": -1.0, "state": None}
        for ep in range(1, int(D30["head"]["epochs"]) + 1):
            model.train()
            order = np.random.default_rng(seed + ep).permutation(len(cache_tr))
            for i in order:
                x, y = cache_tr[int(i)][0], cache_tr[int(i)][1]
                pos = y == 1
                neg = y == 0
                n_pos, n_neg = int(pos.sum()), int(neg.sum())
                if n_pos == 0 or n_neg == 0:
                    continue
                sel = pos.copy()
                k = int(min(n_neg, max(200, neg_ratio * n_pos)))
                idx = np.flatnonzero(neg.reshape(-1))
                pick = np.random.default_rng(seed + ep + int(i)).choice(len(idx), size=k, replace=False)
                sel.reshape(-1)[idx[pick]] = True
                if sel.sum() < 10:
                    continue
                xb = torch.as_tensor(x[None], device=dev)
                # 注意：这里必须用标签 y(0/1) 而不是选择掩码 sel，否则目标恒为 1、模型只会学常数
                tgt = torch.as_tensor((y[sel] == 1).astype(np.float32), device=dev)
                opt.zero_grad(set_to_none=True)
                out = model(xb)[0, 0]
                loss = lossf(out[sel], tgt) / float(sel.sum())
                loss.backward()
                opt.step()
            auc = _val_auc(model, cache_va, dev)
            if auc > best["auc"]:
                best = {"auc": float(auc), "state": {k: v.detach().cpu().clone()
                                                     for k, v in model.state_dict().items()}}
        if best["state"] is None:
            best["state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        torch.save(best["state"], C.out_path("d30", "head_s%d.pt" % seed))
        results.append({"seed": seed, "val_auc": best["auc"],
                        "params": int(sum(p.numel() for p in model.parameters())),
                        "seconds": round(time.time() - t0, 1)})
        C.log("  seed %4d: val_AUC=%.4f params=%d (%.0fs)" %
              (seed, best["auc"], results[-1]["params"], results[-1]["seconds"]))

    C.jdump(C.out_path("d30", "train.json"),
            {"direction": "30", "stage": "stage1_head", "per_seed": results,
             "val_auc": C.mean_pm_sd([r["val_auc"] for r in results]),
             "features": D30["features"], "train_frames": len(tr), "val_frames": len(va),
             "pos_pixels": pos, "neg_pixels": neg,
             "prereg_sha256": prereg_sha, "test_access": "forbidden",
             "device": C.device_report()})
    C.log("完成。下一步：python s67b_weighted_icp_eval.py")


def _prep(weather, fid):
    rv = C.read_rv(weather, fid)
    x = features(rv)
    y = labels(rv, float(D30["head"]["planar_std_m"]), int(D30["head"]["planar_min_valid"]))
    return x, y, int((y == 1).sum()), int((y == 0).sum())


def _val_auc(model, cache, dev):
    import torch
    model.eval()
    ys, ss = [], []
    with torch.no_grad():
        for x, y, _, _ in cache:
            sel = y >= 0
            if not sel.any():
                continue
            out = torch.sigmoid(model(torch.as_tensor(x[None], device=dev))[0, 0]).cpu().numpy()
            ys.append(y[sel])
            ss.append(out[sel])
    if not ys:
        return float("nan")
    return C.auroc(np.concatenate(ys), np.concatenate(ss))


if __name__ == "__main__":
    main()
