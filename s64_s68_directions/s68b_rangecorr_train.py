# -*- coding: utf-8 -*-
"""方向三十一 阶段1/2（训练 + 仿真域评估）：s68b_rangecorr_train.py

轻量 1x1 头在 KITTI train 的"晴天 -> 合成雾"对上回归逐点 Delta_r（米），
Delta_r 输出截断于局部自由空间；held-out KITTI 合成雾上评 Delta_r MAE。
种子 42/123/2024；只读 train/val，不读任何真实天气标签。
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C           # noqa: E402
import fogsim as F           # noqa: E402

D31 = C.CFG["d31"]
CH = int(D31["head"]["in_channels"])


def shift(a, dr, dc):
    out = np.zeros_like(a)
    if dr > 0:
        out[dr:, :] = a[:-dr, :]
    elif dr < 0:
        out[:dr, :] = a[-dr:, :]
    else:
        out[:] = a
    return np.roll(out, -dc, axis=1)


def features(rv):
    r = rv["range"].astype(np.float32)
    it = rv["intensity"].astype(np.float32)
    m = rv["mask"].astype(np.float32)
    s1 = np.zeros_like(r)
    s2 = np.zeros_like(r)
    n = np.zeros_like(r)
    for dr in (-2, -1, 0, 1, 2):
        for dc in (-2, -1, 0, 1, 2):
            mv = shift(m, dr, dc)
            rv_ = shift(r, dr, dc)
            s1 += mv * rv_
            s2 += mv * rv_ * rv_
            n += mv
    mu = s1 / np.maximum(n, 1)
    var = np.maximum(s2 / np.maximum(n, 1) - mu ** 2, 0.0)
    # 通道顺序与 config d31.head.in_channels 一致（7）：
    #   0 归一化距离  1 强度  2 局部均值距离  3 局部距离标准差  4 有效邻居数
    #   5 (局部均值-本点)/80  —— 雾回波"陷在表面里"的直接线索
    #   6 本点/局部均值      —— 同上，尺度无关版
    rel = np.clip((mu - r) / 80.0, -1.0, 1.0)
    ratio = np.clip(r / (mu + 1e-3), 0.0, 2.0) / 2.0
    return np.stack([np.clip(r / 80.0, 0, 1.5), np.clip(it, 0, 1), mu / 80.0,
                     np.sqrt(var) / 5.0, n / 25.0, rel, ratio]).astype(np.float32)


def build_model():
    import torch.nn as nn
    h = int(D31["head"]["hidden"])
    return nn.Sequential(nn.Conv2d(CH, h, 1), nn.ReLU(inplace=True),
                         nn.Conv2d(h, h, 1), nn.ReLU(inplace=True),
                         nn.Conv2d(h, 1, 1))


def delta_from_logits(logits, x):
    """Delta_r = r * sigmoid(logit)：天然落在 [0, r]，且不会像 ReLU 那样整层死掉。

    （实测 ReLU 参数化在"97% 目标是 0"的分布下会退化成恒 0，MAE 与零位移基线完全相同。）
    """
    import torch
    r_est = torch.clamp(x[:, 0:1] * 80.0, min=0.0)
    return torch.sigmoid(logits) * r_est


def predict_delta(model, x, dev):
    import torch
    model.eval()
    with torch.no_grad():
        xb = torch.as_tensor(x[None], device=dev)
        return delta_from_logits(model(xb), xb)[0, 0].cpu().numpy()


def make_pair(weather, fid, alpha, level, seed):
    """返回 (features, target Delta_r, mask_keep, degraded rv)。目标只在存活点上有效。"""
    rv = C.read_rv(weather, fid)
    rng = np.random.default_rng(seed)
    out = F.simulate(rng, rv["range"].reshape(-1), rv["intensity"].reshape(-1), alpha * level)
    shape = rv["range"].shape
    keep = out["keep"].reshape(shape) & rv["mask"]
    r_new = np.where(keep, out["range"].reshape(shape), 0.0).astype(np.float32)
    it_new = np.where(keep, out["intensity"].reshape(shape), 0.0).astype(np.float32)
    deg = {"range": r_new, "intensity": it_new, "mask": keep}
    x = features(deg)
    y = np.where(keep, out["delta_r"].reshape(shape), 0.0).astype(np.float32)
    return x, y, keep, deg


def main():
    ap = argparse.ArgumentParser(description="方向三十一 阶段1/2：Delta_r 回归")
    ap.add_argument("--root", default=None)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--frames", type=int, default=None)
    args = ap.parse_args()
    C.exp_root(args.root)
    C.stage_banner("方向三十一 阶段1/2：逐点测距偏差回归与仿真评估")

    alpha, tau, meta = F.fit_alpha_and_tau()
    C.log("alpha=%.4f（train 拟合），tau=%.3f" % (alpha, tau))
    levels = [0.7, 1.0, 1.4][: int(D31["fog"]["levels"])]
    seeds = C.SEEDS if not args.seeds else [int(s) for s in args.seeds.split(",")]
    dev = C.device()
    import torch
    import torch.nn as nn

    tr_frames = []
    per_seq_train = max(1, int(args.frames or D31["train"]["max_frames"]) // len(D31["train"]["seqs"]))
    for seq in D31["train"]["seqs"]:
        ids = C.kitti_frame_ids(seq, "train")
        step = max(1, len(ids) // per_seq_train)
        tr_frames += [("kitti_%s" % seq, f) for f in ids[::step]][:per_seq_train]
    tr_frames = tr_frames[: int(args.frames or D31["train"]["max_frames"])]
    ev_frames = []
    per_seq_eval = max(1, int(D31["eval"]["max_frames"]) // len(D31["eval"]["seqs"]))
    for seq in D31["eval"]["seqs"]:
        ids = C.kitti_frame_ids(seq, "val")
        step = max(1, len(ids) // per_seq_eval)
        ev_frames += [("kitti_%s" % seq, f) for f in ids[::step]][:per_seq_eval]
    ev_frames = ev_frames[: int(D31["eval"]["max_frames"])]
    C.log("训练帧=%d 评估帧=%d 档位=%s" % (len(tr_frames), len(ev_frames), levels))

    results = []
    for seed in seeds:
        C.seed_everything(seed)
        t0 = time.time()
        model = build_model().to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=float(D31["train"]["lr"]),
                               weight_decay=float(D31["train"]["weight_decay"]))
        rng = np.random.default_rng(seed)
        for ep in range(1, int(D31["train"]["epochs"]) + 1):
            model.train()
            order = rng.permutation(len(tr_frames))
            tot, nb = 0.0, 0
            for i in order:
                weather, fid = tr_frames[int(i)]
                lv = levels[int(rng.integers(0, len(levels)))]
                x, y, keep, _ = make_pair(weather, fid, alpha, lv, seed * 1000 + int(fid))
                if keep.sum() < 100:
                    continue
                # 平衡采样：Delta_r>0 的点全用，Delta_r==0 的点只抽 20%，
                # 否则目标里 97% 是 0，L1 会把模型压成恒输出 0（实测 MAE 与零位移基线完全相同）
                pos = keep & (y > 1e-6)
                zero = keep & (y <= 1e-6)
                if pos.sum() == 0:
                    continue
                nz = int(min(zero.sum(), max(500, 0.2 * zero.sum())))
                idxz = np.flatnonzero(zero.reshape(-1))
                pick = rng.choice(len(idxz), size=nz, replace=False)
                sel = pos.copy()
                sel.reshape(-1)[idxz[pick]] = True
                xb = torch.as_tensor(x[None], device=dev)
                yb = torch.as_tensor(y, device=dev)
                kb = torch.as_tensor(sel, device=dev)
                opt.zero_grad(set_to_none=True)
                pred = delta_from_logits(model(xb), xb)[0, 0]
                loss = torch.abs(pred[kb] - yb[kb]).mean()
                loss.backward()
                opt.step()
                tot += float(loss.detach().cpu())
                nb += 1
            C.log("    seed %d epoch %d/%d loss=%.4f" % (seed, ep, int(D31["train"]["epochs"]), tot / max(nb, 1)))
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()},
                   os.path.join(C.out_path("d31"), "head_s%d.pt" % seed))

        # 仿真域评估：held-out 帧、held-out 档位
        mae_model, mae_zero, per_frame = [], [], []
        groups_ev = []
        model.eval()
        with torch.no_grad():
            for (weather, fid) in ev_frames:
                x, y, keep, deg = make_pair(weather, fid, alpha, 1.0, seed * 7 + int(fid))
                if keep.sum() < 100:
                    continue
                pred = predict_delta(model, x, dev)
                limit = F.truncation_limit(deg["range"], deg["mask"], margin=float(D31["truncate_margin_m"]))
                pred = np.clip(pred, 0.0, limit).astype(np.float32)
                e_model = float(np.abs(pred[keep] - y[keep]).mean())
                e_zero = float(np.abs(y[keep]).mean())
                mae_model.append(e_model)
                mae_zero.append(e_zero)
                groups_ev.append(weather)
                per_frame.append({"weather": weather, "frame_id": fid,
                                  "mae_model": e_model, "mae_zero": e_zero,
                                  "mean_delta_r": float(y[keep].mean())})
        m = float(np.mean(mae_model)) if mae_model else float("nan")
        z = float(np.mean(mae_zero)) if mae_zero else float("nan")
        red = 1.0 - m / z if z > 0 else float("nan")
        paired = C.boot_paired_mean_delta(np.array(mae_model), np.array(mae_zero),
                                          np.array(groups_ev)) if len(mae_model) > 5 else None
        results.append({"seed": seed, "mae_model": m, "mae_zero": z,
                        "mae_relative_reduction": red,
                        "paired_delta_mae": paired,
                        "n_frames": len(mae_model), "seconds": round(time.time() - t0, 1)})
        C.log("  seed %4d: MAE=%.4f m（零位移基线 %.4f）下降 %.2f%% 配对CI上界 %s (%.0fs)" %
              (seed, m, z, 100 * red,
               C.fmt(paired["hi"]) if paired else "NA", time.time() - t0))
        C.write_csv(os.path.join(C.out_path("d31"), "eval_s%d.csv" % seed), per_frame,
                    ["weather", "frame_id", "mae_model", "mae_zero", "mean_delta_r"])

    reds = [r["mae_relative_reduction"] for r in results]
    mean_red = float(np.nanmean(reds))
    gate = float(D31["gates"]["mae_reduction"])
    cis_ok = all(r["paired_delta_mae"] is not None and r["paired_delta_mae"]["hi"] < 0
                 for r in results)
    status = "GO_STAGE2" if (mean_red >= gate and all(r > 0 for r in reds) and cis_ok) else "NO_GO"
    reason = ("仿真域 Delta_r MAE 相对零位移基线平均下降 %.2f%%（逐种子 %s），门槛 %.0f%%，"
              "配对 95%% CI 上界<0：%s"
              % (100 * mean_red, [C.fmt(100 * r, 1) for r in reds], 100 * gate, cis_ok))
    if status != "GO_STAGE2":
        reason += " -> 未达标，按预注册不再进入实数据代理追逐阳性"
    res = {"direction": "31", "stage": "stage1_2_train_eval", "status": status, "reason": reason,
           "alpha": alpha, "levels": levels, "per_seed": results,
           "gate": {"mae_reduction": gate, "mean_reduction": mean_red, "passed": status == "GO_STAGE2"},
           "train_frames": len(tr_frames), "eval_frames": len(ev_frames),
           "known_limitation": (
               "Δr=r·sigmoid(logit) 以测量距离 r 为上界；对『雾回波很近但真实表面很远』的样本"
               "（Δr>r_meas）结构上欠预测，这类点在仿真集中约占 1%。该局限经独立审计发现，"
               "已如实登记，不通过改参数化追阳性；换参数化须解冻预注册并重算。"),
           "prereg_sha256": C.prereg_sha("v31"),
           "test_access": "forbidden", "device": C.device_report()}
    C.jdump(os.path.join(C.out_path("d31"), "eval_sim.json"), res)
    C.jdump(os.path.join(C.out_path("d31"), "decision_stage2.json"), res)
    C.log("判定：%s —— %s" % (status, reason))
    if status == "GO_STAGE2":
        C.log("下一步：python s68c_stf_proxy.py")


if __name__ == "__main__":
    main()
