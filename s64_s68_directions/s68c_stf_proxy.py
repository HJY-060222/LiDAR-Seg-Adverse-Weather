# -*- coding: utf-8 -*-
"""方向三十一 阶段3（实数据代理验证）：s68c_stf_proxy.py

三类预注册代理（STF dense_fog/snow val 帧，无真值，只作一致性与稳定性）：
  A 大平面留出点：地面点按方位角对半切，一半拟合平面、另一半算残差，校正后残差应变小；
  B invalid 点位移一致性：雾回波点（label==20）的预测 Delta_r 应显著大于有效点；
  C 语义稳定性：把校正后的 range 通道喂给冻结 V2b，语义翻转像素比例不得过大。

Go 条件二：至少一类代理改善 且 语义稳定性不退化（翻转 <= 5%）。
代理相互矛盾 -> 停止并写"仅仿真域证据"。
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C           # noqa: E402
import fogsim as F           # noqa: E402

D31 = C.CFG["d31"]


def predict_dr(models, rv, dev):
    """三种子平均的 Delta_r 预测（r*sigmoid 参数化 + 截断于局部自由空间）。"""
    import s68b_rangecorr_train as T
    import torch
    x = T.features(rv)
    out = np.zeros(rv["range"].shape, dtype=np.float32)
    with torch.no_grad():
        for sd in models:
            m = T.build_model().to(dev)
            m.load_state_dict(sd)
            m.eval()
            out += T.predict_delta(m, x, dev)
    out /= max(len(models), 1)
    limit = F.truncation_limit(rv["range"], rv["mask"], margin=float(D31["truncate_margin_m"]))
    return np.clip(out, 0.0, limit)


def apply_to_points(pts, rv, dr):
    """把逐像素 Delta_r 映射到原始点云（point_idx），再沿射线移动。"""
    pidx = rv["point_idx"]
    dr_pt = np.zeros(len(pts), dtype=np.float64)
    m = rv["mask"] & (pidx >= 0) & (pidx < len(pts))
    dr_pt[pidx[m]] = dr[m]
    return F.apply_correction(pts[:, :3], dr_pt), dr_pt


def plane_residual(pts, split_azimuth=True):
    """地面带点：一半拟合平面，另一半算平均绝对残差（米）。"""
    if len(pts) < 200:
        return None
    az = np.arctan2(pts[:, 1], pts[:, 0])
    if split_azimuth:
        a = az < 0
        b = ~a
    else:
        k = len(pts) // 2
        a = np.zeros(len(pts), dtype=bool)
        a[:k] = True
        b = ~a
    if a.sum() < 100 or b.sum() < 100:
        return None
    A = np.stack([pts[a, 0], pts[a, 1], np.ones(a.sum())], axis=1)
    coef, *_ = np.linalg.lstsq(A, pts[a, 2], rcond=None)
    res = np.abs(pts[b, 2] - (coef[0] * pts[b, 0] + coef[1] * pts[b, 1] + coef[2]))
    return float(res.mean())


def main():
    ap = argparse.ArgumentParser(description="方向三十一 阶段3：STF 代理验证")
    ap.add_argument("--root", default=None)
    ap.add_argument("--frames", type=int, default=40)
    args = ap.parse_args()
    C.exp_root(args.root)
    C.stage_banner("方向三十一 阶段3：实数据代理验证")

    d31 = C.out_path("d31")
    sim = C.jload(os.path.join(d31, "eval_sim.json"))
    if sim.get("status") not in ("GO_STAGE2", "NO_GO"):
        C.log("阶段2 未完成（status=%s），先跑 s68b。" % sim.get("status"))
        return
    C.log("阶段2 状态=%s；本阶段仍按预注册采集代理证据（条件一与条件二分开报）" % sim.get("status"))

    import torch
    import s68b_rangecorr_train as T
    dev = C.device()
    models, used_seeds = [], []
    for seed in C.SEEDS:
        p = os.path.join(d31, "head_s%d.pt" % seed)
        if os.path.exists(p):
            models.append(torch.load(p, map_location="cpu", weights_only=True))
            used_seeds.append(seed)
    if not models:
        raise RuntimeError("缺少 Delta_r 头权重，请先跑 s68b")

    model = None
    v2b_status = "ok"
    try:
        model, wsha, v4cfg, A = C.load_v2b(dev)
        v2b_status = "ok"
    except Exception as exc:
        v2b_status = "unavailable"
        C.log("[warn] V2b 不可用（%s），语义稳定性代理 C 判为『未评』，不得当通过" % exc)

    rows = []
    for weather in ("dense_fog", "snow"):
        fids = C.frame_ids(weather, "val")[: int(args.frames)]
        for fid in fids:
            rv = C.read_rv(weather, fid)
            dr = predict_dr(models, rv, dev)
            pts = C.raw_points(weather, fid)
            corr, dr_pt = apply_to_points(pts, rv, dr)
            ground = np.abs(pts[:, 2] + 1.73) < 0.2
            if ground.sum() < 400:
                continue
            res_before = plane_residual(pts[ground, :3])
            res_after = plane_residual(corr[ground])
            invalid = (rv["label"] == C.VOID_LABEL) & rv["mask"]
            m = rv["mask"] & (rv["point_idx"] >= 0) & (rv["point_idx"] < len(pts))
            inv_flag = invalid[m]
            dr_all = dr[m]
            d_inv = float(dr_all[inv_flag].mean()) if inv_flag.any() else float("nan")
            d_val = float(dr_all[(~inv_flag)].mean()) if (~inv_flag).any() else float("nan")
            flip = float("nan")
            if model is not None:
                r2 = rv["range"] - dr
                x = np.stack([np.clip(r2, 0, None), rv["intensity"]]).astype(np.float32)
                lg0 = C.forward_frame(model, C.model_input(rv), dev)
                lg1 = C.forward_frame(model, x, dev)
                p0 = lg0.argmax(0)
                p1 = lg1.argmax(0)
                flip = float((p0[rv["mask"]] != p1[rv["mask"]]).mean())
            rows.append({"weather": weather, "frame_id": fid,
                         "plane_res_before": res_before, "plane_res_after": res_after,
                         "dr_invalid_mean": d_inv, "dr_valid_mean": d_val,
                         "semantic_flip_rate": flip,
                         "mean_dr": float(dr[rv["mask"]].mean())})
        C.log("  %s: 累计 %d 帧" % (weather, len(rows)))

    C.write_csv(os.path.join(d31, "stf_proxy.csv"), rows,
                ["weather", "frame_id", "plane_res_before", "plane_res_after",
                 "dr_invalid_mean", "dr_valid_mean", "semantic_flip_rate", "mean_dr"])

    def agg(key):
        v = np.array([r[key] for r in rows if r[key] is not None and np.isfinite(r[key])],
                     dtype=np.float64)
        return float(v.mean()) if len(v) else None

    plane_b, plane_a = agg("plane_res_before"), agg("plane_res_after")
    proxy_a = bool(plane_b is not None and plane_a is not None and plane_a < plane_b)
    d_inv, d_val = agg("dr_invalid_mean"), agg("dr_valid_mean")
    proxy_b = bool(d_inv is not None and d_val is not None and d_inv > d_val)
    flip = agg("semantic_flip_rate")
    # 三态：True=翻转率达标；False=超阈；None=未评（V2b 不可用/无有效帧），绝不当"通过"
    if v2b_status != "ok" or flip is None:
        stable = None
    else:
        stable = bool(flip <= float(D31["gates"]["semantic_flip_max"]))
    improved = int(proxy_a) + int(proxy_b)
    # 代理 A/B 相互矛盾（一好一坏）时按预注册停止，不得计入改善
    contradiction = bool(proxy_a != proxy_b)
    proxies = {"A_plane_residual_improved": proxy_a, "B_invalid_moves_more": proxy_b,
               "C_semantic_stable": stable, "C_evaluated": stable is not None,
               "A_B_contradiction": contradiction}
    # GO 必须：至少一个代理改善、无矛盾、且语义稳定明确为 True（None/False 都不通过）
    ok_proxy = bool(improved >= int(D31["gates"]["proxy_min_improve"])
                    and not contradiction and stable is True)
    cond1 = (sim.get("status") == "GO_STAGE2")
    # 预注册把"仿真域 MAE"和"实数据代理"列为两条并列 Go 条件：两条都满足才 GO
    status = "GO" if (cond1 and ok_proxy) else "NO_GO"
    reason = ("条件一（仿真域 MAE）%s；代理 A=%s（残差 %.4f -> %.4f m）、B=%s（invalid %.3f vs valid %.3f m）、"
              "C 语义稳定=%s（翻转 %s，V2b=%s）-> 条件二%s"
              % ("满足" if cond1 else "未满足", proxy_a, plane_b or 0, plane_a or 0, proxy_b,
                 d_inv or 0, d_val or 0,
                 "通过" if stable else ("未达" if stable is False else "未评"),
                 C.fmt(flip, 4), v2b_status, "满足" if ok_proxy else "未满足"))
    if contradiction:
        reason += "；代理 A/B 相互矛盾 -> 按预注册停止"
    elif stable is None:
        reason += "；语义稳定性未评（V2b 不可用）不得当通过 -> 不出 GO"
    elif not ok_proxy:
        reason += "；代理未达预注册要求 -> 按预注册写\"仅仿真域证据\""
    res = {"direction": "31", "stage": "stage3_proxy", "status": status, "reason": reason,
           "condition1_sim_mae": cond1, "condition2_proxies": ok_proxy,
           "v2b_status": v2b_status,
           "proxies": proxies, "aggregates": {"plane_res_before": plane_b, "plane_res_after": plane_a,
                                             "dr_invalid_mean": d_inv, "dr_valid_mean": d_val,
                                             "semantic_flip_rate": flip},
           "models_used_seeds": used_seeds, "n_frames": len(rows),
           "note": "STF 无测距真值，本阶段只作代理一致性；主结论仍限仿真域",
           "test_access": "forbidden"}
    C.jdump(os.path.join(d31, "decision_stage3.json"), res)
    C.log("判定：%s —— %s" % (status, reason))


if __name__ == "__main__":
    main()
