# -*- coding: utf-8 -*-
"""方向三十 阶段3（实数据次要证据）：s67c_stf_consistency.py

STF 无位姿真值，本阶段只做描述性一致性检查（预注册：不进 Go 判据、不作性能断言）：
  * 相邻可用帧对的 ICP 适应度与相对位姿步长；
  * 同一序列内"步长稳定性"（CV = 标准差/均值）加权 vs 无权重；
  * 权重与残差的关系（平均权重低的帧对是否 rmse 更大）。
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C           # noqa: E402
import wicp as W             # noqa: E402

D30 = C.CFG["d30"]
FOV_UP, FOV_DOWN = 3.0, -25.0


def unproject(range_img, mask):
    H, W_ = range_img.shape
    el = np.deg2rad(FOV_UP) - (np.arange(H) + 0.5) / H * (np.deg2rad(FOV_UP) - np.deg2rad(FOV_DOWN))
    az = -np.pi + (np.arange(W_) + 0.5) / W_ * 2.0 * np.pi
    r = np.nan_to_num(range_img, nan=0.0)
    x = r * np.cos(el)[:, None] * np.cos(az)[None, :]
    y = r * np.cos(el)[:, None] * np.sin(az)[None, :]
    z = r * np.sin(el)[:, None] * np.ones((1, W_))
    return np.stack([x, y, z], axis=-1)[mask].astype(np.float64)


def main():
    ap = argparse.ArgumentParser(description="方向三十 阶段3：STF 一致性描述")
    ap.add_argument("--root", default=None)
    ap.add_argument("--pairs", type=int, default=12)
    args = ap.parse_args()
    C.exp_root(args.root)
    C.stage_banner("方向三十 阶段3：STF 实数据一致性（描述性）")

    d = C.out_path("d30")
    head_path = os.path.join(d, "head_s%d.pt" % C.SEEDS[0])
    if not os.path.exists(head_path):
        raise RuntimeError("缺少权重头，请先跑 s67a")
    import torch
    import s67a_reliability_train as R
    dev = C.device()
    sd = torch.load(head_path, map_location="cpu", weights_only=True)

    rows = []
    for weather in ("dense_fog", "snow"):
        fids = C.frame_ids(weather, "val")
        by_seq = {}
        for f in fids:
            by_seq.setdefault(C.seq_of(f), []).append(f)
        for seq, fs in by_seq.items():
            fs = sorted(fs, key=C.frame_no)
            for a, b in list(zip(fs[:-1], fs[1:]))[: int(args.pairs)]:
                rva, rvb = C.read_rv(weather, a), C.read_rv(weather, b)
                xa = unproject(rva["range"], rva["mask"])
                xb = unproject(rvb["range"], rvb["mask"])
                wa = R.predict(sd, rva, dev)[rva["mask"]]
                wb = R.predict(sd, rvb, dev)[rvb["mask"]]
                r = D30["icp"]
                ow = W.icp(xa, xb, w_src=wa, w_dst=wb, max_iter=int(r["max_iter"]),
                           trim_percentile=float(r["trim_percentile"]),
                           max_corr_dist=float(r["max_corr_dist"]), voxel=0.3)
                ou = W.icp(xa, xb, max_iter=int(r["max_iter"]),
                           trim_percentile=float(r["trim_percentile"]),
                           max_corr_dist=float(r["max_corr_dist"]), voxel=0.3)
                rows.append({"weather": weather, "seq": seq, "a": a, "b": b,
                             "w_fitness": ow["fitness"], "u_fitness": ou["fitness"],
                             "w_rmse": ow["rmse"], "u_rmse": ou["rmse"],
                             "w_step": float(np.linalg.norm(ow["t"])),
                             "u_step": float(np.linalg.norm(ou["t"])),
                             "w_mean": float(np.mean(wa)) if len(wa) else float("nan"),
                             "u_mean": 1.0})
    C.write_csv(os.path.join(d, "stf_consistency.csv"), rows,
                ["weather", "seq", "a", "b", "w_fitness", "u_fitness", "w_rmse", "u_rmse",
                 "w_step", "u_step", "w_mean", "u_mean"])

    def agg(arm):
        key = arm + "_"
        vals = {}
        for k in ("fitness", "rmse", "step"):
            v = np.array([r[key + k] for r in rows if np.isfinite(r[key + k])], dtype=np.float64)
            vals[k] = float(v.mean()) if len(v) else None
        # 逐序列步长 CV（越稳定说明配准越不抖）
        cvs = []
        for seq in sorted(set(r["seq"] for r in rows)):
            v = np.array([r[key + "step"] for r in rows if r["seq"] == seq], dtype=np.float64)
            if len(v) > 2 and v.mean() > 1e-6:
                cvs.append(float(v.std(ddof=1) / v.mean()))
        vals["step_cv_mean"] = float(np.mean(cvs)) if cvs else None
        return vals

    res = {"direction": "30", "stage": "stage3_stf_descriptive",
           "n_pairs": len(rows),
           "weighted": agg("w"), "unweighted": agg("u"),
           "note": "STF 无位姿真值：本阶段只给适应度/残差/步长稳定性描述，不进 Go 判据",
           "caveat": "相邻可用帧未必是连续扫描；步长 CV 受场景与车速影响，只作组内对照",
           "test_access": "forbidden"}
    C.jdump(os.path.join(d, "stf_consistency.json"), res)
    C.log("加权  : fitness=%.3f rmse=%.3f step_cv=%.3f" %
          (res["weighted"]["fitness"] or 0, res["weighted"]["rmse"] or 0,
           res["weighted"]["step_cv_mean"] or 0))
    C.log("无权重: fitness=%.3f rmse=%.3f step_cv=%.3f" %
          (res["unweighted"]["fitness"] or 0, res["unweighted"]["rmse"] or 0,
           res["unweighted"]["step_cv_mean"] or 0))


if __name__ == "__main__":
    main()
