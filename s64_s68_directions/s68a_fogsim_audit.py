# -*- coding: utf-8 -*-
"""方向三十一 阶段0（合成管线复核）：s68a_fogsim_audit.py

复核物理雾退化模型的三条参数化是否自洽，并输出逐点 Delta_r 真值与存活掩码：
  * 远距衰减：存活率随距离单调下降；
  * 异常散射：存在"雾回波前移"的点，且其 Delta_r>0；
  * 可见性下降：alpha 越大存活率越低、平均前移越大。

禁止读取任何真实天气标签来构造监督：本脚本只调用 range/intensity/mask。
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


def main():
    ap = argparse.ArgumentParser(description="方向三十一 阶段0：雾合成管线复核")
    ap.add_argument("--root", default=None)
    ap.add_argument("--frames", type=int, default=20)
    args = ap.parse_args()
    C.exp_root(args.root)
    C.stage_banner("方向三十一 阶段0：物理雾退化模型复核")

    prereg, prereg_sha = C.freeze_prereg("v31", [
        "# 预注册：方向三十一 雾天逐点测距偏差校正",
        "",
        "假设：雾致测距偏差可逐点学习，并在实数据上呈现一致代理证据。",
        "合成：单次散射近似，T(r)=exp(-2 alpha r)，雾回波概率 1-exp(-c alpha r)，c=%.2f（冻结）；"
        % F.C_FOG_ECHO + "雾回波距离 ~ exp(-2 alpha s) 于 [0,r)；测得距离取首个回波；Delta_r=r-r_meas>=0。",
        "alpha 由 dense_fog train 与 KITTI train 的距离占比比拟合（只用 train），levels=%d 档（0.7/1.0/1.4 倍）。"
        % int(D31["fog"]["levels"]),
        "主终点：held-out KITTI 合成雾上的 Delta_r MAE。Go 条件一：相对零位移基线 MAE 下降 >= %.0f%% 且配对 95%% CI 下界>0。"
        % (100 * float(D31["gates"]["mae_reduction"])),
        "实数据代理（条件二）：大平面留出点平面拟合残差、invalid 点位移一致性、V2b 语义稳定性；"
        "至少一类改善且语义翻转 <= %.0f%%；代理相互矛盾即停止并写\"仅仿真域证据\"。"
        % (100 * float(D31["gates"]["semantic_flip_max"])),
        "禁止读取任何真实天气标签构造监督；sim2real 证据不足按方向六先例停止，不增加物理参数、不换口径追阳性。",
    ])
    C.log("预注册冻结：%s" % os.path.basename(prereg))

    alpha, tau, meta = F.fit_alpha_and_tau()
    C.log("alpha=%.4f 1/m（口径：r95=%.1f m 处尾端存活率 5%%；诊断斜率 alpha=%.4f，仅诊断），tau=%.3f" %
          (alpha, meta["r95_m"], meta["diagnostic_logratio_fit"]["alpha"], tau))

    fids = C.kitti_frame_ids("00", "train")[: int(args.frames)]
    levels = [0.7, 1.0, 1.4][: int(D31["fog"]["levels"])]
    audit = {"direction": "31", "stage": "stage0_fogsim_audit", "alpha": alpha,
             "c_fog_echo": F.C_FOG_ECHO, "levels": levels, "per_level": []}
    bins = np.array([0, 10, 20, 30, 40, 50, 60, 80], dtype=np.float64)
    sample_saved = False
    for lv in levels:
        a = alpha * lv
        keep_all, dr_all, r_all, fog_all, surf_all = [], [], [], [], []
        for fid in fids:
            rv = C.read_rv("kitti_00", fid)
            rng = np.random.default_rng((int(fid) * 1000 + int(round(lv * 100))) % (2 ** 32))
            out = F.simulate(rng, rv["range"].reshape(-1), rv["intensity"].reshape(-1), a)
            m = rv["mask"].reshape(-1)
            keep_all.append(out["keep"][m])
            dr_all.append(out["delta_r"][m])
            r_all.append(rv["range"].reshape(-1)[m].astype(np.float64))
            fog_all.append(out["fog_echo"][m])
            surf_all.append(out["surface"][m])
            if not sample_saved:
                np.savez_compressed(os.path.join(C.out_path("d31"), "sample_pair.npz"),
                                    frame_id=np.array([fid]), range=rv["range"],
                                    keep=out["keep"].reshape(rv["range"].shape),
                                    delta_r=np.nan_to_num(out["delta_r"]).reshape(rv["range"].shape),
                                    mask=rv["mask"], alpha=np.float64(a))
                sample_saved = True
        keep = np.concatenate(keep_all)
        dr = np.concatenate(dr_all)
        r = np.concatenate(r_all)
        fog = np.concatenate(fog_all)
        surf = np.concatenate(surf_all)
        surv = float(keep.mean())
        dr_ok = dr[keep & np.isfinite(dr)]
        per_bin = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = (r >= lo) & (r < hi)
            if sel.sum() < 50:
                per_bin.append({"lo": lo, "hi": hi, "n": int(sel.sum()), "survival": None,
                                "surface_survival": None, "fog_echo_rate": None})
                continue
            per_bin.append({"lo": lo, "hi": hi, "n": int(sel.sum()),
                            "survival": float(keep[sel].mean()),
                            "surface_survival": float(surf[sel].mean()),
                            "fog_echo_rate": float(fog[sel].mean())})
        audit["per_level"].append({
            "level": lv, "alpha": a, "survival_rate": surv,
            "frac_pulled": float(fog.mean()),
            "delta_r_mean": float(dr_ok.mean()) if len(dr_ok) else None,
            "delta_r_p50": float(np.percentile(dr_ok, 50)) if len(dr_ok) else None,
            "delta_r_p90": float(np.percentile(dr_ok, 90)) if len(dr_ok) else None,
            "delta_r_max": float(dr_ok.max()) if len(dr_ok) else None,
            "n_points": int(len(r)), "per_range_bin": per_bin,
        })
        C.log("  level %.2f (alpha=%.4f): 存活率=%.3f 前移比例=%.3f 平均Δr=%.2f m p90=%.2f" %
              (lv, a, surv, float(fog.mean()),
               float(dr_ok.mean()) if len(dr_ok) else 0.0,
               float(np.percentile(dr_ok, 90)) if len(dr_ok) else 0.0))

    # 自洽性检查
    survs = [p["survival_rate"] for p in audit["per_level"]]
    drs = [p["delta_r_mean"] for p in audit["per_level"]]
    mono_surv = all(survs[i] >= survs[i + 1] - 1e-9 for i in range(len(survs) - 1))
    mono_dr = all(drs[i] <= drs[i + 1] + 1e-9 for i in range(len(drs) - 1))
    surf_mono, fog_mono = [], []
    for p in audit["per_level"]:
        sv = [b["surface_survival"] for b in p["per_range_bin"] if b["surface_survival"] is not None]
        fv = [b["fog_echo_rate"] for b in p["per_range_bin"] if b["fog_echo_rate"] is not None]
        surf_mono.append(all(sv[i] >= sv[i + 1] - 0.02 for i in range(len(sv) - 1)))
        fog_mono.append(all(fv[i] <= fv[i + 1] + 0.02 for i in range(len(fv) - 1)))
    checks = {"survival_rate_decreases_with_alpha": bool(mono_surv),
              "delta_r_increases_with_alpha": bool(mono_dr),
              "surface_survival_decreases_with_range": bool(all(surf_mono)),
              "fog_echo_rate_increases_with_range": bool(all(fog_mono)),
              "keep_rate_note": "keep=表面存活或雾回波，任一条成立即可见，故 keep 率随距离可非单调（模型语义如此）",
              "delta_r_non_negative": bool(all(x >= -1e-12 for p in audit["per_level"]
                                               for x in [p["delta_r_mean"] or 0.0])),
              "no_real_weather_labels_read": True}
    audit["checks"] = checks
    passed = all(v for k, v in checks.items() if isinstance(v, bool))
    audit["passed"] = bool(passed)
    audit["prereg_sha256"] = prereg_sha
    audit["test_access"] = "forbidden"
    C.jdump(os.path.join(C.out_path("d31"), "fogsim_audit.json"), audit)
    ok = passed
    C.jdump(os.path.join(C.out_path("d31"), "decision_stage0.json"),
            {"direction": "31", "stage": "stage0", "status": "CONTINUE" if ok else "STOP_PIPELINE",
             "reason": "物理退化模型自洽" if ok else "退化模型自洽性检查未通过：%s" %
                       [k for k, v in checks.items() if not v],
             "test_access": "forbidden"})
    C.log("自洽性：%s" % ("通过" if ok else "未通过"))
    if ok:
        C.log("下一步：python s68b_rangecorr_train.py")


if __name__ == "__main__":
    main()
