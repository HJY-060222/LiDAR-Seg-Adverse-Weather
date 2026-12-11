# -*- coding: utf-8 -*-
"""方向三十 阶段2（主评估：仿真基准）：s67b_weighted_icp_eval.py

流程：
  1) 用 STF dense_fog train 的回波存活率-距离曲线拟合消光系数 alpha（只用 train，冻结）；
  2) 对 KITTI 00-10 的相邻帧对（两帧都必须在官方 train/val 内，任一帧属 test 则整对丢弃）
     做物理雾增广，得到仿真退化点云；
  3) 四个臂做 point-to-point ICP：weighted / unweighted / dsor / intensity；
  4) 主终点 RPE 平移漂移（m/m，相对位姿真值来自 poses.txt）；配对帧级 bootstrap、Holm 校正。

红线：不访问任何 test 帧；权重头与 alpha 只用 train。
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C           # noqa: E402
import fogsim as F           # noqa: E402
import wicp as W             # noqa: E402

D30 = C.CFG["d30"]
FOV_UP, FOV_DOWN = 3.0, -25.0
ICP = D30["icp"]


def unproject(range_img, mask):
    """距离视图 -> 点云（KITTI 名义俯仰/方位角，两帧用同一等距映射，相对位姿不受影响）。"""
    H, W_ = range_img.shape
    el = np.deg2rad(FOV_UP) - (np.arange(H) + 0.5) / H * (np.deg2rad(FOV_UP) - np.deg2rad(FOV_DOWN))
    az = -np.pi + (np.arange(W_) + 0.5) / W_ * 2.0 * np.pi
    r = np.nan_to_num(range_img, nan=0.0)
    x = r * np.cos(el)[:, None] * np.cos(az)[None, :]
    y = r * np.cos(el)[:, None] * np.sin(az)[None, :]
    z = r * np.sin(el)[:, None] * np.ones((1, W_))
    return np.stack([x, y, z], axis=-1)[mask].astype(np.float64)


def fit_alpha_and_tau(n_frames=30, seed=42):
    """复用 fogsim 的拟合（同一口径，s68a 也用这一份，保证方向三十/三十一参数一致）。"""
    return F.fit_alpha_and_tau(n_frames=n_frames, seed=seed)


def degrade_frame(weather, fid, alpha, seed):
    rv = C.read_rv(weather, fid)
    rng = np.random.default_rng(seed)
    out = F.simulate(rng, rv["range"].reshape(-1), rv["intensity"].reshape(-1), alpha)
    keep = out["keep"].reshape(rv["range"].shape) & rv["mask"]
    rng2 = np.where(keep, out["range"].reshape(rv["range"].shape), 0.0).astype(np.float32)
    it2 = np.where(keep, out["intensity"].reshape(rv["range"].shape), 0.0).astype(np.float32)
    return {"range": rng2, "intensity": it2, "mask": keep,
            "range_old": rv["range"], "intensity_old": rv["intensity"], "mask_old": rv["mask"]}


def kitti_pairs(seq, n_pairs, min_gt):
    ids = set(C.kitti_frame_ids(seq, "train")) | set(C.kitti_frame_ids(seq, "val"))
    poses = C.kitti_poses(seq)
    nums = sorted(int(x) for x in ids)
    pairs, cache = [], []
    for a, b in zip(nums[:-1], nums[1:]):
        if b - a != 1:
            continue
        fa, fb = "%06d" % a, "%06d" % b
        if a not in poses or b not in poses:
            continue
        R_gt, t_gt = W.relative_pose(poses[a], poses[b])
        if float(np.linalg.norm(t_gt)) < min_gt:
            continue
        pairs.append((fa, fb, R_gt, t_gt))
        if len(pairs) >= n_pairs:
            break
    return pairs


def _load_rows_from_csv(path):
    """从已有 rpe_pairs.csv 重新聚合（不重跑 ICP，保证同一批对应关系同一批数）。"""
    rows = []
    for r in C.read_csv(path):
        rows.append({"seq": r["seq"], "frame_a": r["frame_a"], "frame_b": r["frame_b"],
                     "arm": r["arm"], "seed": int(float(r["seed"])),
                     "rpe": float(r["rpe"]), "rot_deg": float(r["rot_deg"]),
                     "fitness": float(r["fitness"]),                      "rmse": float(r["rmse"]),
                     "n_src": int(float(r["n_src"])), "n_dst": int(float(r["n_dst"])),
                     "gt_trans": float(r["gt_trans"]),
                     "icp_ok": int(float(r.get("icp_ok", 1)))})
    return rows


def main():
    ap = argparse.ArgumentParser(description="方向三十 阶段2：加权 ICP 主评估")
    ap.add_argument("--root", default=None)
    ap.add_argument("--pairs", type=int, default=None)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--reuse-csv", action="store_true",
                    help="不重跑 ICP，只用已有 rpe_pairs.csv 重新做聚合/判决")
    args = ap.parse_args()
    C.exp_root(args.root)
    C.stage_banner("方向三十 阶段2：加权 ICP 仿真基准 RPE")

    d = C.out_path("d30")
    # 单测门控先于任何分支（含 --reuse-csv）：s25 口径"单测不过不得继续/不得重算判决"
    sel = C.jload(os.path.join(d, "icp_selftest.json")) if os.path.exists(os.path.join(d, "icp_selftest.json")) else None
    if sel is None:
        cases = W.selftest()
        C.jdump(os.path.join(d, "icp_selftest.json"),
                {"status": "OK" if all(c["passed"] for c in cases) else "FAIL",
                 "metrics": {"passed": all(c["passed"] for c in cases), "n_cases": len(cases),
                             "cases": cases}, "test_access": "forbidden"})
        sel = C.jload(os.path.join(d, "icp_selftest.json"))
    if not sel["metrics"]["passed"]:
        raise RuntimeError("ICP 单测未全过，按 s25 口径不得开始实验")
    C.log("ICP 单测门控：%d/%d 通过" % (sum(1 for c in sel["metrics"]["cases"] if c["passed"]),
                                       len(sel["metrics"]["cases"])))

    if args.reuse_csv:
        csv_p = os.path.join(d, "rpe_pairs.csv")
        side_p = os.path.join(d, "rpe_pairs.manifest.json")
        if not os.path.exists(csv_p):
            raise RuntimeError("没有 %s，无法复用" % csv_p)
        if not os.path.exists(side_p):
            raise RuntimeError("缺少 %s（无法核验 CSV 完整性，禁止复用）" % os.path.basename(side_p))
        side = C.jload(side_p)
        rows = _load_rows_from_csv(csv_p)
        # 完整性/溯源强校验：行数、SHA、种子集、序列集、臂集必须与原产物一致，防止挑数据重算
        reasons = []
        if C.sha256(csv_p) != side.get("csv_sha256"):
            reasons.append("CSV SHA 与生成时不符")
        if len(rows) != side.get("n_rows"):
            reasons.append("行数 %d != %d" % (len(rows), side.get("n_rows")))
        got_seeds = sorted(set(r["seed"] for r in rows))
        if got_seeds != sorted(side.get("seeds", [])):
            reasons.append("种子集 %s != %s" % (got_seeds, side.get("seeds")))
        got_seqs = sorted(set(r["seq"] for r in rows))
        if got_seqs != sorted(side.get("seqs", [])):
            reasons.append("序列集不一致")
        got_arms = sorted(set(r["arm"] for r in rows))
        if got_arms != sorted(side.get("arms", [])):
            reasons.append("臂集 %s != %s" % (got_arms, side.get("arms")))
        if reasons:
            raise RuntimeError("--reuse-csv 完整性校验失败：%s；禁止用被改动的数据重算判决" % "；".join(reasons))
        alpha, tau, _ = fit_alpha_and_tau()
        C.log("复用 %s：%d 行（完整性校验通过，不重跑 ICP）" % (os.path.basename(csv_p), len(rows)))
        _aggregate(d, rows, alpha, tau, csv_p)
        return

    alpha, tau, alpha_meta = fit_alpha_and_tau()
    C.log("雾消光系数 alpha=%.4f 1/m（口径 r95=%.1f m -> 尾端存活 5%%），强度阈值 tau=%.3f" %
          (alpha, alpha_meta.get("r95_m", float("nan")), tau))

    dev = C.device()
    seeds = C.SEEDS if not args.seeds else [int(s) for s in args.seeds.split(",")]
    import s67a_reliability_train as R
    heads = {}
    for seed in seeds:
        p = os.path.join(d, "head_s%d.pt" % seed)
        if not os.path.exists(p):
            raise RuntimeError("缺少 %s，请先跑 s67a_reliability_train.py" % os.path.basename(p))
        import torch
        sd = torch.load(p, map_location="cpu", weights_only=True)
        heads[seed] = sd

    n_pairs = int(args.pairs or D30["eval"]["pairs_per_seq"])
    min_gt = float(ICP["min_gt_translation_m"])
    rows = []
    for seq in D30["eval"]["seqs"]:
        pairs = kitti_pairs(seq, n_pairs, min_gt)
        weather = "kitti_%s" % seq
        C.log("seq %s: %d 对（|t_gt|>=%.1f m）" % (seq, len(pairs), min_gt))
        for (fa, fb, R_gt, t_gt) in pairs:
            seed_salt = int("%s%s" % (fa[-3:], fb[-3:]))
            da = degrade_frame(weather, fa, alpha, 1000 + seed_salt)
            db = degrade_frame(weather, fb, alpha, 2000 + seed_salt)
            r = ICP
            for arm in D30["eval"]["arms"]:
                if arm == "weighted":
                    for seed in seeds:
                        sd = heads[seed]
                        wa = R.predict(sd, da, dev)[da["mask"]]
                        wb = R.predict(sd, db, dev)[db["mask"]]
                        res = _icp_pair(da, db, wa, wb, r)
                        rows.append(_row(seq, fa, fb, arm, seed, R_gt, t_gt, res))
                elif arm == "unweighted":
                    pa = da["mask"]
                    res = _icp_pair(da, db, np.ones(int(pa.sum())), np.ones(int(db["mask"].sum())), r)
                    rows.append(_row(seq, fa, fb, arm, -1, R_gt, t_gt, res))
                elif arm == "dsor":
                    xa = unproject(da["range"], da["mask"])
                    xb = unproject(db["range"], db["mask"])
                    ka = W.dsor_filter(xa)
                    kb = W.dsor_filter(xb)
                    wa = ka.astype(np.float64)
                    wb = kb.astype(np.float64)
                    res = _icp_pair(da, db, wa, wb, r)
                    rows.append(_row(seq, fa, fb, arm, -1, R_gt, t_gt, res))
                elif arm == "intensity":
                    ia = da["intensity"][da["mask"]]
                    ib = db["intensity"][db["mask"]]
                    res = _icp_pair(da, db, (ia >= tau).astype(np.float64),
                                    (ib >= tau).astype(np.float64), r)
                    rows.append(_row(seq, fa, fb, arm, -1, R_gt, t_gt, res))
                else:
                    raise ValueError(arm)
        C.log("  seq %s 完成，累计 %d 行" % (seq, len(rows)))

    out_csv = os.path.join(d, "rpe_pairs.csv")
    C.write_csv(out_csv, rows, ["seq", "frame_a", "frame_b", "arm", "seed", "rpe",
                                "rot_deg", "fitness", "rmse", "n_src", "n_dst", "gt_trans", "icp_ok"])
    # sidecar：冻结生成时的种子/序列/臂/alpha/tau 与 CSV SHA，供 --reuse-csv 强校验
    C.jdump(os.path.join(d, "rpe_pairs.manifest.json"),
            {"n_rows": len(rows),
             "seeds": sorted(set(r["seed"] for r in rows)),
             "seqs": sorted(set(r["seq"] for r in rows)),
             "arms": sorted(set(r["arm"] for r in rows)),
             "pairs_per_seq": n_pairs, "alpha": alpha, "tau": tau,
             "config_sha256": C.sha256(C.CFG_PATH),
             "csv_sha256": C.sha256(out_csv),
             "test_access": "forbidden"})
    _aggregate(d, rows, alpha, tau, out_csv)


def _icp_pair(da, db, wa, wb, r):
    """distances 视图重建点云后做加权 ICP；两侧权重相乘作用到每条对应上。"""
    xa = unproject(da["range"], da["mask"])
    xb = unproject(db["range"], db["mask"])
    if len(wa) != len(xa) or len(wb) != len(xb):
        raise RuntimeError("权重与点数不一致：%d/%d vs %d/%d" % (len(wa), len(xa), len(wb), len(xb)))
    out = W.icp(xa, xb, w_src=wa, w_dst=wb, max_iter=int(r["max_iter"]), tol=float(r["tol"]),
                trim_percentile=float(r["trim_percentile"]),
                max_corr_dist=float(r["max_corr_dist"]), voxel=0.3)
    return {"R": out["R"], "t": out["t"], "fitness": out["fitness"], "rmse": out["rmse"],
            "n_src": int(len(xa)), "n_dst": int(len(xb)), "ok": out["ok"]}


def _row(seq, fa, fb, arm, seed, R_gt, t_gt, res):
    rpe, ngt = W.rpe_translation(res["R"], res["t"], R_gt, t_gt)
    return {"seq": seq, "frame_a": fa, "frame_b": fb, "arm": arm, "seed": seed,
            "rpe": rpe, "rot_deg": W.rpe_rotation_deg(res["R"], R_gt),
            "fitness": res["fitness"], "rmse": res["rmse"],
            "n_src": res["n_src"], "n_dst": res["n_dst"], "gt_trans": ngt,
            "icp_ok": int(bool(res.get("ok", True)))}


def _aggregate(d, rows, alpha, tau, out_csv):
    n_all = len(rows)
    # 剔除 ICP 求解无效的帧对（退化几何/数值失败），不得让其近零残差污染 RPE 统计
    rows = [r for r in rows if int(r.get("icp_ok", 1)) == 1]
    n_dropped = n_all - len(rows)
    C.log("ICP 有效帧对 %d/%d，剔除无效 %d" % (len(rows), n_all, n_dropped))
    arms = sorted(set(r["arm"] for r in rows))
    per = {}
    for arm in arms:
        sel = [r for r in rows if r["arm"] == arm]
        seeds = sorted(set(r["seed"] for r in sel))
        for seed in seeds:
            rr = [r for r in sel if r["seed"] == seed and np.isfinite(r["rpe"])]
            if not rr:
                continue
            vals = np.array([r["rpe"] for r in rr], dtype=np.float64)
            groups = np.array([r["seq"] for r in rr])
            per["%s|seed%d" % (arm, seed)] = {
                "n_pairs": len(rr), "mean_rpe": float(vals.mean()),
                "median_rpe": float(np.median(vals)),
                "ci": C.boot_mean_ci(vals, groups),
                "mean_fitness": float(np.mean([r["fitness"] for r in rr])),
                "mean_rot_deg": float(np.mean([r["rot_deg"] for r in rr])),
            }
    model_keys = [k for k in per if k.startswith("weighted|")]
    base_keys = [k for k in per if not k.startswith("weighted|")]
    if not model_keys or not base_keys:
        raise RuntimeError("缺少加权臂或无基线臂")
    base_arm_mean = {a: float(np.mean([per["%s|seed-1" % a]["mean_rpe"]]))
                     for a in ("unweighted", "dsor", "intensity")
                     if "%s|seed-1" % a in per}
    best = min(base_arm_mean, key=base_arm_mean.get) if base_arm_mean else None
    deltas, p_dirs, names = [], [], []
    for a in sorted(base_arm_mean):
        key = "%s|seed-1" % a
        seed_deltas = []
        for mk in model_keys:
            seed = int(mk.split("|seed")[1])
            # 键必须带序列号：不同序列有相同的 6 位帧号，只用 frame_a+frame_b 会跨序列串号
            m = {r["seq"] + "|" + r["frame_a"] + "|" + r["frame_b"]: r for r in rows
                 if r["arm"] == "weighted" and r["seed"] == seed}
            b = {r["seq"] + "|" + r["frame_a"] + "|" + r["frame_b"]: r for r in rows
                 if r["arm"] == a and r["seed"] == -1}
            common = [k for k in m if k in b and np.isfinite(m[k]["rpe"]) and np.isfinite(b[k]["rpe"])]
            if len(common) < 5:
                continue
            va = np.array([m[k]["rpe"] for k in common])
            vb = np.array([b[k]["rpe"] for k in common])
            g = np.array([m[k]["seq"] for k in common])
            seed_deltas.append(C.boot_paired_mean_delta(va, vb, g))
        prim = seed_deltas[0]
        # 相对下降 = (model - base) / base
        base_mean = per[key]["mean_rpe"]
        rel = prim["point"] / base_mean if base_mean > 0 else float("nan")
        deltas.append({"baseline": a, "delta_rpe": prim, "relative_change": rel,
                       "over_seeds": [x["point"] for x in seed_deltas],
                       "all_seeds_negative": bool(all((x["point"] or 0) < 0 for x in seed_deltas))})
        # RPE 是"越小越好"：证据方向是 delta<0，故单侧 p 取 P(delta>=0)
        p_dirs.append(prim.get("p_ge_zero") if prim.get("p_ge_zero") is not None else 1.0)
        names.append("weighted - %s" % a)
    adj, rej = C.holm(p_dirs, alpha=float(D30["gates"]["holm_alpha"]))

    best_delta = next((x for x in deltas if x["baseline"] == best), None) if deltas else None
    reduction = -best_delta["relative_change"] if best_delta else float("nan")
    ci_hi = best_delta["delta_rpe"]["hi"] if best_delta else None
    # Holm：rej 与 base_arm_mean 的排序基线同序，最优基线必须也通过多重比较校正
    best_pos = sorted(base_arm_mean).index(best) if best in base_arm_mean else -1
    pass_holm_best = bool(best_pos >= 0 and best_pos < len(rej) and rej[best_pos])
    passed = bool(best_delta and np.isfinite(reduction)
                  and reduction >= float(D30["gates"]["rpe_reduction"])
                  and ci_hi is not None and ci_hi < 0 and best_delta["all_seeds_negative"]
                  and pass_holm_best)
    # 种子数取自加权臂实际参与数，不能依赖 arm 循环遗留的 seeds 变量（受基线臂影响）
    n_seeds = len([k for k in per if k.startswith("weighted|")])
    if passed and n_seeds < 3:
        status = "PILOT_ONLY"
        reason = ("只用 %d 个种子（预注册要求 3 个）：结果按冒烟口径记录，不作 Go 判定" % n_seeds)
    elif passed:
        status = "GO"
        reason = ("加权 ICP 相对最优基线 %s 的 RPE 相对变化 %+.2f%%（95%%CI [%s, %s] m/m，%d 种子同向），"
                  "门槛下降 >=%.0f%% 且 CI 上界<0"
                  % (best, 100 * best_delta["relative_change"],
                     C.fmt(best_delta["delta_rpe"]["lo"]), C.fmt(ci_hi), n_seeds,
                     100 * float(D30["gates"]["rpe_reduction"])))
    else:
        status = "NO_GO"
        reason = ("加权 ICP 相对最优基线 %s 的 RPE 相对变化 %+.2f%%（95%%CI [%s, %s] m/m，%d 种子同向=%s），"
                  "门槛下降 >=%.0f%% 且 CI 上界<0"
                  % (best, 100 * best_delta["relative_change"] if best_delta else float("nan"),
                     C.fmt(best_delta["delta_rpe"]["lo"]) if best_delta else "NA",
                     C.fmt(ci_hi), n_seeds,
                     best_delta["all_seeds_negative"] if best_delta else False,
                     100 * float(D30["gates"]["rpe_reduction"])))
        reason += " -> 未达标；若与滤除基线无差异，按预注册写\"权重不优于滤除\"并停止"

    result = {"direction": "30", "stage": "stage2_eval", "status": status, "reason": reason,
              "fog": {"alpha": alpha, "tau_intensity": tau},
              "n_seeds": n_seeds, "per_arm": per, "best_baseline": best,
              "paired": deltas,
              "holm": {"names": names, "adjusted_p": adj, "reject": rej,
                       "alpha": float(D30["gates"]["holm_alpha"]),
                       "best_baseline_rejected": pass_holm_best,
                       "p_direction": "p_ge_zero (RPE 越小越好，证据方向 delta>=0)"},
              "gate": {"rpe_reduction": float(D30["gates"]["rpe_reduction"]),
                       "passed": passed, "pass_holm_best": pass_holm_best},
              "evidence_csv": os.path.relpath(out_csv, HERE),
              "n_pairs_total": n_all, "n_pairs_dropped_icp_invalid": n_dropped,
              "icp_selftest": "outputs/d30/icp_selftest.json",
              "note": "点云由距离视图按名义俯仰/方位角重建；两帧用同一等距映射，相对位姿比较不受影响",
              "test_access": "forbidden"}
    C.jdump(os.path.join(d, "eval.json"), result)
    C.decision_file("d30", result)

    lines = ["# 方向三十 判决（逐点可信度加权配准）", "",
             "- 状态：**%s**" % status, "- 原因：%s" % reason,
             "- 雾参数：alpha=%.4f 1/m，强度阈值 tau=%.3f" % (alpha, tau), "",
             "## 各臂 RPE（m/m）", "",
             "| 臂 | 对数 | 均值 | 中位数 | 95%CI | 平均 fitness |", "|---|---|---|---|---|---|"]
    for k in sorted(per):
        v = per[k]
        lines.append("| %s | %d | %s | %s | [%s, %s] | %s |" % (
            k, v["n_pairs"], C.fmt(v["mean_rpe"]), C.fmt(v["median_rpe"]),
            C.fmt(v["ci"]["lo"]), C.fmt(v["ci"]["hi"]), C.fmt(v["mean_fitness"])))
    lines += ["", "## 配对比较", ""]
    for x in deltas:
        lines.append("- 相对 %s：ΔRPE=%s（%+.2f%%），95%%CI [%s, %s]，逐种子 %s" % (
            x["baseline"], C.fmt(x["delta_rpe"]["point"]), 100 * x["relative_change"],
            C.fmt(x["delta_rpe"]["lo"]), C.fmt(x["delta_rpe"]["hi"]),
            [C.fmt(v) for v in x["over_seeds"]]))
    lines += ["", "主结论仅限仿真基准；STF 实数据见 s67c 的一致性描述，不外推整车定位安全。", ""]
    with open(os.path.join(d, "decision.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    C.log("判定：%s —— %s" % (status, reason))


if __name__ == "__main__":
    main()
