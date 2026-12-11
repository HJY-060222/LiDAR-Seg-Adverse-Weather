# -*- coding: utf-8 -*-
"""方向三十：加权 point-to-point ICP（NumPy/SciPy 自实现，支持逐点权重）。

为什么不直接用 open3d：open3d 的 registration_icp 不接受逐点权重，而本方向的全部
科学问题就是"逐点权重是否带来漂移下降"。因此按实验操作流程 30.2 阶段0 的预注册，
用加权 Procrustes（SVD 闭式解）自实现，并先过单测门控（tests/test_d27_d31.py）。

约定：求 p_dst ≈ R @ p_src + t，权重 w 作用在 src 点上（目标点不单独加权，
因为 point-to-point 的残差是沿对应关系的，一侧降权即可等价于该对应降权）。
"""
import numpy as np

try:  # scipy 只用于最近邻，缺失时退化为分块暴力搜索（慢但结果一致）
    from scipy.spatial import cKDTree as _KDTree
except Exception:  # pragma: no cover
    _KDTree = None


def apply_pose(R, t, pts):
    return np.asarray(pts, dtype=np.float64) @ np.asarray(R, dtype=np.float64).T + np.asarray(t, dtype=np.float64)


def inv_pose(R, t):
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    Ri = R.T
    return Ri, -Ri @ t


def pose44(R, t):
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = np.asarray(R, dtype=np.float64)
    m[:3, 3] = np.asarray(t, dtype=np.float64)
    return m


def weighted_procrustes(src, dst, w):
    """加权最小二乘刚体配准闭式解。返回 (R, t, ok)。"""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    if src.shape != dst.shape or src.shape[1] != 3:
        raise ValueError("src/dst 形状必须一致且为 (N,3)")
    if w.shape[0] != src.shape[0]:
        raise ValueError("权重长度必须等于点数")
    w = np.clip(w, 0.0, None)
    sw = float(w.sum())
    if sw <= 1e-12 or len(src) < 3:
        return np.eye(3), np.zeros(3), False
    mu_s = (w[:, None] * src).sum(0) / sw
    mu_d = (w[:, None] * dst).sum(0) / sw
    X = (src - mu_s) * np.sqrt(w)[:, None]
    Y = (dst - mu_d) * np.sqrt(w)[:, None]
    H = X.T @ Y
    try:
        U, S, Vt = np.linalg.svd(H)
    except np.linalg.LinAlgError:
        return np.eye(3), np.zeros(3), False
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    if d == 0:
        d = 1.0
    D = np.diag([1.0, 1.0, float(d)])
    R = Vt.T @ D @ U.T
    t = mu_d - R @ mu_s
    if not (np.all(np.isfinite(R)) and np.all(np.isfinite(t))):
        return np.eye(3), np.zeros(3), False
    return R, t, True


def voxel_downsample(pts, weights=None, voxel=0.3):
    """体素下采样：每体素保留权重最大（同权则索引最小）的点，保证确定性。"""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) == 0:
        return pts, (None if weights is None else np.zeros(0))
    key = np.floor(pts / float(voxel)).astype(np.int64)
    if weights is None:
        order = np.arange(len(pts))
    else:
        # 主键 = 权重降序，次键 = 索引升序 -> 每体素第一个即"权重最大的最早出现点"
        order = np.lexsort((np.arange(len(pts)), -np.asarray(weights, dtype=np.float64)))
    k = key[order]
    _, first = np.unique(k, axis=0, return_index=True)
    sel = order[np.sort(first)]
    if weights is None:
        return pts[sel], None
    return pts[sel], np.asarray(weights, dtype=np.float64)[sel]


def nearest(src, dst, max_dist=None, tree=None):
    """src 到 dst 的最近邻索引与距离（tree 可由调用方复用，避免每轮重建）。"""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if _KDTree is not None:
        if tree is None:
            tree = _KDTree(dst)
        d, idx = tree.query(src, k=1, distance_upper_bound=(np.inf if max_dist is None else max_dist))
        bad = ~np.isfinite(d)
        idx = np.where(bad, -1, idx).astype(np.int64)
        d = np.where(bad, np.inf, d)
        return idx, d
    out_i = np.full(len(src), -1, dtype=np.int64)  # pragma: no cover
    out_d = np.full(len(src), np.inf, dtype=np.float64)
    for s in range(0, len(src), 2048):
        chunk = src[s:s + 2048]
        dist = np.linalg.norm(chunk[:, None, :] - dst[None, :, :], axis=2)
        j = dist.argmin(1)
        m = dist[np.arange(len(chunk)), j]
        out_i[s:s + len(chunk)] = j
        out_d[s:s + len(chunk)] = m
    if max_dist is not None:
        out_i[out_d > max_dist] = -1
    return out_i, out_d


def icp(src, dst, w_src=None, w_dst=None, R0=None, t0=None, max_iter=40, tol=1e-6,
        trim_percentile=90.0, max_corr_dist=1.0, voxel=None):
    """加权 point-to-point ICP。

    src/dst: (N,3)/(M,3)；w_src: (N,) 源点权重；w_dst: (M,) 目标点权重（None=全 1）。
    每条对应的权重 = w_src[i] * w_dst[j]，即两侧都降权时该约束才被完全忽略。
    trim_percentile: 每轮按残差百分位截尾（只用该百分位以内的对应）。
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if w_src is None:
        w = np.ones(len(src), dtype=np.float64)
    else:
        w = np.clip(np.asarray(w_src, dtype=np.float64).reshape(-1), 0.0, 1.0)
        if len(w) != len(src):
            raise ValueError("w_src 长度必须等于 src 点数")
    wd = None if w_dst is None else np.clip(np.asarray(w_dst, dtype=np.float64).reshape(-1), 0.0, 1.0)
    if wd is not None and len(wd) != len(dst):
        raise ValueError("w_dst 长度必须等于 dst 点数")
    keep = np.isfinite(src).all(1) & (w > 1e-6)
    src, w = src[keep], w[keep]
    keep_d = np.isfinite(dst).all(1)
    if wd is not None:
        wd = wd[keep_d]
    dst = dst[keep_d]
    if len(src) < 10 or len(dst) < 10:
        return {"R": np.eye(3), "t": np.zeros(3), "iters": 0, "fitness": 0.0,
                "rmse": float("nan"), "inliers": int(min(len(src), len(dst))), "ok": False}
    if voxel:
        src, w = voxel_downsample(src, w, voxel=voxel)
        if wd is None:
            dst, wd = voxel_downsample(dst, None, voxel=voxel)
        else:
            dst, wd = voxel_downsample(dst, wd, voxel=voxel)
    tree = _KDTree(dst) if _KDTree is not None else None
    R = np.eye(3) if R0 is None else np.asarray(R0, dtype=np.float64).copy()
    t = np.zeros(3) if t0 is None else np.asarray(t0, dtype=np.float64).copy()
    prev = np.inf
    iters = 0
    for it in range(int(max_iter)):
        iters = it + 1
        cur = apply_pose(R, t, src)
        idx, dist = nearest(cur, dst, max_dist=max_corr_dist if max_corr_dist else None, tree=tree)
        ok = (idx >= 0) & np.isfinite(dist)
        if ok.sum() < 10:
            break
        d_ok = dist[ok]
        thr = np.percentile(d_ok, float(trim_percentile)) if trim_percentile else np.inf
        sel = ok & (dist <= max(thr, 1e-9))
        if sel.sum() < 10:
            break
        wc = w[sel] if wd is None else w[sel] * wd[idx[sel]]
        Rs, ts, good = weighted_procrustes(cur[sel], dst[idx[sel]], wc)
        if not good:
            break
        # 增量作用于当前坐标系：cur' = R_s cur + t_s；累积到全局
        R = Rs @ R
        t = Rs @ t + ts
        rmse = float(np.sqrt((dist[sel] ** 2).mean()))
        if abs(prev - rmse) <= tol * max(prev, 1e-12) and it > 0:
            prev = rmse
            break
        prev = rmse
    cur = apply_pose(R, t, src)
    idx, dist = nearest(cur, dst, max_dist=max_corr_dist if max_corr_dist else None, tree=tree)
    ok = (idx >= 0) & np.isfinite(dist)
    fit = float(ok.mean()) if len(ok) else 0.0
    rmse = float(np.sqrt((dist[ok] ** 2).mean())) if ok.any() else float("nan")
    return {"R": R, "t": t, "iters": int(iters), "fitness": fit, "rmse": rmse,
            "inliers": int(ok.sum()), "ok": bool(ok.sum() >= 10)}


def dsor_filter(pts, k=8, sigma=3.0):
    """DSOR 风格统计滤波：近邻平均距离超过 mu+sigma*sd 的点视为落雪噪声并剔除。"""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < k + 1:
        return np.ones(len(pts), dtype=bool)
    if _KDTree is not None:
        d, _ = _KDTree(pts).query(pts, k=k + 1)
        mean_d = d[:, 1:].mean(1)
    else:  # pragma: no cover
        mean_d = np.array([np.sort(np.linalg.norm(pts - p, axis=1))[1:k + 1].mean() for p in pts])
    mu = float(mean_d.mean())
    sd = float(mean_d.std(ddof=1)) if len(mean_d) > 1 else 0.0
    return mean_d <= (mu + sigma * sd) if sd > 0 else np.ones(len(pts), dtype=bool)


def rpe_translation(R_est, t_est, R_gt, t_gt):
    """相对位姿误差：平移漂移以 m/m 报（分母为真值平移长度）。"""
    t_est = np.asarray(t_est, dtype=np.float64)
    t_gt = np.asarray(t_gt, dtype=np.float64)
    n_gt = float(np.linalg.norm(t_gt))
    if n_gt <= 1e-9:
        return float("nan"), n_gt
    return float(np.linalg.norm(t_est - t_gt) / n_gt), n_gt


def rpe_rotation_deg(R_est, R_gt):
    M = np.asarray(R_est, dtype=np.float64).T @ np.asarray(R_gt, dtype=np.float64)
    c = (np.trace(M) - 1.0) / 2.0
    c = float(np.clip(c, -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def relative_pose(P_a, P_b):
    """3x4 位姿（sensor->world）下，a 坐标系到 b 坐标系的相对变换 (R,t)。"""
    A = np.eye(4)
    B = np.eye(4)
    A[:3, :] = np.asarray(P_a, dtype=np.float64)[:3, :4]
    B[:3, :] = np.asarray(P_b, dtype=np.float64)[:3, :4]
    T = np.linalg.inv(B) @ A
    return T[:3, :3], T[:3, 3]


# --------------------------------------------------------------------------- #
# 阶段0 实现门控：合成对单测（s25 口径：不过不训练）
# --------------------------------------------------------------------------- #
def _rot(axis, deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def _sample(n=4000, seed=0, spread=12.0):
    rng = np.random.default_rng(seed)
    g = rng.normal(0, 1, size=(n, 3))
    g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    r = rng.uniform(3.0, spread, size=(n, 1))
    return g * r


def _err(R, t, Rg, tg):
    te = float(np.linalg.norm(np.asarray(t) - tg))
    re = rpe_rotation_deg(R, Rg)
    return te, re


def selftest(verbose=False):
    """13 项合成单测；返回 [{name, passed, detail}]。"""
    cases = []
    src = _sample(seed=1)
    Rg = _rot("z", 7.0) @ _rot("y", -3.0) @ _rot("x", 2.0)
    tg = np.array([1.2, -0.4, 0.15])
    dst = apply_pose(Rg, tg, src)

    def add(name, ok, detail):
        cases.append({"name": name, "passed": bool(ok), "detail": detail})

    # 1 恒等
    out = icp(src, src.copy(), max_iter=20, voxel=None, max_corr_dist=2.0)
    te, re_ = _err(out["R"], out["t"], np.eye(3), np.zeros(3))
    add("identity_pair", te < 1e-4 and re_ < 1e-2, {"t_err": te, "r_err_deg": re_})

    # 2 已知复合刚体变换
    out = icp(src, dst, max_iter=60, voxel=None, max_corr_dist=2.0)
    te, re_ = _err(out["R"], out["t"], Rg, tg)
    add("known_rigid_recovery", te < 1e-3 and re_ < 0.05, {"t_err": te, "r_err_deg": re_})

    # 3 纯偏航
    Rz = _rot("z", 10.0)
    out = icp(src, apply_pose(Rz, np.zeros(3), src), max_iter=60, voxel=None, max_corr_dist=2.0)
    te, re_ = _err(out["R"], out["t"], Rz, np.zeros(3))
    add("yaw_only", te < 1e-3 and re_ < 0.05, {"t_err": te, "r_err_deg": re_})

    # 4 加权 Procrustes 精确性（随机权重）
    rng = np.random.default_rng(3)
    w = rng.uniform(0.1, 1.0, size=len(src))
    R1, t1, ok = weighted_procrustes(src, dst, w)
    te, re_ = _err(R1, t1, Rg, tg)
    add("weighted_procrustes_exact", ok and te < 1e-9 and re_ < 1e-4, {"t_err": te, "r_err_deg": re_})

    # 5 零权重离群点被忽略
    src2 = np.vstack([src, [[60.0, 60.0, 60.0]]])
    dst2 = np.vstack([dst, [[0.0, 0.0, 0.0]]])
    w2 = np.concatenate([np.ones(len(src)), [0.0]])
    out = icp(src2, dst2, w_src=w2, max_iter=60, voxel=None, max_corr_dist=2.0,
              trim_percentile=None)
    te, re_ = _err(out["R"], out["t"], Rg, tg)
    add("zero_weight_outlier_ignored", te < 1e-3 and re_ < 0.05, {"t_err": te, "r_err_deg": re_})

    # 6 单位权重离群点会把估计拉偏（同一对数据、关闭截尾，只改权重）
    w3 = np.ones(len(src2))
    out3 = icp(src2, dst2, w_src=w3, max_iter=60, voxel=None, max_corr_dist=1e9,
               trim_percentile=None)
    te3, _ = _err(out3["R"], out3["t"], Rg, tg)
    add("unit_weight_outlier_pulls", te3 > max(10.0 * te, 1e-3),
        {"t_err_full_weight": te3, "t_err_zero_weight": te})

    # 7 退化：点全重合时解不唯一，但拟合残差必须为 0（调用方不得据此宣称姿态可信）
    deg = np.zeros((50, 3))
    R7, t7, ok7 = weighted_procrustes(deg, deg, np.ones(50))
    res7 = float(np.abs(apply_pose(R7, t7, deg) - deg).max())
    add("degenerate_identical_points_residual_zero", ok7 and res7 < 1e-9,
        {"ok": ok7, "residual": res7, "note": "解不唯一，配套的 icp() 对 inliers<10 返回 ok=False"})

    # 8 部分重叠（只保留 60% 的 src 点）
    n = len(src)
    keep = np.zeros(n, dtype=bool)
    keep[: int(0.6 * n)] = True
    out = icp(src[keep], dst, max_iter=60, voxel=None, max_corr_dist=2.0)
    te, re_ = _err(out["R"], out["t"], Rg, tg)
    add("partial_overlap", te < 2e-2 and re_ < 0.2, {"t_err": te, "r_err_deg": re_})

    # 9 噪声鲁棒性
    rng = np.random.default_rng(7)
    noisy = dst + rng.normal(0, 0.02, size=dst.shape)
    out = icp(src, noisy, max_iter=60, voxel=None, max_corr_dist=2.0)
    te, re_ = _err(out["R"], out["t"], Rg, tg)
    add("noise_robust", te < 5e-2 and re_ < 0.5, {"t_err": te, "r_err_deg": re_})

    # 10 RPE 平移
    rpe, ng = rpe_translation(np.eye(3), np.array([1.0, 0, 0]), np.eye(3), np.array([1.0, 0, 0]))
    rpe2, _ = rpe_translation(np.eye(3), np.array([1.2, 0, 0]), np.eye(3), np.array([1.0, 0, 0]))
    add("rpe_translation", abs(rpe) < 1e-12 and abs(rpe2 - 0.2) < 1e-12, {"rpe_same": rpe, "rpe_20pct": rpe2})

    # 11 RPE 旋转
    add("rpe_rotation", abs(rpe_rotation_deg(_rot("z", 5.0), np.eye(3)) - 5.0) < 1e-6,
        {"deg": rpe_rotation_deg(_rot("z", 5.0), np.eye(3))})

    # 12 体素下采样：保留高权重点 + 确定性
    pts = np.array([[0.0, 0, 0], [0.01, 0, 0], [5.0, 0, 0]])
    ws = np.array([0.1, 0.9, 0.5])
    d1, w1 = voxel_downsample(pts, ws, voxel=0.3)
    d2, _ = voxel_downsample(pts, ws, voxel=0.3)
    add("voxel_downsample_deterministic",
        np.array_equal(d1, d2) and len(d1) == 2 and abs(w1[0] - 0.9) < 1e-12,
        {"n_out": len(d1), "kept_weight": w1.tolist()})

    # 13 相对位姿组合
    Pa = np.hstack([np.eye(3), np.zeros((3, 1))])
    Pb = np.hstack([_rot("z", 3.0), np.array([[1.0], [0.0], [0.0]])])
    R_rel, t_rel = relative_pose(Pa, Pb)
    back = apply_pose(R_rel, t_rel, np.array([[1.0, 0, 0]]))[0]
    add("relative_pose_compose", np.linalg.norm(back) < 1e-9, {"a_point_in_b": back.tolist()})

    if verbose:
        for c in cases:
            print("%-32s %s" % (c["name"], "PASS" if c["passed"] else "FAIL"))
    return cases
