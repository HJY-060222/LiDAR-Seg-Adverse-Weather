# -*- coding: utf-8 -*-
"""方向三十/三十一共用的物理雾退化模型（单次散射近似）。

物理口径（预注册，冻结）：
  * 消光系数 alpha [1/m]，双向透过率 T(r) = exp(-2*alpha*r)；
  * 表面回波存活概率 p_s(r) = T(r)；
  * 雾粒子回波（异常散射）在到达距离 r 之前的出现概率 p_f(r) = 1 - exp(-c*alpha*r)，
    c 为冻结常数 c=0.05（粒子后向散射召回强度，敏感性在方向三十一 31.3 报告）；
  * 雾回波距离 s 服从单次散射距离分布，密度 ∝ exp(-2*alpha*s)，支撑 [0, r)；
  * 传感器取"首个超阈值回波"：测得距离 = min(s, r)，只有 s<r 时才发生前移；
  * 测距偏差真值 Delta_r = r - r_meas >= 0（雾把点拉向传感器）；
  * 两者都没回波 -> 该点消失（存活掩码 False），不计入监督。

红线：本模块只用合成参数与点云几何，绝不读取任何真实天气标签来产生监督。
"""
import os

import numpy as np

C_FOG_ECHO = 0.05
ALPHA_RANGE = (0.004, 0.150)
RANGE_BINS = np.arange(0.0, 81.0, 2.0)


def simulate(rng, ranges, intensity, alpha, c=C_FOG_ECHO):
    """对一组射线做雾退化。ranges/intensity 为扁平数组，返回逐点结果。"""
    r = np.asarray(ranges, dtype=np.float64).reshape(-1)
    it = np.asarray(intensity, dtype=np.float64).reshape(-1)
    if len(r) != len(it):
        raise ValueError("ranges 与 intensity 长度不一致")
    alpha = float(np.clip(alpha, ALPHA_RANGE[0], ALPHA_RANGE[1]))
    n = len(r)
    out_keep = np.zeros(n, dtype=bool)
    out_surf = np.zeros(n, dtype=bool)
    out_range = np.full(n, np.nan, dtype=np.float64)
    out_dr = np.full(n, np.nan, dtype=np.float64)
    out_it = np.zeros(n, dtype=np.float64)
    out_fog = np.zeros(n, dtype=bool)
    valid = np.isfinite(r) & (r > 0)
    if not valid.any():
        return {"keep": out_keep, "range": out_range, "delta_r": out_dr,
                "intensity": out_it, "fog_echo": out_fog, "surface": out_surf, "alpha": alpha}
    rr = r[valid]
    ii = it[valid]
    T = np.exp(-2.0 * alpha * rr)
    p_s = T
    p_f = 1.0 - np.exp(-c * alpha * rr)
    u_s = rng.random(len(rr))
    u_f = rng.random(len(rr))
    surf = u_s < p_s
    fog = u_f < p_f
    # 雾回波距离：逆变换采样 exp(-2 alpha s) 在 [0, r)
    lo = 1.0 - np.exp(-2.0 * alpha * rr)
    v = rng.random(len(rr))
    s = -np.log1p(-np.clip(v * lo, 0.0, 1.0 - 1e-12)) / (2.0 * alpha)
    s = np.clip(s, 0.0, np.maximum(rr - 1e-6, 0.0))
    r_meas = np.full(len(rr), np.inf)
    r_meas[surf] = rr[surf]
    use_fog = fog & (s < rr)
    r_meas[use_fog] = s[use_fog]
    keep = np.isfinite(r_meas)
    idx = np.nonzero(valid)[0]
    out_keep[idx] = keep
    rm = np.where(keep, r_meas, np.nan)
    out_range[idx] = rm
    out_dr[idx] = np.where(keep, np.maximum(0.0, rr - rm), np.nan)
    att = np.exp(-2.0 * alpha * np.where(keep, rm, 0.0))
    inten = ii * att
    inten = np.where(use_fog, inten * 0.35, inten)  # 粒子回波更弱
    out_it[idx] = np.where(keep, np.clip(inten, 0.0, 1.0), 0.0)
    out_fog[idx] = use_fog & keep
    out_surf[idx] = surf & keep
    return {"keep": out_keep, "range": out_range, "delta_r": out_dr,
            "intensity": out_it, "fog_echo": out_fog, "surface": out_surf, "alpha": alpha}


def degrade_points(rng, xyz, intensity, alpha):
    """点云级退化：沿射线缩放 xyz，保持方位/俯角不变。"""
    xyz = np.asarray(xyz, dtype=np.float64)
    r = np.linalg.norm(xyz, axis=1)
    out = simulate(rng, r, intensity, alpha)
    keep = out["keep"]
    frac = np.divide(out["range"], r, out=np.zeros_like(r), where=r > 1e-9)
    xyz2 = xyz * np.nan_to_num(frac)[:, None]
    return {"keep": keep, "xyz": xyz2[keep], "intensity": out["intensity"][keep],
            "delta_r": out["delta_r"], "range_old": r, "range_new": out["range"],
            "fog_echo": out["fog_echo"], "alpha": float(alpha)}


def apply_correction(xyz, delta_r, max_dr=None):
    """把逐点 Delta_r 应用到点云（点仍沿原射线移动）。

    max_dr: 可选逐点上限（"截断于局部自由空间"），None 表示不截断。
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    r = np.linalg.norm(xyz, axis=1)
    dr = np.asarray(delta_r, dtype=np.float64).reshape(-1)
    dr = np.nan_to_num(dr, nan=0.0, posinf=0.0, neginf=0.0)
    if max_dr is not None:
        dr = np.minimum(dr, np.asarray(max_dr, dtype=np.float64).reshape(-1))
    dr = np.maximum(dr, -r + 1e-6)  # 不穿到传感器背后
    r2 = r - dr
    frac = np.divide(r2, r, out=np.ones_like(r), where=r > 1e-9)
    return xyz * frac[:, None]


def survival_hist(ranges, bins=None):
    """归一化距离直方图（占比），用于拟合消光系数。"""
    bins = RANGE_BINS if bins is None else bins
    r = np.asarray(ranges, dtype=np.float64).reshape(-1)
    r = r[np.isfinite(r) & (r > 0)]
    h, _ = np.histogram(r, bins=bins)
    h = h.astype(np.float64)
    return h / max(h.sum(), 1.0)


def fit_alpha(fog_hist, clean_hist, bins=None):
    """由"雾天/晴天 距离占比比"拟合 alpha：log ratio ≈ -2 alpha r。"""
    bins = RANGE_BINS if bins is None else bins
    lo, hi = 10.0, 60.0
    centers = 0.5 * (bins[:-1] + bins[1:])
    m = (centers >= lo) & (centers <= hi) & (clean_hist > 1e-6) & (fog_hist > 0)
    if m.sum() < 4:
        return None, {"n_bins": int(m.sum())}
    x = centers[m]
    y = np.log(fog_hist[m] / clean_hist[m])
    A = np.stack([np.ones_like(x), x], axis=1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    alpha = float(-coef[1] / 2.0)
    pred = A @ coef
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum()) + 1e-12
    return float(np.clip(alpha, ALPHA_RANGE[0], ALPHA_RANGE[1])), {
        "slope": float(coef[1]), "intercept": float(coef[0]),
        "r2": float(1.0 - ss_res / ss_tot), "n_bins": int(m.sum()),
        "range_lo": lo, "range_hi": hi, "alpha_raw": alpha}


def truncation_limit(range_img, mask, rows=4, cols=4, margin=0.2, distinct_m=1.0,
                     min_range_m=1.0):
    """逐像素"局部自由空间"上限：Delta_r 不得越过窗口内更近的**另一个**表面。

    注意：不能用简单的"窗口内最小距离"。距离图里同一表面在邻域内本来就连续延伸，
    简单最小值会让上限恒为 0（实测把每个预测都截成 0，指标直接退化）。
    因此只把"比本点近至少 distinct_m 米"的回波当作前方遮挡物；窗口内没有这种遮挡时，
    上限取 r - min_range_m（即只受传感器最近量程约束）。
    """
    r = np.asarray(range_img, dtype=np.float64).copy()
    m = np.asarray(mask, dtype=bool)
    big = np.where(m, r, np.inf)
    Hh, Ww = r.shape
    # 行不环绕（俯仰是物理的），列环绕（方位角闭合）：行补 inf，列用 roll
    pad = np.pad(big, ((rows, rows), (0, 0)), mode="constant", constant_values=np.inf)
    nearer = np.full((Hh, Ww), np.inf, dtype=np.float64)
    thr = r - float(distinct_m)
    for dr in range(-rows, rows + 1):
        for dc in range(-cols, cols + 1):
            if dr == 0 and dc == 0:
                continue
            sub = pad[rows + dr:rows + dr + Hh, :]
            sub = np.roll(sub, -dc, axis=1)
            cand = np.where(sub < thr, sub, np.inf)
            nearer = np.minimum(nearer, cand)
    limit = np.where(np.isfinite(nearer), r - nearer - float(margin),
                     r - float(min_range_m))
    limit = np.clip(limit, 0.0, None)
    limit = np.where(m, limit, 0.0)
    return limit


def alpha_cache_path(out_dir):
    return os.path.join(out_dir, "_cache", "fog_alpha.json")


def fit_alpha_and_tau(n_frames=40, seed=42):
    """标定消光系数 alpha：用 train 帧的"回波距离 95 分位"作为雾的可见尺度。

    口径（预注册，冻结）：取 dense_fog train 全部有效回波距离的 95 分位 r95，
    令"5% 的回波能穿过雾到达 r95"：exp(-2*alpha*r95)=0.05 -> alpha = 1.498/r95。
    这样 alpha 只由 train 的距离尺度决定，物理含义明确（尾端存活率 5%），
    不去拟合 confound 严重的"晴天/雾天直方图比"（不同数据集场景不同，拟合出的斜率不可识别）。

    同时把"直方图比"的线性拟合作为诊断量记录（不参与 alpha 取值）。
    """
    import json as _json
    import common as C      # 延迟导入，避免 fogsim 被无 common 的环境引用时失败
    path = alpha_cache_path(C.OUT)
    if os.path.exists(path):
        with open(path, encoding="utf-8-sig") as f:
            d = _json.load(f)
        return float(d["alpha"]), float(d["tau"]), d
    rng = np.random.default_rng(seed)

    def sample(weather, ids, n):
        pick = rng.permutation(len(ids))[:n]
        r_all, it_all = [], []
        for i in pick:
            rv = C.read_rv(weather, ids[int(i)])
            m = rv["mask"]
            r_all.append(rv["range"][m].astype(np.float64))
            it_all.append(rv["intensity"][m].astype(np.float64))
        return np.concatenate(r_all), np.concatenate(it_all)

    r_fog, it_fog = sample("dense_fog", C.frame_ids("dense_fog", "train"), n_frames)
    r_cln, _ = sample("kitti_00", C.kitti_frame_ids("00", "train"), n_frames)
    r95 = float(np.percentile(r_fog, 95))
    alpha = float(np.clip(1.498 / max(r95, 1e-6), ALPHA_RANGE[0], ALPHA_RANGE[1]))
    diag_a, diag = fit_alpha(survival_hist(r_fog), survival_hist(r_cln))
    tau = float(np.median(it_fog))
    meta = {"alpha": alpha, "tau": tau,
            "method": "alpha = -ln(0.05)/(2*r95), r95 = 95th pct of dense_fog train ranges",
            "r95_m": r95, "r50_m": float(np.percentile(r_fog, 50)),
            "n_fog_points": int(len(r_fog)), "n_clean_points": int(len(r_cln)),
            "c_fog_echo": C_FOG_ECHO,
            "diagnostic_logratio_fit": {"alpha": diag_a, **diag,
                                        "note": "仅诊断：跨数据集场景不同，斜率不可识别，不用于取值"}}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        _json.dump(meta, f, ensure_ascii=False, indent=2)
    return alpha, tau, meta
