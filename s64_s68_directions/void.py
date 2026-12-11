# -*- coding: utf-8 -*-
"""方向二十七：空洞单元定义、银标规则与窗口抽取（全部冻结在 config.json["d27"]）。

单元定义（预注册）：
  单个 ring 行内、左右两侧都被有效回波夹住的一段连续无回波方位区间（方位角环绕）。
  宽度落在 [min_width_cols, max_width_cols] 之外的不算单元：
    - 太窄：投影量化噪声；
    - 太宽或延伸到帧边界：无法与"天空/传感器极限"区分，物理上不构成可判别的空洞。
  纵向连续性不作为单元定义，而作为银标特征（coh_rows），因为"连续扇区"讨论的是
  同一个物理表面被遮挡后跨越多条 ring 的方位一致性。

银标（几何启发式，非真值）：
  shadow      ：边界与近距表面对齐（r_exp - r_shoulder >= gap_shadow_m）且近距边界
                在纵向连贯 >= coh_min_rows 行；
  attenuation ：无纵向连贯，且期望回波在远距（>= att_min_range_m）且边界回波强度显著低于
                同距离局部中位数；
  ambiguous   ：其余，不进监督、只统计覆盖率。
"""
import numpy as np

MAX_W = 2048  # 仅作默认图像宽度参考；方位环绕实际用 frame.shape[1]，不再硬编码


def row_runs(frame_mask, min_width, max_width, wrap=True):
    """返回该帧每个行内被有效回波夹住的段：(row, start, width)。"""
    H, W = frame_mask.shape
    out = []
    for h in range(H):
        m = frame_mask[h]
        nv = int(m.sum())
        if nv < 2 or nv == W:
            continue
        idx_valid = np.nonzero(m)[0]
        # 用有效回波把该行切成若干区间；区间两端由有效回波界定
        if wrap:
            # 找第一个空隙：若首列有效，则区间从该处开始，末尾再绕回
            gaps = []
            prev = idx_valid[-1] - W  # 负数，代表绕回
            for c in idx_valid:
                if c - prev > 1:
                    gaps.append((prev + 1, c - 1))
                prev = c
            for g0, g1 in gaps:
                width = g1 - g0 + 1
                if width < min_width or width > max_width:
                    continue
                out.append((h, g0 % W, width))
        else:
            prev = -1
            for c in list(idx_valid) + [W]:
                if c - prev > 1:
                    g0, g1 = prev + 1, c - 1
                    width = g1 - g0 + 1
                    if g0 > 0 and g1 < W - 1 and min_width <= width <= max_width:
                        out.append((h, g0, width))
                prev = c
    return out


def _cols(start, width, W):
    return (np.arange(start, start + width) % W).astype(np.int64)


def expected_range(frame_range, frame_mask, row, start, width, expect_rows):
    """邻域自适应期望回波：上下各 expect_rows 行在同一方位扇区（外扩 2 列）的中位距离。"""
    H, W = frame_range.shape
    cols = _cols(start - 2, width + 4, W)
    vals = []
    for dh in range(-expect_rows, expect_rows + 1):
        if dh == 0:
            continue
        h = row + dh
        if h < 0 or h >= H:
            continue
        m = frame_mask[h][cols]
        if m.any():
            vals.append(frame_range[h][cols][m])
    if not vals:
        return np.nan
    v = np.concatenate(vals)
    v = v[np.isfinite(v) & (v > 0)]
    return float(np.median(v)) if len(v) else np.nan


def shoulder(frame_range, frame_mask, row, col, side, search=64):
    """在同一行找最近的有效回波（side=-1 向左，+1 向右，方位角环绕）。"""
    H, W = frame_range.shape
    for k in range(1, search + 1):
        c = (col + side * k) % W
        if frame_mask[row, c]:
            r = float(frame_range[row, c])
            if np.isfinite(r) and r > 0:
                return c, r
    return -1, np.nan


def coherence(frame_range, frame_mask, row, col, r_exp, expect_rows, near_ratio):
    """纵向连贯度：同一个边界列在上下若干行里是否为"更近的表面"。"""
    H, frame_w = frame_range.shape
    if not np.isfinite(r_exp):
        return 0, 0
    c = col % frame_w  # 用实际图像宽度环绕，不再硬编码 2048
    thr = near_ratio * r_exp
    hits = []
    for dh in range(-expect_rows, expect_rows + 1):
        h = row + dh
        if h < 0 or h >= H:
            continue
        if frame_mask[h, c]:
            r = float(frame_range[h, c])
            hits.append(bool(np.isfinite(r) and 0 < r <= thr))
        else:
            hits.append(False)
    return int(sum(hits)), int(len(hits))


def local_intensity_median(frame_range, frame_mask, frame_it, row, r_exp, expect_rows, half_bin=5.0):
    """与期望距离同量级（±half_bin 米）的有效回波强度中位数。"""
    H, _ = frame_range.shape
    if not np.isfinite(r_exp):
        return np.nan
    h0, h1 = max(0, row - expect_rows), min(H - 1, row + expect_rows)
    r = frame_range[h0:h1 + 1]
    m = frame_mask[h0:h1 + 1]
    it = frame_it[h0:h1 + 1]
    sel = m & np.isfinite(r) & (np.abs(r - r_exp) <= half_bin)
    if not sel.any():
        return np.nan
    return float(np.median(it[sel]))


def unit_stats(frame_range, frame_it, frame_mask, row, start, width, rule):
    """单个空洞单元的几何/强度统计与银标。"""
    W = frame_range.shape[1]
    r_exp = expected_range(frame_range, frame_mask, row, start, width, int(rule["expect_rows"]))
    c_l, r_l = shoulder(frame_range, frame_mask, row, start, -1)
    c_r, r_r = shoulder(frame_range, frame_mask, row, start + width, +1)
    coh_l, n_l = coherence(frame_range, frame_mask, row, start - 1, r_exp,
                           int(rule["expect_rows"]), float(rule["coh_near_ratio"]))
    coh_r, n_r = coherence(frame_range, frame_mask, row, start + width, r_exp,
                           int(rule["expect_rows"]), float(rule["coh_near_ratio"]))
    coh = max(coh_l, coh_r)
    near = np.nanmin([r_l, r_r]) if np.isfinite(r_l) or np.isfinite(r_r) else np.nan
    gap = (r_exp - near) if (np.isfinite(r_exp) and np.isfinite(near)) else np.nan
    it_left = float(frame_it[row, c_l]) if c_l >= 0 else np.nan
    it_right = float(frame_it[row, c_r]) if c_r >= 0 else np.nan
    it_sh = np.nanmean([it_left, it_right])
    it_med = local_intensity_median(frame_range, frame_mask, frame_it, row, r_exp,
                                    int(rule["expect_rows"]))
    label = silver_label(r_exp, gap, coh, it_sh, it_med, rule)
    return {
        "row": int(row), "col_start": int(start), "width": int(width),
        "r_left": r_l, "r_right": r_r, "r_exp": r_exp, "gap": gap,
        "coh": int(coh), "coh_left": int(coh_l), "coh_right": int(coh_r),
        "coh_denom": int(max(n_l, n_r)),
        "it_left": it_left, "it_right": it_right, "it_shoulder": it_sh,
        "it_local_median": it_med,
        "heuristic_label": label,
    }


def silver_label(r_exp, gap, coh, it_sh, it_med, rule):
    if not np.isfinite(r_exp):
        return "ambiguous"
    if (coh >= int(rule["coh_min_rows"]) and np.isfinite(gap)
            and gap >= float(rule["gap_shadow_m"]) and r_exp >= float(rule["min_shadow_range_m"])):
        return "shadow"
    if (coh < int(rule["coh_min_rows"]) and r_exp >= float(rule["att_min_range_m"])
            and np.isfinite(it_sh) and np.isfinite(it_med) and it_med > 1e-9
            and it_sh <= float(rule["att_intensity_ratio"]) * it_med):
        return "attenuation"
    return "ambiguous"


LABELS = ("shadow", "attenuation", "ambiguous")
LABEL_TO_INT = {"shadow": 0, "attenuation": 1, "ambiguous": -1}


def patch(frame_range, frame_it, frame_mask, row, start, width, patch_hw=(32, 64)):
    """抽 (4,32,64) 窗口：range/64、intensity、mask、ring/63。

    列按方位角环绕取样；宽度超过窗口列数时按最近邻降采样，保证整个单元落在窗内。
    """
    ph, pw = int(patch_hw[0]), int(patch_hw[1])
    H, W = frame_range.shape
    half_r = ph // 2
    # 列：以单元中心为轴，宽度不足补边，超宽则降采样
    center = start + width / 2.0
    if width <= pw:
        cols = (np.arange(pw) - pw // 2 + int(round(center))).astype(np.int64) % W
    else:
        cols = (np.round(np.linspace(center - width / 2.0, center + width / 2.0 - 1, pw)).astype(np.int64)) % W
    rows = np.arange(ph) - half_r + int(row)
    out = np.zeros((4, ph, pw), dtype=np.float32)
    ok_row = (rows >= 0) & (rows < H)
    r = np.zeros((ph, pw), dtype=np.float32)
    i = np.zeros((ph, pw), dtype=np.float32)
    m = np.zeros((ph, pw), dtype=np.float32)
    ring = np.zeros((ph, pw), dtype=np.float32)
    if ok_row.any():
        rr = frame_range[rows[ok_row]][:, cols]
        ii = frame_it[rows[ok_row]][:, cols]
        mm = frame_mask[rows[ok_row]][:, cols]
        r[ok_row] = np.where(mm, rr, 0.0)
        i[ok_row] = np.where(mm, ii, 0.0)
        m[ok_row] = mm.astype(np.float32)
        ring[ok_row] = ((H - 1 - rows[ok_row])[:, None] / float(H - 1)).astype(np.float32)
    out[0] = np.clip(r / 64.0, 0.0, 1.0)
    out[1] = np.clip(i, 0.0, 1.0)
    out[2] = m
    out[3] = ring
    return out


def frame_units(frame_range, frame_it, frame_mask, cfg):
    """一帧内全部合格单元（按 row, col_start 排序，unit_id 即该序号的索引）。"""
    vcfg = cfg["void"]
    rule = cfg["rule"]
    runs = row_runs(frame_mask, int(vcfg["min_width_cols"]), int(vcfg["max_width_cols"]),
                    wrap=bool(vcfg["wrap_azimuth"]))
    runs.sort(key=lambda t: (t[0], t[1]))
    units = []
    for (h, s, w) in runs:
        st = unit_stats(frame_range, frame_it, frame_mask, h, s, w, rule)
        st["unit_id"] = len(units)
        units.append(st)
    return units


def count_by_label(units):
    c = {k: 0 for k in LABELS}
    for u in units:
        c[u["heuristic_label"]] = c.get(u["heuristic_label"], 0) + 1
    return c
