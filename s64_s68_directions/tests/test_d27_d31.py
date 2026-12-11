# -*- coding: utf-8 -*-
"""方向二十七至三十一的单元测试（纯 NumPy 部分，可在无 GPU 环境运行）。

运行：python tests/test_d27_d31.py
覆盖：空洞单元定义与银标、雾模型物理自洽、截断、加权 ICP 阶段0 门控、
      统计口径（宏F1/kappa/AUROC/Holm/块 bootstrap）、金标解析、PR-AUC 分箱。
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import common as C           # noqa: E402
import fogsim as F           # noqa: E402
import void as V             # noqa: E402
import wicp as WI             # noqa: E402

H, W = C.H, C.W
CASES = []


def case(fn):
    CASES.append(fn)
    return fn


# --------------------------------------------------------------------------- #
# 方向二十七
# --------------------------------------------------------------------------- #
@case
def test_void_shadow_and_attenuation():
    rng = np.full((H, W), 40.0, dtype=np.float32)
    it = np.full((H, W), 0.5, dtype=np.float32)
    m = np.ones((H, W), dtype=bool)
    # 遮挡：rows 36..44 在 col 1000..1010 空缺，两侧 col 999/1011 有 5 m 近表面
    m[36:45, 1000:1011] = False
    rng[36:45, 999] = 5.0
    rng[36:45, 1011] = 5.0
    # 衰减：rows 60..62 在 col 1500..1510 空缺，周围无近表面且强度低
    m[60:63, 1500:1511] = False
    it[58:65, 1495:1516] = 0.2
    units = V.frame_units(rng, it, m, C.CFG["d27"])
    shadow = [u for u in units if u["row"] == 40 and u["col_start"] == 1000]
    assert shadow, "未检出遮挡单元(col 1000)"
    assert shadow[0]["heuristic_label"] == "shadow", shadow[0]
    att = [u for u in units if u["row"] == 61 and u["col_start"] == 1500]
    assert att, "未检出衰减单元(col 1500)"
    assert att[0]["heuristic_label"] == "attenuation", att[0]
    return {"units": len(units), "shadow": shadow[0]["heuristic_label"],
            "att": att[0]["heuristic_label"]}


@case
def test_void_open_gap_excluded():
    """延伸到帧边界/超宽的空隙不算单元（无法与天空/传感器极限区分）。"""
    rng = np.full((H, W), 30.0, dtype=np.float32)
    it = np.full((H, W), 0.5, dtype=np.float32)
    m = np.ones((H, W), dtype=bool)
    m[10, 0:200] = False       # 触碰帧边界
    m[11, 300:300 + 200] = False  # 宽度 200 > max_width(128)
    units = V.frame_units(rng, it, m, C.CFG["d27"])
    assert not [u for u in units if u["row"] in (10, 11)], units
    return {"units": len(units)}


@case
def test_void_unit_ids_stable():
    rng = np.random.default_rng(0)
    m = rng.random((H, W)) > 0.25
    r = np.where(m, rng.uniform(2, 60, size=(H, W)), 0.0).astype(np.float32)
    it = rng.random((H, W)).astype(np.float32)
    a = V.frame_units(r, it, m, C.CFG["d27"])
    b = V.frame_units(r, it, m, C.CFG["d27"])
    assert len(a) == len(b)
    for u, v in zip(a, b):
        assert (u["unit_id"], u["row"], u["col_start"], u["width"]) == \
               (v["unit_id"], v["row"], v["col_start"], v["width"])
    return {"units": len(a)}


@case
def test_void_patch_shape_and_wrap():
    rng = np.random.default_rng(1)
    m = np.ones((H, W), dtype=bool)
    m[20, 2040:2046] = False
    r = np.where(m, 10.0, 0.0).astype(np.float32)
    it = np.full((H, W), 0.3, dtype=np.float32)
    units = V.frame_units(r, it, m, C.CFG["d27"])
    assert units, "应检出跨方位角回绕的单元"
    p = V.patch(r, it, m, units[0]["row"], units[0]["col_start"], units[0]["width"], (32, 64))
    assert p.shape == (4, 32, 64) and p.dtype == np.float32
    assert 0.0 <= p[0].min() and p[0].max() <= 1.0
    return {"units": len(units), "patch": list(p.shape)}


# --------------------------------------------------------------------------- #
# 方向三十/三十一：雾模型
# --------------------------------------------------------------------------- #
@case
def test_fog_delta_r_properties():
    rng = np.random.default_rng(2)
    r = rng.uniform(1.0, 80.0, size=20000)
    it = rng.uniform(0, 1, size=20000)
    out = F.simulate(np.random.default_rng(3), r, it, 0.02)
    keep = out["keep"]
    dr = out["delta_r"][keep]
    assert np.all(dr >= -1e-12), dr.min()
    assert np.all(out["range"][keep] <= r[keep] + 1e-9)
    assert 0 < keep.mean() <= 1.0
    return {"survival": float(keep.mean()), "mean_dr": float(dr.mean())}


@case
def test_fog_monotone_in_alpha():
    rng = np.random.default_rng(4)
    r = rng.uniform(1.0, 80.0, size=30000)
    it = rng.uniform(0, 1, size=30000)
    sur, mdr = [], []
    for a in (0.01, 0.02, 0.04):
        out = F.simulate(np.random.default_rng(5), r, it, a)
        keep = out["keep"]
        sur.append(float(keep.mean()))
        mdr.append(float(np.nanmean(out["delta_r"])))
    assert sur[0] >= sur[1] >= sur[2], sur
    assert mdr[0] <= mdr[1] <= mdr[2] + 1e-9, mdr
    return {"survival": sur, "mean_dr": mdr}


@case
def test_fog_fit_alpha_recovers():
    bins = F.RANGE_BINS
    centers = 0.5 * (bins[:-1] + bins[1:])
    base = np.exp(-0.5 * ((centers - 30.0) / 20.0) ** 2)
    base = base / base.sum()
    a_true = 0.025
    fog = base * np.exp(-2 * a_true * centers)
    fog = fog / fog.sum()
    a, info = F.fit_alpha(fog, base)
    assert a is not None and abs(a - a_true) < 3e-3, (a, a_true)
    return {"alpha_fit": a, "alpha_true": a_true, "r2": info["r2"]}


@case
def test_truncation_limit_is_local_min():
    m = np.ones((H, W), dtype=bool)
    r = np.full((H, W), 30.0, dtype=np.float32)
    r[:, 500] = 12.0  # 一列近表面
    lim = F.truncation_limit(r, m, rows=1, cols=1, margin=0.2)
    assert lim[10, 499] <= 30.0 - 12.0 + 1e-6
    assert np.all(lim >= 0)
    return {"limit_at_neighbour": float(lim[10, 499])}


@case
def test_truncation_not_degenerate_on_uniform_surface():
    """同一表面在邻域里连续延伸时，上限不能被压成 0（否则所有 Delta_r 预测都会被截成 0）。"""
    m = np.ones((H, W), dtype=bool)
    r = np.full((H, W), 25.0, dtype=np.float32)
    lim = F.truncation_limit(r, m, margin=0.2)
    assert float(np.median(lim)) > 10.0, float(np.median(lim))
    return {"median_limit": float(np.median(lim))}


# --------------------------------------------------------------------------- #
# 方向三十：加权 ICP 阶段0 门控
# --------------------------------------------------------------------------- #
@case
def test_icp_selftest_all_pass():
    cases = WI.selftest()
    bad = [c["name"] for c in cases if not c["passed"]]
    assert not bad, bad
    assert len(cases) >= 10
    return {"n_cases": len(cases)}


@case
def test_weighted_procrustes_weight_sensitivity():
    # 真敏感性：同一离群对应，权重越高估计被拉得越偏（单调），而非无噪声下恒真
    src = WI._sample(seed=11, n=1000)
    Rg = WI._rot("z", 5.0)
    tg = np.array([0.3, 0.1, 0.0])
    dst = WI.apply_pose(Rg, tg, src)
    outlier_src = np.array([[60.0, 60.0, 60.0]])
    outlier_dst = np.array([[-50.0, -50.0, -50.0]])  # 与真变换完全冲突的对应
    src2 = np.vstack([src, outlier_src])
    dst2 = np.vstack([dst, outlier_dst])

    def err_for_weight(owo):
        w = np.concatenate([np.ones(len(src)), [owo]])
        R, t, ok = WI.weighted_procrustes(src2, dst2, w)
        te, re_ = WI._err(R, t, Rg, tg)
        return te, ok

    e_low, ok1 = err_for_weight(0.01)
    e_high, ok2 = err_for_weight(1.0)
    assert ok1 and ok2
    assert e_high > e_low + 0.05, (e_low, e_high)  # 高权重离群点显著拉偏 -> 权重确实起作用
    return {"err_low_w": e_low, "err_high_w": e_high}


# --------------------------------------------------------------------------- #
# 统计口径
# --------------------------------------------------------------------------- #
@case
def test_macro_f1_and_iou():
    cm = np.array([[8, 2], [1, 9]], dtype=np.float64)
    f = C.f1_from_cm(cm)
    assert abs(f[0] - 2 * 8 / (2 * 8 + 2 + 1)) < 1e-12
    assert abs(C.macro_f1(cm) - (f[0] + f[1]) / 2) < 1e-12
    assert abs(C.iou_from_cm(cm, 1) - 9 / (9 + 1 + 2)) < 1e-12
    return {"f1": f}


@case
def test_cohen_kappa():
    a = np.array([0, 0, 1, 1, 0, 1])
    k, n = C.cohen_kappa(a, a)
    assert abs(k - 1.0) < 1e-12 and n == 6
    b = np.array([0, 0, 1, 1, 1, 0])
    k2, n2 = C.cohen_kappa(a, b)
    assert -1 <= k2 <= 1 and n2 == 6
    return {"kappa_identical": k, "kappa_half": k2}


@case
def test_auroc_matches_rank_formula():
    y = np.array([1, 0, 1, 0, 0, 1])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    # 正:0.9,0.7,0.4  负:0.8,0.6,0.5 -> 胜出对数
    wins = 0
    pos = [0.9, 0.7, 0.4]
    neg = [0.8, 0.6, 0.5]
    for p in pos:
        for n_ in neg:
            wins += 1 if p > n_ else (0.5 if p == n_ else 0)
    assert abs(C.auroc(y, s) - wins / 9.0) < 1e-12
    # 单类别必须返回 nan（不能靠恒真断言糊弄）
    assert np.isnan(C.auroc(np.array([1, 1]), np.array([0.1, 0.2])))
    return {"auroc": C.auroc(y, s)}


@case
def test_holm():
    # p=[0.01,0.04,0.03], alpha=0.05 -> step-up: 0.03,0.06,0.06 -> 只拒绝 p=0.01 那项
    p = [0.01, 0.04, 0.03]
    adj, rej = C.holm(p, alpha=0.05)
    assert len(rej) == 3
    assert all(abs(a - b) < 1e-12 for a, b in zip(adj, [0.03, 0.06, 0.06]))
    assert rej == [True, False, False]
    return {"adjusted": adj, "reject": rej}


@case
def test_block_bootstrap_ci():
    rng = np.random.default_rng(0)
    vals = rng.normal(1.0, 0.1, size=500)
    groups = np.repeat(np.arange(20), 25)
    r = C.boot_mean_ci(vals, groups, n_boot=500)
    assert r["lo"] < r["point"] < r["hi"]
    assert r["n_blocks"] == 20
    # 单块时无法 bootstrap
    r1 = C.boot_mean_ci(vals[:25], np.zeros(25), n_boot=50)
    assert r1["lo"] is None
    return {"point": r["point"], "lo": r["lo"], "hi": r["hi"]}


@case
def test_paired_delta_ci():
    rng = np.random.default_rng(1)
    a = rng.normal(1.0, 0.2, size=300)
    b = a + 0.05
    g = np.repeat(np.arange(10), 30)
    r = C.boot_paired_mean_delta(a, b, g, n_boot=300)
    assert abs(r["point"] + 0.05) < 1e-9
    assert r["hi"] < 0
    # d=a-b<0（b 比 a 大）：改善证据用 p_le_zero（应大）、p_ge_zero（应小）
    assert r["p_le_zero"] > 0.9 and r["p_ge_zero"] < 0.1
    assert abs(r["p_one_sided"] - r["p_le_zero"]) < 1e-12
    # 所有返回路径都必须带三个 p 键（含空输入早退）
    e = C.boot_paired_mean_delta(np.array([]), np.array([]), np.array([]), n_boot=10)
    for k in ("p_le_zero", "p_ge_zero", "p_one_sided"):
        assert k in e
    return {"delta": r["point"], "hi": r["hi"], "p_le": r["p_le_zero"], "p_ge": r["p_ge_zero"]}


# --------------------------------------------------------------------------- #
# 方向二十七金标协议 / 方向二十八 PR-AUC
# --------------------------------------------------------------------------- #
@case
def test_gold_label_parsing():
    import s64c_void_eval as E
    assert E.parse_label("shadow") == 0
    assert E.parse_label("ATTENUATION") == 1
    assert E.parse_label("遮挡") == 0
    assert E.parse_label("  ") is None
    assert E.parse_label("maybe") is None
    k, n = C.cohen_kappa(np.array([0, 1, 0, 1]), np.array([0, 1, 1, 1]))
    assert n == 4 and -1 <= k <= 1
    return {"kappa": k}


@case
def test_ap_from_hist():
    import s65c_snowcover_eval as E
    edges = np.linspace(0, 1, 1001)
    hist = np.zeros(1000, dtype=np.int64)
    pos = np.zeros(1000, dtype=np.int64)
    pos[990] = 100   # 全部正例集中在最高分箱 -> 完美排序
    ap = E.ap_from_hist(pos, hist, edges)
    assert abs(ap - 1.0) < 1e-9, ap
    return {"ap_perfect": ap}


@case
def test_config_channels_consistency():
    assert len(C.CFG["d30"]["features"]) == 6
    assert C.CFG["d31"]["head"]["in_channels"] == 7
    assert C.CFG["d27"]["model"]["in_channels"] == 4
    assert C.CFG["allowed_splits"] == ["train", "val"]
    assert C.CFG["test_access"] == "forbidden"
    return {"ok": True}


@case
def test_split_guard_rejects_test():
    try:
        C.frame_ids("dense_fog", "test")
    except PermissionError:
        return {"guard": "ok"}
    raise AssertionError("test 访问没有被拒绝")


@case
def test_decision_file_forces_forbidden():
    import os
    # 即便调用方误传 allowed，也必须被强制改回 forbidden
    tag = "__selftest_tmp__"
    C.decision_file(tag, {"status": "SELFTEST", "test_access": "allowed"})
    p = C.out_path(tag, "decision.json")
    d = C.jload(p)
    assert d["test_access"] == "forbidden", d["test_access"]
    os.remove(p)
    try:
        os.rmdir(os.path.join(C.OUT, tag))
    except OSError:
        pass
    return {"test_access": d["test_access"]}


@case
def test_boot_p_and_ci_same_seed():
    # 同一 seed 下重算应完全一致，且 p 与 CI 来自同一批 bootstrap 分布
    a = np.array([1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 1.5, 2.5])
    b = a + 0.3
    g = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    r1 = C.boot_paired_mean_delta(a, b, g, n_boot=200, seed=7)
    r2 = C.boot_paired_mean_delta(a, b, g, n_boot=200, seed=7)
    assert r1 == r2
    # b 恒定比 a 大 -> d=a-b<0 -> p_le 应为 1，p_ge 应为 0
    assert abs(r1["p_le_zero"] - 1.0) < 1e-12 and abs(r1["p_ge_zero"]) < 1e-12
    return {"p_le": r1["p_le_zero"], "p_ge": r1["p_ge_zero"]}


def main():
    print("=" * 70)
    print("方向二十七至三十一 单元测试")
    print("=" * 70)
    ok = 0
    for fn in CASES:
        try:
            info = fn()
            print("  PASS  %-42s %s" % (fn.__name__, info))
            ok += 1
        except Exception as exc:
            print("  FAIL  %-42s %s: %s" % (fn.__name__, type(exc).__name__, exc))
    print("-" * 70)
    print("通过 %d/%d" % (ok, len(CASES)))
    return 0 if ok == len(CASES) else 1


if __name__ == "__main__":
    sys.exit(main())
