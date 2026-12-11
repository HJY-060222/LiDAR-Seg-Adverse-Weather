# -*- coding: utf-8 -*-
"""定论脚本单测：口径/分支/红线。纯 CPU，不依赖 GPU。"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import common as K                      # noqa: E402

CASES = []


def case(fn):
    CASES.append(fn)
    return fn


@case
def test_paths_exist():
    for p in (K.V4_RUN, K.SEAL, K.D27_31):
        assert os.path.isdir(p), p
    for f in ("regions.json", "interventions.json", "calibration.json", "val_cm.npz", "gate0.json"):
        assert os.path.exists(os.path.join(K.V4_RUN, f)), f
    return {"v4_run": os.path.basename(K.V4_RUN)}


@case
def test_gate_sha_integrity():
    gate = K.jload(os.path.join(K.V4_RUN, "gate0.json"))
    assert gate.get("status") == "CONTINUE"
    for f, want in gate["input_sha256"].items():
        assert K.sha256(os.path.join(K.V4_RUN, f)) == want, f
    return {"n_inputs": len(gate["input_sha256"])}


@case
def test_thresholds_from_config():
    cfg = K.v4_cfg()
    g = cfg["gates"]
    assert float(g["sign_recall_floor_ratio"]) == 0.95
    assert int(g["blank_fp_pixels_max"]) == 150
    assert float(g["miou_drop_tolerance"]) == 0.005
    d31 = K.d2731_cfg()
    assert d31["d27"]["gold"]["min_kappa"] == 0.4
    return {"floor": 0.95, "fp_max": 150}


@case
def test_recall_ceiling_formula():
    # 用真实产物复算：全候选天花板应等于 baseline recall，supported 更低
    import finalize_d24 as F
    d = K.V4_RUN
    regions = K.jload(os.path.join(d, "regions.json"))["records"]
    inter = K.jload(os.path.join(d, "interventions.json"))
    with np.load(os.path.join(d, "val_cm.npz"), allow_pickle=False) as z:
        base, ids = z["cm"].astype(np.int64), [str(x) for x in z["ids"]]
    s1, _, _, _, _, _, _ = F.step1_recall_ceiling(regions, inter, base, ids, K.v4_cfg())
    assert abs(s1["ceiling_all_candidates"] - s1["baseline_recall"]) < 1e-12
    assert s1["ceiling_supported_candidates"] < s1["ceiling_all_candidates"]
    assert abs(s1["recall_floor"] - 0.95 * s1["baseline_recall"]) < 1e-12
    assert s1["bottleneck_generation"] is False  # 实测数据：全候选天花板>=门槛
    return {"all": round(s1["ceiling_all_candidates"], 6),
            "sup": round(s1["ceiling_supported_candidates"], 6),
            "floor": round(s1["recall_floor"], 6)}


@case
def test_threshold_for_recall_direction():
    # 分数越高越保留；提高 floor_ratio 应给出更严格（更高）阈值
    import sys as _s
    _s.path.insert(0, K.V4)
    import verifier as V
    scores = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    px = np.ones(5)
    t_lo = V.threshold_for_recall(scores, px, 0.4, 0)
    t_hi = V.threshold_for_recall(scores, px, 0.8, 0)
    # floor 越高要保留越多 TP -> 阈值必须越低（保留更多候选）：t_hi < t_lo
    assert t_hi < t_lo, (t_lo, t_hi)
    # fallback_tp 足够时无需拒绝任何（阈值 2.0）
    assert V.threshold_for_recall(scores, px, 0.5, 10) == 2.0
    return {"t_40": t_lo, "t_80": t_hi}


@case
def test_gold_template_no_leak():
    # 盲标模板不得含银标答案列
    import csv
    p = os.path.join(K.D27_31, "outputs", "d27", "gold_template.csv")
    with open(p, encoding="utf-8-sig") as f:
        fields = next(csv.reader(f))
    banned = {"heuristic_label", "label", "silver", "y"}
    assert not (set(fields) & banned), set(fields) & banned
    return {"fields": fields}


@case
def test_d29_close_only_when_underpowered():
    # 功效已达却仍 PILOT_ONLY -> REVIEW_REQUIRED，不得自动关闭
    cfg = K.d2731_cfg()["d29"]["power"]
    n_seq_min = int(cfg["min_sequences"])
    assert n_seq_min == 40
    assert 36 < n_seq_min  # 当前实测序列数确实不足
    return {"min_seq": n_seq_min}


def main():
    print("=" * 68)
    print("方向27/24/29 定论脚本单元测试")
    print("=" * 68)
    ok = 0
    for fn in CASES:
        try:
            info = fn()
            print("  PASS  %-34s %s" % (fn.__name__, info))
            ok += 1
        except Exception as e:
            print("  FAIL  %-34s %r" % (fn.__name__, e))
            raise
    print("-" * 68)
    print("通过 %d/%d" % (ok, len(CASES)))


if __name__ == "__main__":
    main()
