# -*- coding: utf-8 -*-
"""方向29 功效补足实验 单测（纯 NumPy，不跑 V2b 前向）。"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
sys.path.insert(0, PARENT)
import dr_common as R  # noqa: E402

CASES = []


def case(fn):
    CASES.append(fn)
    return fn


@case
def test_merged_seq_id_unique_across_weather():
    a = R.merged_seq_id("snow", "2018-02-04_12-20-52_00100")
    b = R.merged_seq_id("light_fog", "2018-02-04_12-20-52_00300")
    assert a != b, "跨天气同名序列未区分"
    assert a.startswith("snow|") and b.startswith("light_fog|")
    assert R.weather_of_merged(a) == "snow"
    return {"a": a, "b": b}


@case
def test_label_threshold_from_train_only():
    # 阈值只用 train 序列的分位，不受 val 极端密度影响
    tr = np.array([1.0, 2.0, 3.0, 4.0])
    va = np.array([100.0])
    thr = np.quantile(tr, 0.75)
    labels_tr = (tr > thr).astype(int)
    labels_va = (va > thr).astype(int)  # val 沿用同一阈值
    assert thr == 3.25
    assert labels_tr.tolist() == [0, 0, 0, 1]
    assert labels_va[0] == 1
    return {"thr": thr}


@case
def test_loso_folds_sequence_disjoint():
    groups = np.array(["dense_fog|A", "dense_fog|A", "snow|B", "rain|C"])
    uniq = sorted(set(groups.tolist()))
    for g in uniq:
        te = groups == g
        assert te.sum() >= 1
        assert not any((groups[k] == g) for k in np.nonzero(~te)[0])
    return {"n_seq": len(uniq)}


@case
def test_color_mapping_decision_branches():
    # 功效不达标 -> 黄；达标且不达标判据 -> 红；达标且全过 -> 绿
    def verdict(powered, ok):
        if not powered:
            return "PILOT_ONLY", "黄"
        return ("GO", "绿") if ok else ("NO_GO", "红")
    assert verdict(False, True) == ("PILOT_ONLY", "黄")
    assert verdict(True, False) == ("NO_GO", "红")
    assert verdict(True, True) == ("GO", "绿")
    return {"ok": True}


@case
def test_auroc_permutation_identity():
    y = np.array([1, 0, 1, 0])
    s = np.array([0.9, 0.1, 0.8, 0.2])
    assert abs(R.auroc(y, s) - 1.0) < 1e-12
    return {"auroc": R.auroc(y, s)}


@case
def test_holm_monotone():
    p = [0.01, 0.04, 0.03]
    adj, rej = R.holm(p, alpha=0.05)
    assert all(adj[i] <= adj[i + 1] + 1e-12 for i in range(2))
    return {"adj": adj}


@case
def test_power_gate_values():
    gate = R.CFGD29["power"]
    assert int(gate["min_sequences"]) == 40
    assert int(gate["min_positives"]) == 8
    gates = R.CFGD29["gates"]
    assert abs(float(gates["auroc"]) - 0.75) < 1e-12
    return {"gate": gate}


@case
def test_eval_verdict_branches():
    import eval as EV
    gate = {"auroc": 0.75, "ci_lower": 0.5}
    # 功效不足 -> 黄，无论其他门
    assert EV.verdict(False, True, True, True, True, 0.9, 0.7, 36, 11, gate)[:2] == ("PILOT_ONLY", "黄")
    # 功效达标 + 全过 -> 绿
    assert EV.verdict(True, True, True, True, True, 0.82, 0.61, 300, 90, gate)[:2] == ("GO", "绿")
    # 功效达标 + AUROC 不足 -> 红（正式否证）
    assert EV.verdict(True, False, True, True, True, 0.57, 0.51, 300, 90, gate)[:2] == ("NO_GO", "红")
    # 功效达标 + CI 不达标 -> 红
    assert EV.verdict(True, True, False, True, True, 0.82, 0.45, 300, 90, gate)[:2] == ("NO_GO", "红")
    return {"branches": "ok"}


@case
def test_power_red_confidence_increasing():
    import power as P
    vals = [P.red_confidence(0.5685, n) for n in (40, 80, 120, 240)]
    assert all(vals[i] <= vals[i + 1] + 1e-9 for i in range(3)), vals
    assert vals[-1] > 0.9, vals  # 240序列时应有>90%把握判红
    return {"red@40/80/120/240": [round(x, 3) for x in vals]}


@case
def test_decision_file_forces_forbidden():
    # 纯函数验证：即便调用方传 allowed，也被强制为 forbidden（不写盘）
    d = R.force_forbidden({"status": "X", "test_access": "allowed"})
    assert d["test_access"] == "forbidden"
    d2 = R.force_forbidden({"status": "X"})  # 缺省也必须补 forbidden
    assert d2["test_access"] == "forbidden"
    return {"forced": True}


def main():
    print("== d29_power_red unit tests ==")
    ok = 0
    for fn in CASES:
        try:
            r = fn()
            print("  PASS", fn.__name__, r if len(str(r)) < 120 else "")
            ok += 1
        except Exception as e:
            print("  FAIL", fn.__name__, repr(e))
            raise
    print("%d/%d passed" % (ok, len(CASES)))


if __name__ == "__main__":
    main()
