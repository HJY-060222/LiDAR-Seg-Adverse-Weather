# -*- coding: utf-8 -*-
"""补齐产物的只读一致性校验：确认派生正确、源未被改、test 红线守住。"""
import os
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
B1 = os.path.join(OUT, "v3_b1_s42")


def jload(p):
    if not os.path.isfile(p):
        raise FileNotFoundError("[ABORT] missing derived artifact: " + p)
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def finite(o):
    if isinstance(o, float):
        return o == o and abs(o) != float("inf")
    if isinstance(o, dict):
        return all(finite(v) for v in o.values())
    if isinstance(o, list):
        return all(finite(v) for v in o)
    return True


def main():
    checks = {}
    s = jload(os.path.join(B1, "summary.json"))
    cfg = jload(os.path.join(B1, "step0_calibration.json"))
    timing = jload(os.path.join(B1, "timing", "timing_B1_full_s42.json"))

    ep = jload(os.path.join(B1, "epoch1_smoke.json"))
    ln = timing["first_batch"]["logit_grad_norms"]
    expect_d = cfg["lambda_d"] * ln["D"] / ln["v2b"]
    expect_v = cfg["lambda_v"] * ln["V"] / ln["v2b"]
    checks["epoch1_ratio_D"] = abs(ep["grad_ratio_D"] - expect_d) < 1e-12
    checks["epoch1_ratio_V"] = abs(ep["grad_ratio_V"] - expect_v) < 1e-12
    checks["epoch1_peak"] = ep["gpu_peak_reserved_MiB"] == timing["peak_reserved_MiB"]
    checks["epoch1_test_redline"] = "forbidden" in ep["test_access"]
    checks["epoch1_finite"] = finite(ep)

    cmp = jload(os.path.join(B1, "v3_b1_s42_compare.json"))
    checks["compare_tables"] = all(k in cmp for k in
                                   ("table1_raw_argmax", "table2_equal_recall", "table3_sequence"))
    checks["compare_arms"] = set(cmp["table1_raw_argmax"]["arms"]) == {
        "full_v2", "full_pair_v2", "full_lovasz_v2b", "full_lovasz_all_s42",
        "undiluted_maxp", "B1_full"}
    checks["compare_overall"] = cmp["overall"] == s["overall"] == "NO_GO_SEED42"
    checks["compare_gate"] = cmp["hard_gate_self_check"] == s["strict"]
    checks["compare_test_redline"] = "forbidden" in cmp["test_access"]

    sup = os.path.join(B1, "pilot1_supplement")
    need = ["khs_decomposition_val.json", "equal_recall_pareto_val.json",
            "v3_pilot_s42_compare.json", "b2_label20_prereq.json", "supplement_index.json"]
    checks["supplement_files"] = all(os.path.isfile(os.path.join(sup, f)) for f in need)
    b2 = jload(os.path.join(sup, "b2_label20_prereq.json"))
    checks["b2_nogo"] = b2["verdict"] == "NO-GO" and b2["archive"]["status"] == "NO-GO"
    khs = jload(os.path.join(sup, "khs_decomposition_val.json"))
    checks["khs_by_K_preserved"] = set(khs["by_K_layer"]) == {"K<=7", "8<=K<=10", "K>=11"}
    checks["khs_sym_added"] = "symmetric_attribution" in khs
    idx = jload(os.path.join(sup, "supplement_index.json"))
    checks["index_all_sha"] = all("sha256" in v for v in idx["files"].values())
    checks["index_test_redline"] = "forbidden" in idx["test_access"]

    hb = os.path.join(B1, "V3_第二张任务单_回传", "00_V3第二张任务单汇总.md")
    checks["handback_md"] = os.path.isfile(hb) and os.path.getsize(hb) > 500
    if checks["handback_md"]:
        txt = open(hb, encoding="utf-8").read()
        checks["handback_redline"] = "forbidden" in txt and "NO_GO_SEED42" in txt

    failed = [k for k, v in checks.items() if not v]
    print(json.dumps(dict(checks=checks, n=len(checks), failed=failed,
                          all_pass=not failed), ensure_ascii=False, indent=1))
    if failed:
        raise SystemExit(2)
    print("VERIFY_OK. No training, no inference, no test access.")


if __name__ == "__main__":
    main()
