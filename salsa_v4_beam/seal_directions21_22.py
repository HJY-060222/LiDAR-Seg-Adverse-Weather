# -*- coding: utf-8 -*-
"""方向二十一（V2b 终考 PASS）与方向二十二（B1 NO_GO）结果封箱。

只读：核对冻结权重 SHA、终考判据、四天气主表、副作用披露；不重跑 test。
封箱输出写入 salsa_v4_beam/outputs/seal/s21_s22/，不改任何既有产物。
"""
import os
import sys
import json
import hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
S2 = os.path.abspath(os.path.join(HERE, os.pardir, "salsa_v2"))
if S2 not in sys.path:
    sys.path.insert(0, S2)

import adapter as A


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def jdump(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if os.path.exists(path):
        os.remove(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    root = A.exp_root()
    s2out = os.path.join(S2, "outputs")
    summ = jload(os.path.join(s2out, "v2b_final_test", "v2b_final_test_summary.json"))
    manifest = jload(os.path.join(s2out, "v2b_final_test", "v2b_final_test_manifest.json"))
    b1 = jload(os.path.join(s2out, "v3_b1_s42", "summary.json"))
    eq = jload(os.path.join(s2out, "v3_b1_s42", "equal_recall_val.json"))
    cfg = A.load_config(os.path.join(HERE, "config.json"))

    # 6 份冻结权重 SHA 复核
    from final_test_v2b import WEIGHTS, wpath
    wcheck = {}
    for key, (rel, want) in WEIGHTS.items():
        p = wpath(*key)
        got = sha(p)
        wcheck[f"{key[0]}_s{key[1]}"] = {"sha256": got, "match": got == want}
    if not all(v["match"] for v in wcheck.values()):
        raise RuntimeError("frozen weight SHA mismatch; abort seal")

    # 终考三项判据复核
    vd = summ["verdict"]
    p3 = [vd["cond1_dense_fog_f2_abs"]["passed"],
          vd["cond2_dense_fog_paired_ci_pos"]["passed"],
          vd["cond3_four_weather_mean_nonneg"]["passed"],
          vd["all_passed"]]
    if not all(p3):
        raise RuntimeError("V2b verdict not all passed; abort seal")

    # 方向二十二判据复核
    b1_gates = b1["strict"]["checks"]
    if b1["overall"] != "NO_GO_SEED42":
        raise RuntimeError("B1 verdict changed; abort seal")

    # 前沿表单位勘误（GPT 指令点名）：FP 单位为「整数总像素 / 32 无牌帧」，
    # 与等召回曲线的「78 帧每帧均值」不同量纲，不可直接比较。
    cmp = eq["comparisons"]["B1_full_raw_vs_simple_frontier"]
    erratum = {
        "part": "方向二十二前沿表 FP 单位勘误归档",
        "candidate_blank_fp_pixels": cmp["candidate"]["sign_fp_px"],
        "candidate_unit": "32 个无牌帧的 sign FP 整数总像素",
        "frontier_unit": "78 帧逐帧 FP 均值（每帧像素）",
        "comparable_directly": False,
        "note": ("两种单位不可直接相减；按 78 折算后 v2b bias=11.731*78=915、"
                 "undiluted bias=11.0*78=858，均大于候选 844。"
                 "且 v2b 仅 1 个模式 covered，strictly_better 仍需 3 模式全覆盖，"
                 "故 simple_control_frontier 维持 FAIL；总体 NO_GO 不变。"),
        "verdict_unchanged": True,
    }

    seal21 = {
        "direction": 21,
        "name": "逐帧 Lovász-Softmax 区域重叠监督（V2b）",
        "status": "SEALED_PASS",
        "decision": "PASS_BEYOND_SALSA_V2B",
        "frozen_weights_sha256": wcheck,
        "verdict": vd,
        "four_weather": summ["four_weather_equal_weight"],
        "side_effects": {
            "blank_sign_fp_dense_fog": "44 -> 700 px",
            "blank_trunk_fp_dense_fog": "3542 -> 7091 px",
            "overlap_sequence": "2018-10-29_16-38-10 (28 frames)",
        },
        "test_access": "frozen test once, lock present, no re-run in seal",
        "test_lock_sha256": sha(os.path.join(s2out, "v2b_final_test", "test_inference_done.json")),
        "red_line": "data.py split in (train,val) guard unchanged",
    }
    seal22 = {
        "direction": 22,
        "name": "缺席类首次误报与误报规模的解耦监督（B1）",
        "status": "SEALED_NO_GO",
        "decision": "NO_GO_SEED42",
        "closure": "LOGIC_CLOSED_FOR_PAPER",
        "strict_checks": b1_gates,
        "unit_erratum": erratum,
        "red_line": "no seed123/2024, no CENet, no test, no post-hoc threshold relax",
    }
    index = {
        "part": "方向21/22 封箱索引",
        "date": "2026-12-09",
        "config_sha256": sha(os.path.join(HERE, "config.json")),
        "sources": {
            "v2b_summary_sha256": sha(os.path.join(s2out, "v2b_final_test", "v2b_final_test_summary.json")),
            "v2b_manifest_sha256": sha(os.path.join(s2out, "v2b_final_test", "v2b_final_test_manifest.json")),
            "b1_summary_sha256": sha(os.path.join(s2out, "v3_b1_s42", "summary.json")),
            "b1_equal_recall_sha256": sha(os.path.join(s2out, "v3_b1_s42", "equal_recall_val.json")),
        },
        "test_access": "forbidden in this seal step",
    }
    out = os.path.join(HERE, "outputs", "seal", "s21_s22")
    jdump(os.path.join(out, "seal_s21_v2b.json"), seal21)
    jdump(os.path.join(out, "seal_s22_b1.json"), seal22)
    jdump(os.path.join(out, "frontier_unit_erratum.json"), erratum)
    jdump(os.path.join(out, "seal_index.json"), index)
    print(json.dumps({"sealed": ["21", "22"], "out": out,
                      "v2b": "PASS", "b1": "NO_GO", "erratum": "archived"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
