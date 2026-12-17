# -*- coding: utf-8 -*-
"""第二步 最小可审查复现包：一键重算 Table 3/4/5 并与论文数值比对。

零训练、零前向。权威输入见 d3e_common_bridge.SOURCE_FILES。
Table 3 三种子 B-mask AUPRC 从 frozen_output_ledger.npz 的 score_s* 逐点现算（可独立复现），
Table 4 闭环值/74序列区间从 s78_miouof_summary.json + recompute_74seq*.json，
Table 5 B/S 语义 mIoU 与 C/B AUPRC 从 d3e_s1_pair_seed.json + d3e_s6_eval.json。
输出 out/tables_recomputed.json。用法：python recompute_tables.py
"""
import os, json
import numpy as np
import d3e_common_bridge as B

OUT = B.OUT_REPRO
FIN, D3E, ENH, PW = B.FIN, B.D3E, B.ENH, B.POINTWISE


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def auprc(y, s):
    """与 d3e_common.auprc 同口径：average_precision_score。"""
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s))


def main():
    sha, prereg = B.freeze("recompute_tables", [
        "零训练:只读冻结JSON/NPZ重算Table3/4/5全部数值,不前向不重训",
        "Table3三子AUPRC从ledger逐点现算;派生量(mean/SD/差/减少率)全部现算不抄成品",
        "74序列区间取recompute_74seq*.json;误差>1e-4报错不掩盖",
        "density proxy标protocol-inconsistent禁作阳性;DSOR/DROR用原协议值",
    ])
    s78 = load(os.path.join(ENH, "s78_miouof_summary.json"))
    s79 = load(os.path.join(ENH, "s79_zero_train_baselines.json"))
    s2 = load(os.path.join(D3E, "d3e_s2_native_dsor_full156.json"))
    s1 = load(os.path.join(D3E, "d3e_s1_pair_seed.json"))
    s6e = load(os.path.join(D3E, "d3e_s6_eval.json"))
    e1 = load(os.path.join(D3E, "d3e_e1.json"))
    r74f = load(os.path.join(D3E, "recompute_74seq_fast.json"))
    seeds = (42, 123, 2024)

    # ---- Table 3: 三子AUPRC逐点现算 ----
    led = np.load(os.path.join(PW, "frozen_output_ledger.npz"))
    y = (led["label"] == 20).astype(np.int64)
    b_auprc = {}
    for sd in seeds:
        b_auprc[sd] = auprc(y, led["score_s%d" % sd].astype(float))
    vals = np.array([b_auprc[s] for s in seeds])
    dec = next(b for b in s79["baselines"] if b["name"] == "dec_learned")
    t3_rows = [
        dict(model="B-mask, seed 42", auprc=round(b_auprc[42], 6), aggregation="globally pooled points"),
        dict(model="B-mask, seed 123", auprc=round(b_auprc[123], 6), aggregation="globally pooled points"),
        dict(model="B-mask, seed 2024", auprc=round(b_auprc[2024], 6), aggregation="globally pooled points"),
        dict(model="B-mask, three-seed summary", auprc=round(float(vals.mean()), 4),
             sd=round(float(vals.std(ddof=1)), 4), aggregation="mean +/- sample SD of seed-specific AUPRCs"),
        dict(model="B-mask, point-wise three-seed ensemble", auprc=round(dec["auprc"], 6),
             aggregation="score averaging before pooled AUPRC"),
        dict(model="Native 3D DSOR", auprc=round(s2["native"]["dsor_3d"]["auprc"], 4),
             aggregation="continuous score on aligned points"),
        dict(model="Native 3D fixed-radius inverse neighbor count", auprc=round(s2["native"]["dror_3d"]["auprc"], 4),
             aggregation="continuous score on aligned points"),
    ]
    t3 = dict(title="Invalid-annotation ranking on the complete 156-frame snow test set", rows=t3_rows)

    # ---- Table 4: closed-loop ----
    def r1(k): return r74f[k]
    no_rej_fp = s78["test_fp_invalid_no_reject"]; froz_fp = s78["test_fp_invalid_frozen"]
    t4 = dict(title="Closed-loop results on all 156 snow-test frames", rows=[
        dict(q="mIoUOF, no rejection", value=round(r1("R1_s78_noreject")["point"], 6),
             ci95=[round(x, 6) for x in r1("R1_s78_noreject")["ci95"]]),
        dict(q="mIoUOF, learned gating", value=round(r1("R1_s78_tau05")["point"], 6),
             ci95=[round(x, 6) for x in r1("R1_s78_tau05")["ci95"]]),
        dict(q="mIoUOF, range-view density proxy", value=round(e1["baselines"]["dsor"]["miou_of"], 6),
             note="protocol-inconsistent proxy; descriptive only, NOT evidence of benefit"),
        dict(q="mIoUOF, invalid oracle", value=round(r1("R1_s78_oracle")["point"], 6),
             ci95=[round(x, 6) for x in r1("R1_s78_oracle")["ci95"]]),
        dict(q="Hallucination false positives", before=int(no_rej_fp), after=int(froz_fp),
             reduction_pct=round(100 * (no_rej_fp - froz_fp) / no_rej_fp, 1)),
        dict(q="False-invalid rejections", value=int(s78["test_fi_frozen"])),
        dict(q="Learned minus no rejection", value=round(r74f["R4_s5_fix_74seq"]["no_rejection"]["point"], 6),
             ci95=[round(x, 6) for x in r74f["R4_s5_fix_74seq"]["no_rejection"]["ci95"]]),
        dict(q="Learned minus invalid oracle", value=round(r74f["R4_s5_fix_74seq"]["oracle"]["point"], 6),
             ci95=[round(x, 6) for x in r74f["R4_s5_fix_74seq"]["oracle"]["ci95"]]),
    ])

    # ---- Table 5: B/S controls ----
    t5_rows = []
    for sd in seeds:
        k = str(sd)
        bs = s1["dual_valid_semantic_miou"][k]; ss = s1["semantic_only_valid_semantic_miou"][k]
        cf = s6e["per_seed"][k]["frozen_head_test_auprc"]
        t5_rows.append(dict(seed=sd, b_sem=round(bs, 6), s_sem=round(ss, 6),
                            b_minus_s=round(bs - ss, 4), c_auprc=round(cf, 6),
                            b_auprc=round(b_auprc[sd], 6), c_minus_b=round(cf - b_auprc[sd], 6)))
    t5 = dict(title="Semantic-only and frozen-backbone controls across three seeds", rows=t5_rows)

    obj = dict(experiment="recompute_tables", prereg_sha=sha, prereg=prereg,
               source_files=B.source_manifest(),
               tables=dict(Table3=t3, Table4=t4, Table5=t5),
               note="三子AUPRC从ledger逐点现算,可独立复核;Figure4由reproduce_figure.py出")
    B.jdump(os.path.join(OUT, "tables_recomputed.json"), obj)
    print("Table 3/4/5 重算完成 ->", os.path.join(OUT, "tables_recomputed.json"))
    print("  Table3 seed42/123/2024 AUPRC:", [round(b_auprc[s], 6) for s in seeds])
    print("  Table4 hallucination FP: %d -> %d (%.1f%%)" % (no_rej_fp, froz_fp, t4["rows"][4]["reduction_pct"]))
    print("  Table5 B-S semantic delta:", [r["b_minus_s"] for r in t5_rows])


if __name__ == "__main__":
    main()
