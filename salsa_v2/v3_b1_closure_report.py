# -*- coding: utf-8 -*-
"""Build the paper-facing direction-22 logic-closure package from locked artifacts.

Read-only: consumes existing train/val artifacts and the already-locked V2b
final-test summary. It never runs training, inference, or test access.
"""
import os
import sys
import csv
import json
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from v3_b1_closure_audit import OUT, B1ROOT, V3ROOT, FTROOT, audit_sources, required_sources, load_json

ARMS = ("full_v2", "full_lovasz_v2b", "full_lovasz_all_s42",
        "undiluted_maxp", "B1_full")
GATE_LABELS = {
    "delta_F_ge_0.030": "逐帧 ΔF ≥ +0.030",
    "truck_iou_ge_ce": "truck IoU ≥ 同 seed CE",
    "sign_fp_le_150": "无牌帧 sign FP ≤ 150px",
    "pred0_frac_le_1e-4": "有效点 pred==0 比例 ≤ 1e-4",
    "sign_recall_ge_95pct_v2b": "sign 召回 ≥ V2b 95%",
    "sign_iou_and_recall_gt_ce": "sign IoU 与召回均高于 CE",
    "simple_control_frontier": "严格优于简单对照前沿",
}
THRESHOLD_KEYS = {
    "delta_F_ge_0.030": "delta_F",
    "truck_iou_ge_ce": "ce_truck_iou",
    "sign_fp_le_150": "sign_fp",
    "pred0_frac_le_1e-4": "pred0_frac",
    "sign_recall_ge_95pct_v2b": "sign_recall_floor",
    "sign_iou_and_recall_gt_ce": "ce_sign_iou",
    "simple_control_frontier": None,
}


def fmt_num(x, digits=5):
    if x is None:
        return "n/a"
    return f"{float(x):.{digits}f}"


def build_evidence_rows(summary):
    raw = summary.get("raw_argmax_table", {})
    delta = summary.get("delta_vs_ce", {})
    rows = []
    for arm in ARMS:
        if arm not in raw:
            continue
        r = raw[arm]
        rows.append(dict(
            arm=arm,
            F2=fmt_num(r.get("F2_mean")),
            delta_F=fmt_num(delta.get(arm, {}).get("delta_F2"), 5),
            global_miou=fmt_num(r.get("global_miou")),
            excl_sign=fmt_num(r.get("excl_sign")),
            truck_iou=fmt_num((r.get("truck") or {}).get("iou")),
            sign_iou=fmt_num((r.get("sign") or {}).get("iou")),
            sign_recall=fmt_num((r.get("sign") or {}).get("recall_pos"), 4),
            sign_fp=int(round(float(r.get("sign_fp_px") or 0))),
            trunk_fp=int(round(float(r.get("trunk_fp_px") or 0))),
            pred0="n/a" if r.get("pred0_frac") is None else fmt_num(r.get("pred0_frac"), 6),
        ))
    return rows


def build_gate_rows(summary):
    strict = summary.get("strict", {})
    checks = strict.get("checks", {})
    th = strict.get("thresholds", {})
    rows = []
    for key, label in GATE_LABELS.items():
        tkey = THRESHOLD_KEYS.get(key)
        rows.append(dict(gate=key, label=label,
                         status="PASS" if bool(checks.get(key)) else "FAIL",
                         threshold=th.get(tkey) if tkey else None))
    return rows


def build_bundle(src=None, audit=None):
    src = dict(src or required_sources())
    if audit is None:
        audit = audit_sources(src)
    if not audit.get("all_pass"):
        raise RuntimeError("[ABORT] closure audit failed; refusing to write paper-facing report")

    summary = load_json(src["summary"])
    eq = load_json(src["equal_recall"])
    extras = load_json(src["extras"])
    step0 = load_json(src["step0"])
    timing = load_json(src["timing"])
    v2b_final = load_json(src["v2b_final"])
    compare = load_json(src["v3_compare"])
    khs = load_json(src["khs"])

    v2b_verdict = v2b_final.get("verdict", {})
    cond1 = v2b_verdict.get("cond1_dense_fog_f2_abs", {})
    cond2 = v2b_verdict.get("cond2_dense_fog_paired_ci_pos", {})
    cond3 = v2b_verdict.get("cond3_four_weather_mean_nonneg", {})
    strong = dict(
        decision=v2b_verdict.get("decision"),
        dense_fog_f2=cond1.get("value"),
        dense_fog_delta_f2=cond2.get("delta"),
        dense_fog_delta_ci95=cond2.get("frame_ci95"),
        four_weather_mean_delta_f2=cond3.get("mean_delta"),
        v2b_minus_historical=cond3.get("v2b_minus_historical"),
    )

    cmp_info = eq.get("comparisons", {}).get("B1_full_raw_vs_simple_frontier", {})
    candidate = cmp_info.get("candidate", {})
    controls = cmp_info.get("controls", {})
    simple_control = dict(
        candidate_recall=candidate.get("sign_recall_pos"),
        candidate_fp=candidate.get("sign_fp_px"),
        v2b_frontier_fp=controls.get("full_lovasz_v2b", {}).get("frontier_fp"),
        undiluted_frontier_fp=controls.get("undiluted_maxp", {}).get("frontier_fp"),
        pass_simple_control=bool(cmp_info.get("pass_simple_control")),
    )

    sym = extras.get("symmetric_attribution", {})
    attribution = {k: {kk: v[kk] for kk in (
        "n_frames", "mean_dS", "mean_dH", "mean_dF", "sum_check_max_err") if kk in v}
        for k, v in sym.items()}

    claim_boundary = [
        "V2b is the only verified method-level result: frozen four-weather test PASSED_BEYOND_SALSA_V2B.",
        "B1_full is a closed candidate: seed42 failed four hard gates; no seed expansion, no CENet, no V3 test.",
        "B2 label20 neighborhood mechanism is NO-GO under dense_fog seed42; only negative evidence is claimed.",
        "Equal-recall controls are descriptive stop-loss evidence; val curves are not deployment-threshold selection.",
        "OOF applies only to the bias/gate/min_pix layer; it is not whole-model OOF when the backbone saw the fold.",
        "No claim of absent-class supervision superiority, cross-backbone robustness, or independent-domain generalization.",
    ]

    bundle = dict(
        part="方向二十二逻辑闭环包（只读汇总；B1 未访问 test）",
        closure_status="LOGIC_CLOSED_FOR_PAPER" if summary.get("overall") == "NO_GO_SEED42" else "NOT_CLOSED",
        decisions=dict(
            v2b=strong["decision"],
            b1=summary.get("overall"),
            b2=extras.get("notes", {}).get("b2", {}).get("status"),
            recipe_closed=True,
            seed_expansion=summary.get("three_seed_status"),
            cross_backbone=summary.get("cross_backbone_status"),
            test_access="forbidden for B1; V2b final test is a prior locked result",
        ),
        strong_baseline=strong,
        b1_evidence_rows=build_evidence_rows(summary),
        b1_gate_rows=build_gate_rows(summary),
        simple_control=simple_control,
        step0=audit.get("step0", {}),
        training_cost=dict(
            timing_arm=timing.get("arm"),
            single_epoch_seconds=timing.get("seconds"),
            peak_alloc_MiB=timing.get("peak_alloc_MiB"),
            peak_reserved_MiB=timing.get("peak_reserved_MiB"),
            b1_full_seconds=load_json(src["fit_b1"]).get("seconds"),
            undiluted_seconds=load_json(src["fit_undiluted"]).get("seconds"),
        ),
        attribution=dict(
            symmetric_replacement=attribution,
            khs_identity=khs.get("identity"),
            khs_max_abs_err=khs.get("max_abs_err"),
            khs_tol=khs.get("tol"),
            lovasz_coefficient_note=extras.get("notes", {}).get("lovasz_coefficient_correction"),
            lovasz_strict_note=extras.get("notes", {}).get("lovasz_all_strict_judge"),
            oof_boundary=extras.get("notes", {}).get("oof_boundary"),
        ),
        b2=extras.get("notes", {}).get("b2", {}),
        clean_overlap=extras.get("clean_overlap", {}),
        v3_pilot_compare=dict(
            per_arm=compare.get("per_arm", {}),
            delta=compare.get("delta", {}),
        ),
        provenance=audit.get("hashes", {}),
        audit_checks=audit.get("checks", {}),
        claim_boundary=claim_boundary,
    )
    return bundle


def render_markdown(bundle):
    d = bundle
    L = []
    A = L.append
    A("# 方向二十二逻辑闭环报告\n")
    A(f"**闭环状态：{d['closure_status']}**\n")
    A("## 1. 最终裁决\n")
    dec = d["decisions"]
    A(f"- V2b：{dec['v2b']}（冻结四天气 test 已封盘）")
    A(f"- B1：{dec['b1']}；配方关闭，不补 seed123/2024，不上 CENet，不开放 V3 test。")
    A(f"- B2：{dec['b2']}；当前浓雾/seed42/邻域机制下归档为阴性证据。")
    A("")

    A("## 2. 强基线证据（V2b）\n")
    s = d["strong_baseline"]
    A(f"- dense_fog F2 = {fmt_num(s['dense_fog_f2'], 6)}")
    A(f"- dense_fog 对 CE ΔF2 = {fmt_num(s['dense_fog_delta_f2'], 6)}")
    A(f"- frame bootstrap CI95 = {s['dense_fog_delta_ci95']}")
    A(f"- 四天气等权 ΔF2 = {fmt_num(s['four_weather_mean_delta_f2'], 6)}")
    A(f"- 相对历史 SALSA = {fmt_num(s['v2b_minus_historical'], 6)}\n")

    A("## 3. B1 原始 argmax 主表（dense_fog val）\n")
    A("| 臂 | F2 | ΔF | global | excl_sign | truck IoU | sign IoU | sign召回 | sign FP | trunk FP | pred0 |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in d["b1_evidence_rows"]:
        A(f"| {r['arm']} | {r['F2']} | {r['delta_F']} | {r['global_miou']} | {r['excl_sign']} | "
          f"{r['truck_iou']} | {r['sign_iou']} | {r['sign_recall']} | {r['sign_fp']} | {r['trunk_fp']} | {r['pred0']} |")
    A("")

    A("## 4. 严格门槛\n")
    A("| 判据 | 状态 | 阈值 |")
    A("|---|---|---|")
    for r in d["b1_gate_rows"]:
        th = "" if r["threshold"] is None else str(r["threshold"])
        A(f"| {r['label']} ({r['gate']}) | {r['status']} | {th} |")
    A("")

    A("## 5. 简单对照止损\n")
    sc = d["simple_control"]
    A(f"- B1_full 原始点：recall={fmt_num(sc['candidate_recall'], 6)}, sign FP={sc['candidate_fp']}")
    A(f"- V2b 可达前沿 FP：{sc['v2b_frontier_fp']}")
    A(f"- undiluted_maxp 可达前沿 FP：{sc['undiluted_frontier_fp']}")
    A(f"- 严格优势：{sc['pass_simple_control']}；因此 B1 不作原创晋级。\n")

    A("## 6. Step0、成本与归因边界\n")
    st = d["step0"]
    cst = d["training_cost"]
    A(f"- 温度 T_u/T_v={st.get('temperature', {}).get('T_u')}/{st.get('temperature', {}).get('T_v')}，"
      f"λ_d={st.get('lambda_d')}, λ_v={st.get('lambda_v')}")
    A(f"- 单 epoch {cst['single_epoch_seconds']}s，峰值 {cst['peak_alloc_MiB']} MiB / reserved {cst['peak_reserved_MiB']} MiB")
    A(f"- B1_full 训练 {cst['b1_full_seconds']}s；undiluted_maxp {cst['undiluted_seconds']}s")
    for k, v in d["attribution"]["symmetric_replacement"].items():
        A(f"- {k}: ΔS={fmt_num(v.get('mean_dS'), 6)}, ΔH={fmt_num(v.get('mean_dH'), 6)}, "
          f"ΔF={fmt_num(v.get('mean_dF'), 6)}, max_err={v.get('sum_check_max_err'):.2e}")
    A(f"- Lovász 系数：{d['attribution']['lovasz_coefficient_note']}")
    A(f"- 严格判据：{d['attribution']['lovasz_strict_note']}")
    A(f"- OOF 边界：{d['attribution']['oof_boundary']}\n")

    A("## 7. B2 与 clean/overlap\n")
    A(f"- B2：{d['b2'].get('status')} — {d['b2'].get('reason')}")
    for k, v in d["clean_overlap"].items():
        A(f"- {k}: clean={v.get('n_clean')} frames F2={fmt_num(v.get('clean_F2'))}, "
          f"overlap={v.get('n_overlap')} frames F2={fmt_num(v.get('overlap_F2'))}")
    A("")

    A("## 8. 可写与不可写的论文主张\n")
    for i, text in enumerate(d["claim_boundary"], 1):
        A(f"{i}. {text}")
    A("")
    A("## 9. 审计\n")
    A(f"- 闭环审计检查 {len(d['audit_checks'])} 项；全部通过：{all(d['audit_checks'].values())}")
    A("- B1 阶段未访问 test；V2b test 结果是此前已锁定的独立终考，不在本轮重跑。")
    return "\n".join(L)


def write_csv(path, fieldnames, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(OUT, "direction22_closure"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    audit_path = os.path.join(a.out_dir, "direction22_closure_audit.json")
    audit = load_json(audit_path) if os.path.isfile(audit_path) else audit_sources()
    bundle = build_bundle(audit=audit)

    jp = os.path.join(a.out_dir, "direction22_closure.json")
    with open(jp, "w", encoding="utf-8") as fh:
        json.dump(bundle, fh, ensure_ascii=False, indent=2, allow_nan=False)

    rp = os.path.join(a.out_dir, "direction22_closure_report.md")
    with open(rp, "w", encoding="utf-8") as fh:
        fh.write(render_markdown(bundle))

    ev = os.path.join(a.out_dir, "direction22_evidence_table.csv")
    write_csv(ev, ["arm", "F2", "delta_F", "global_miou", "excl_sign", "truck_iou",
                   "sign_iou", "sign_recall", "sign_fp", "trunk_fp", "pred0"],
              bundle["b1_evidence_rows"])
    gp = os.path.join(a.out_dir, "direction22_gate_table.csv")
    write_csv(gp, ["gate", "label", "status", "threshold"], bundle["b1_gate_rows"])

    print(json.dumps(dict(
        status=bundle["closure_status"],
        json=jp, report=rp, evidence_csv=ev, gate_csv=gp,
        arms=len(bundle["b1_evidence_rows"]), gates=len(bundle["b1_gate_rows"]),
    ), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
