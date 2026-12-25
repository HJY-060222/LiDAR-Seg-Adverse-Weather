# -*- coding: utf-8 -*-
"""S7-1 投稿前小修复算与一致性核对（严格只读、零训练、不自动改稿）。

对应《最新版论文投稿前小修执行清单》第 1/2/5 项：
  1. 主文数字总表：从 step26_S_upgrade 与 step27_sensors_push 的最终缓存 JSON
     汇总主文核心数字（不手工复制旧表格），输出 s7_1_master_numbers.csv / .json；
  2. 稿件一致性核对：扫描论文 docx（摘要、正文、表格、图注），逐条检查总表关键数字
     是否出现在稿件中，并核对占位符、Table/Figure 编号连续性、术语统一；
  3. 复现包 SHA-256 复验：读取 repro_pack_s/SHA256SUMS.txt，逐文件重算 SHA-256，
     报告 OK / MISSING / MISMATCH，供作者确认"代码、缓存和论文数字版本一致"。

设计纪律（与 s6_1 / s26_common 完全一致）：
  - 路径由 __file__ 推导（X.ROOT / X.OUT），严禁中文绝对路径硬编码；
  - 只读所有缓存与稿件，不覆盖任何既有 run / 结果 / 稿件；输出仅写入独立新文件；
  - 阴性 / CI 跨零数字一并登记，不筛选、不加权、不改稿。

用法：
  python s7_1_submission_audit.py
  python s7_1_submission_audit.py --docx "E:/.../论文.docx"
  python s7_1_submission_audit.py --docx "E:/.../论文.docx" --strict
"""
import os
import re
import csv
import json
import argparse
import s26_common as X

OUT = X.OUT
S27 = os.path.join(X.D3E, "step27_sensors_push")


def _jload(path):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _get(d, dotted):
    cur = d
    for k in dotted.split("."):
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        elif isinstance(cur, list) and k.isdigit() and int(k) < len(cur):
            cur = cur[int(k)]
        else:
            return None
    return cur


def build_master_ledger():
    """(name, value_str, source_json, field_path, estimand/note) 从最终缓存构建主文数字总表。"""
    F = "s_paper_final_verified_numbers.json"
    v = _jload(os.path.join(OUT, F)) or {}
    S27F = "s27_01_safety_gate_eval.json"
    sv = _jload(os.path.join(S27, S27F)) or {}
    t1 = (sv.get("results") or {}).get("T1") or {}
    pm = t1.get("per_metric") or {}
    wads = _jload(os.path.join(OUT, "s3_4_wads_confirm.json")) or {}
    ss = _jload(os.path.join(OUT, "s3_5_snowyscenes_T1.json")) or {}
    arms = _jload(os.path.join(OUT, "s2_3_arms_table.json")) or {}
    s27_03 = _jload(os.path.join(S27, "s27_03_coverage_risk_audit.json")) or {}
    s27_06 = _jload(os.path.join(S27, "s27_06_gpu_profile.json")) or {}
    forest = _jload(os.path.join(S27, "s27_02_forest.json")) or {}

    def ci(pair, digits=6):
        if not pair or len(pair) != 2:
            return "n/a"
        return "[%.{}f, %.{}f]".format(digits, digits) % (pair[0], pair[1])

    def pm_ci(key, digits=4):
        p = (pm.get(key) or {}).get("paired") or {}
        c = p.get("ci95")
        return ci(c, digits)

    c42 = _get(v, "T1.closed_loop_seed42base") or {}
    rows = [
        ("T1 head params", _get(v, "parameter_counts.head_params"), F, "parameter_counts.head_params", "1,602-parameter decidability head"),
        ("T1 head parameter share", _get(v, "parameter_counts.head_share_of_backbone_plus_head"), F, "parameter_counts.head_share_of_backbone_plus_head", "0.022837% of backbone+head"),
        ("T1 no-reject mIoUOF (seed42 base)", c42.get("no_reject_miou_of"), F, "T1.closed_loop_seed42base.no_reject_miou_of", "seed-42 T2 semantic base"),
        ("T1 gated mIoUOF (seed42 base)", c42.get("gated_miou_of"), F, "T1.closed_loop_seed42base.gated_miou_of", "tau=0.40 frozen on validation"),
        ("T1 paired mIoUOF gain", c42.get("delta_point"), F, "T1.closed_loop_seed42base.delta_point", "10,000 x 74-seq block paired CI " + ci(c42.get("delta_ci95"))),
        ("T1 hallucination suppression (pooled)", c42.get("hallucination_suppression"), F, "T1.closed_loop_seed42base.hallucination_suppression", "46.03%; 722,389 hallucinations removed"),
        ("T1 valid retention (pooled)", c42.get("valid_retention"), F, "T1.closed_loop_seed42base.valid_retention", "96.28%"),
        ("T1 hallucination rate no->gated", "%s -> %s" % ((pm.get("hallucination_rate") or {}).get("no_reject"), (pm.get("hallucination_rate") or {}).get("gated")), S27F, "results.T1.per_metric.hallucination_rate", "delta " + ci(((pm.get("hallucination_rate") or {}).get("paired") or {}).get("ci95"), 4)),
        ("T1 safety-critical hallucination delta", ((pm.get("safety_hallucination_rate") or {}).get("paired") or {}).get("mean"), S27F, "results.T1.per_metric.safety_hallucination_rate.paired.mean", "CI " + pm_ci("safety_hallucination_rate") + " (classes 1-8)"),
        ("T1 valid safety-class misclass delta", ((pm.get("safety_valid_misclass") or {}).get("paired") or {}).get("mean"), S27F, "results.T1.per_metric.safety_valid_misclass.paired.mean", "CI " + pm_ci("safety_valid_misclass") + " (spans 0, insufficient)"),
        ("T1 valid-only selective risk delta", ((pm.get("selective_risk_valid") or {}).get("paired") or {}).get("mean"), S27F, "results.T1.per_metric.selective_risk_valid.paired.mean", "CI " + pm_ci("selective_risk_valid")),
        ("LiteUNet hallucination suppression (seq-mean)", t1.get("hallucination_suppression"), S27F, "results.T1.hallucination_suppression", "T1 per-sequence mean 0.4458"),
        ("Uplift new_Spre - old_S semantic mIoU", _get(arms, "paired_delta_miou.new_Spre_minus_old_S.mean"), "s2_3_arms_table.json", "paired_delta_miou.new_Spre_minus_old_S.mean", "CI " + ci(_get(arms, "paired_delta_miou.new_Spre_minus_old_S.ci95"))),
        ("Learned AUARC (0.80-1.00) vs MSP", "%s vs %s" % (_get(s27_03, "auarc_080_100.learned"), _get(s27_03, "auarc_080_100.msp")), "s27_03_coverage_risk_audit.json", "auarc_080_100", "learned worse on valid-only selective risk"),
        ("WADS T1 confirmation split SHA-256", wads.get("lock_sha256"), "s3_4_wads_confirm.json", "lock_sha256", "locally hash-locked, 5 conf sequences"),
        ("WADS T1 confirmation points", wads.get("n_conf"), "s3_4_wads_confirm.json", "n_conf", "1,432,124 active-snow positives (14.66%)"),
        ("Snowy Scenes T1 AUPRC", ss.get("auprc"), "s3_5_snowyscenes_T1.json", "auprc", "non-equivalent class-28 physical snow; 1006 frames"),
        ("GPU inference fps (batch 4)", _get(s27_06, "rows.0.frames_per_sec"), "s27_06_gpu_profile.json", "rows[0].frames_per_sec", "model-forward timing on random input only"),
    ]
    # 森林图 AUPRC 行（WADS / Snowy Scenes）
    for i, r in enumerate(forest.get("rows") or []):
        if r.get("metric") == "AUPRC":
            rows.append(("Forest row %d: %s" % (i + 1, r.get("dataset", ""))[:64],
                         "learned %s / base %s" % (r.get("learned"), r.get("baseline")),
                         "s27_02_forest.json", "rows[%d]" % i, str(r.get("verdict", ""))))
    return rows


def scan_docx(path):
    from docx import Document
    W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
    d = Document(path)
    ps = []
    for i, p in enumerate(d.paragraphs):
        t = "".join(x.text or "" for x in p._p.iter() if x.tag in (W + "t", M + "t"))
        ps.append((i, t))
    tbl_text = "\n".join(c.text for tb in d.tables for r in tb.rows for c in r.cells)
    return ps, tbl_text, len(d.tables)


def verify_sha256sums(pack_dir, root):
    sums_path = os.path.join(pack_dir, "SHA256SUMS.txt")
    if not os.path.isfile(sums_path):
        return dict(status="NO_SHA256SUMS", path=sums_path)
    ok = miss = bad = 0
    bad_list, miss_list = [], []
    with open(sums_path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or "  " not in line:
                continue
            want, rel = line.split("  ", 1)
            fp = os.path.join(root, rel.replace("/", os.sep))
            if not os.path.isfile(fp):
                miss += 1; miss_list.append(rel); continue
            got = X.sha256_file(fp)
            if got.lower() == want.lower():
                ok += 1
            else:
                bad += 1; bad_list.append(rel)
    return dict(status="OK" if (miss == 0 and bad == 0) else "ISSUE",
                ok=ok, missing=miss, mismatch=bad,
                missing_files=miss_list[:20], mismatch_files=bad_list[:20])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", default=None, help="主稿 docx 路径；缺省则仅生成数字总表与 SHA256 复验")
    ap.add_argument("--strict", action="store_true", help="发现占位符或 SHA256 问题时以非零码退出")
    ap.add_argument("--pack-dir", default=None, help="复现包目录，缺省 <ROOT>/repro_pack_s")
    ap.add_argument("--out-name", default="s7_1_submission_audit.json")
    a = ap.parse_args()

    rows = build_master_ledger()
    csv_path = os.path.join(OUT, "s7_1_master_numbers.csv")
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "value_from_cache", "source_json", "field_path", "estimand_or_note"])
        for name, val, src, fld, note in rows:
            w.writerow([name, "" if val is None else val, src, fld, note])

    report = dict(experiment="s7_1_submission_audit",
                  n_master_rows=len(rows),
                  master_csv=os.path.basename(csv_path),
                  sha256_repro_pack=None, docx_check=None)

    pack = a.pack_dir or os.path.join(X.ROOT, "repro_pack_s")
    report["sha256_repro_pack"] = verify_sha256sums(pack, X.ROOT)

    if a.docx:
        if not os.path.isfile(a.docx):
            raise FileNotFoundError(a.docx)
        ps, tbl_text, nt = scan_docx(a.docx)
        full = "\n".join(t for _, t in ps) + "\n" + tbl_text
        placeholders = {}
        for tok in ["xxxxx", "TODO", "TBD", "@@TBL", "@CIT", "Table Table", "Figure Figure"]:
            hits = [i for i, t in ps if tok in t]
            if hits:
                placeholders[tok] = hits
        # 稿件是否包含关键数字（字符串核对，末位四舍五入容差由人工核实）
        key_tokens = ["0.7510", "0.2804", "0.142351", "0.148291", "0.270216", "0.288035",
                      "0.017819", "0.5542", "0.0761", "0.1206", "0.0444", "0.4458",
                      "0.8036", "0.8739", "0.7837", "0.7277", "0.3033", "0.1646",
                      "1602", "0.022837", "249.3", "0.012147", "0.022876"]
        missing_nums = [tok for tok in key_tokens if tok not in full]
        tbl_refs = set(int(m) for _, t in ps for m in re.findall(r"Table\s+(\d+)", t))
        fig_refs = set(int(m) for _, t in ps for m in re.findall(r"Figure\s+(\d+)", t))
        report["docx_check"] = dict(
            path=os.path.abspath(a.docx), n_paragraphs=len(ps), n_tables=nt,
            placeholders=placeholders,
            missing_key_numbers=missing_nums,
            table_refs_continuous=sorted(tbl_refs) == list(range(1, max(tbl_refs) + 1)) if tbl_refs else False,
            figure_refs_continuous=sorted(fig_refs) == list(range(1, max(fig_refs) + 1)) if fig_refs else False,
            literal_tau_count=len(re.findall(r"\btau\b", full)),
            greek_tau_count=full.count("τ"),
            mIoUOF_count=full.count("mIoUOF"),
            abstract_words=len(ps[6][1].split()) if len(ps) > 6 else None,
        )

    p = X.jdump(a.out_name, report)
    print("S7-1 完成 ->", p)
    print("  主文数字总表 ->", csv_path, "(%d rows)" % len(rows))
    sh = report["sha256_repro_pack"]
    print("  SHA256 复验:", sh.get("status"), "OK=%s missing=%s mismatch=%s" % (sh.get("ok"), sh.get("missing"), sh.get("mismatch")))
    if report["docx_check"]:
        dc = report["docx_check"]
        print("  稿件核对: 占位符=%d 缺关键数字=%d Table连续=%s Figure连续=%s tau字面=%d 摘要词数=%s" % (
            len(dc["placeholders"]), len(dc["missing_key_numbers"]),
            dc["table_refs_continuous"], dc["figure_refs_continuous"],
            dc["literal_tau_count"], dc["abstract_words"]))
        if dc["missing_key_numbers"]:
            print("    缺号:", dc["missing_key_numbers"])
    if a.strict:
        issues = []
        if report["sha256_repro_pack"].get("status") == "ISSUE":
            issues.append("SHA256 mismatch/missing")
        if report["docx_check"] and (report["docx_check"]["placeholders"] or report["docx_check"]["missing_key_numbers"]):
            issues.append("docx placeholders or missing key numbers")
        if issues:
            raise SystemExit("strict 模式发现问题：" + "; ".join(issues))


if __name__ == "__main__":
    main()
