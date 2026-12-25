# -*- coding: utf-8 -*-
"""S6-1 全局数字一致性回归审计（换主线后最容易翻车的一步；零训练，只读扫描）。

功能：
  1. 扫描主稿 docx（--docx）正文/摘要/表格/图注，检查旧模型数字残留（LiteUNet 的
     865,183 / 704,245 / 865184 / 0.148291 / 1.36% / risk = 1 - q / dsor_rv 等）
     是否无标签混入新主线；报告命中位置与上下文，供人工核对（不自动改稿）。
  2. 检查正文占位符残留（@@TBL / @CIT）、Table/Figure 引用连续性与编号。
  3. 汇总 S 级各阶段 JSON 的关键数字到一张对照表，便于人工核对摘要/正文/图表一致。

用法：python s6_1_global_number_audit.py --docx <论文.docx>
      python s6_1_global_number_audit.py --docx <论文.docx> --strict
"""
import os
import re
import json
import argparse
import s26_common as X

# 旧 LiteUNet 主结果特有数字：换 T1 后只能带明确标签出现在轻量对照/SI，不得无标签混入新主线
OLD_TOKENS = ["865183", "865,183", "865,184", "704245", "704,245", "0.148291",
              "1.36%", "risk = 1 - q", "risk=1-q", "dsor_rv", "dror_rv",
              "@@TBL", "@CIT", "uated once on the test set"]


def scan_docx(path):
    from docx import Document
    W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
    d = Document(path)
    ps = []
    for i, p in enumerate(d.paragraphs):
        t = "".join(x.text or "" for x in p._p.iter() if x.tag in (W + "t", M + "t"))
        ps.append((i, t))
    return ps, len(d.tables)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", default=None)
    ap.add_argument("--strict", action="store_true", help="发现旧数字残留时以非零码退出")
    ap.add_argument("--out-name", default="s6_1_global_number_audit.json")
    a = ap.parse_args()
    X.arg_root()
    report = dict(experiment="s6_1_global_number_audit", docx=a.docx, old_token_hits={},
                  table_citations={}, figure_citations={}, n_tables=None, n_paragraphs=None)

    if a.docx:
        if not os.path.exists(a.docx):
            raise FileNotFoundError(a.docx)
        ps, nt = scan_docx(a.docx)
        report["n_tables"], report["n_paragraphs"] = nt, len(ps)
        for tok in OLD_TOKENS:
            hits = [(i, t[max(0, t.find(tok) - 60):t.find(tok) + 80]) for i, t in ps if tok in t]
            if hits:
                report["old_token_hits"][tok] = hits
        # 表/图引用检查（非表题段）
        tbl_refs, fig_refs = set(), set()
        for i, t in ps:
            if not re.match(r"^(Table|Figure)\s+\d+\.", t.strip()):
                tbl_refs |= set(int(m.group(1)) for m in re.finditer(r"\bTable\s+(\d{1,2})\b", t))
                fig_refs |= set(int(m.group(1)) for m in re.finditer(r"\bFigure\s+(\d{1,2})\b", t))
        report["table_citations"] = dict(sorted_refs=sorted(tbl_refs), continuous=sorted(tbl_refs) == list(range(1, max(tbl_refs) + 1)) if tbl_refs else True)
        report["figure_citations"] = dict(sorted_refs=sorted(fig_refs), continuous=sorted(fig_refs) == list(range(1, max(fig_refs) + 1)) if fig_refs else True)

    # 汇总 S 级已有 JSON 的关键数字
    keys = ["s1_1_matched_budget.json", "s1_2_budget_sweep.json", "s1_3_calibration_diag.json",
            "s1_4_seqsplit_audit.json", "s2_3_arms_table.json", "s3_4_wads_confirm.json"]
    summary = {}
    for k in keys:
        p = os.path.join(X.OUT, k)
        if os.path.exists(p):
            d = json.load(open(p, encoding="utf-8"))
            summary[k] = {kk: vv for kk, vv in d.items()
                          if kk in ("no_reject_miou_of", "n_rej", "T_fitted_on_val", "verdict",
                                    "advantage_range", "decision", "prereg_sha")}
    report["stage_summary"] = summary
    p = X.jdump(a.out_name, report)
    n_hits = sum(len(v) for v in report["old_token_hits"].values())
    print("S6-1 完成 ->", p, "| 旧数字/占位符命中:", n_hits)
    for tok, hits in report["old_token_hits"].items():
        print("  [%s] %d 处，首处 P%d: %s" % (tok, len(hits), hits[0][0], hits[0][1][:100]))
    if a.strict and n_hits > 0:
        raise SystemExit("strict 模式：发现 %d 处旧数字/占位符残留，人工核实后再投稿" % n_hits)


if __name__ == "__main__":
    main()
