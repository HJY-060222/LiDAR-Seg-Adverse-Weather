# -*- coding: utf-8 -*-
"""第二步：把重算的 Table 3/4/5 数值与论文 DOCX 逐一比对（容差1e-4）。

读 out/tables_recomputed.json 与论文 docx 的表3/4/5，逐格比对数值；
发现不一致打印差异并退出码非0（不放宽、不改论文）。
用法：python compare_with_paper.py
"""
import os, json, re, sys
import docx
import d3e_common_bridge as B

DOCX = os.path.join(B.ROOT, "..", "Learning Semantic Decidability in Snowy LiDAR Point Clouds with Explicit Invalid-Label Supervision.docx")
DOCX = os.path.normpath(DOCX)


def nums(text):
    """从单元格提取全部浮点数（含ASCII负号、Unicode减号U+2212、逗号千分位、区间）。"""
    text = text.replace(",", "").replace("\u2212", "-").replace("\u2013", "-")
    return [float(x) for x in re.findall(r"-?\d+\.?\d*", text)]


def find_table(doc, first_cell):
    """按表头【第一格】精确匹配（关键词会误命中：多个表含AUPRC/mIoU字样）。"""
    for t in doc.tables:
        if t.rows and t.rows[0].cells[0].text.strip() == first_cell:
            return t
    return None


def main():
    rec = json.load(open(os.path.join(B.OUT_REPRO, "tables_recomputed.json"), encoding="utf-8"))
    doc = docx.Document(DOCX)
    t3 = find_table(doc, "Model or score")   # Table 3
    t4 = find_table(doc, "Quantity")         # Table 4
    t5 = find_table(doc, "Seed")             # Table 5
    ok, fails = True, []

    def cmp(label, got, paper_cells, tol=1e-4):
        pv = nums(" ".join(paper_cells))
        if not pv or abs(pv[0] - got) > tol:
            fails.append("%s: recomputed=%s paper=%s" % (label, got, pv[:3]))
            print("  [FAIL] %s: 重算%.6f vs 论文%s" % (label, got, pv[:3]))
        else:
            print("  [OK] %s: %.6f" % (label, got))

    # Table3: 7行, 每行第2列AUPRC（首行是表头）
    r3 = rec["tables"]["Table3"]["rows"]
    if t3:
        for i, row in enumerate(r3):  # r3无表头7行; 论文t3.rows[0]是表头, 数据从rows[1]起
            if i + 1 < len(t3.rows):
                cmp("T3-%s" % row["model"][:22], row["auprc"],
                    [t3.rows[i + 1].cells[1].text])
    else:
        fails.append("Table3 not found in docx")
    # Table4: 逐行比对取值（取第2列第一个数）
    r4 = rec["tables"]["Table4"]["rows"]
    if t4:
        for i, row in enumerate(r4):
            if i + 1 < len(t4.rows) and "value" in row:
                cmp("T4-%s" % row["q"][:24], row["value"], [t4.rows[i + 1].cells[1].text])
    else:
        fails.append("Table4 not found in docx")
    # Table5: 每seed B AUPRC / C AUPRC / B-S
    r5 = rec["tables"]["Table5"]["rows"]
    if t5:
        for i, row in enumerate(r5):
            cells = [c.text for c in t5.rows[i + 1].cells]
            cmp("T5-s%d B-AUPRC" % row["seed"], row["b_auprc"], [cells[5]])
            cmp("T5-s%d C-AUPRC" % row["seed"], row["c_auprc"], [cells[4]])
            cmp("T5-s%d BminusS" % row["seed"], row["b_minus_s"], [cells[3]])
    else:
        fails.append("Table5 not found in docx")

    B.jdump(os.path.join(B.OUT_REPRO, "comparison_result.json"),
            dict(experiment="compare_with_paper", n_fails=len(fails), fails=fails,
                 docx=DOCX, tol=1e-4))
    if fails:
        print("\n比对失败 %d 处（不自动改论文）:" % len(fails))
        for f in fails: print("  -", f)
        sys.exit(1)
    print("\nTable 3/4/5 与论文逐格一致（容差1e-4）")


if __name__ == "__main__":
    main()
