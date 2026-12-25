# -*- coding: utf-8 -*-
"""S4-1 文献 DOI 核对辅助（零编造纪律，离线格式检查 + 可选联网 Crossref 校验）。

动机：文献从 23 扩到 35-40 篇，必须逐篇核实标题/作者/期刊/年份/DOI，严禁引用
来源不明的缩写（如未给出真实出处的 UIoU/AUIoU）。

用法：
  python s4_1_ref_doi_audit.py --input refs.csv
  python s4_1_ref_doi_audit.py --input refs.csv --online   # 联网 Crossref 核对 DOI 是否存在
  python s4_1_ref_doi_audit.py --demo                       # 生成示例 CSV 模板

refs.csv 列：id,title,authors,year,venue,doi
输出：s4_1_ref_doi_audit.json（每篇格式/重复/DOI 状态）+ 人类可读报告。
"""
import os
import csv
import re
import json
import argparse
import s26_common as X

DOI_RE = re.compile(r"^10\.\d{4,9}/[-._;()/:A-Za-z0-9]+$")


def demo(path):
    hdr = ["id", "title", "authors", "year", "venue", "doi"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerow(["1", "Guo et al. On Calibration of Modern Neural Networks", "C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger",
                    "2017", "ICML", "10.48550/arXiv.1706.04599"])
    print("示例 CSV ->", path)


def crossref_check(doi, title):
    import urllib.request
    import urllib.parse
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="")
    req = urllib.request.Request(url, headers={"User-Agent": "S26-ref-audit/1.0 (mailto:author@example.com)"})
    try:
        with urllib.request.urlopen(req, timeout=12) as r:
            item = json.load(r)["message"]
        cr_title = (item.get("title") or [""])[0].strip().lower()
        t = title.strip().lower()
        return dict(exists=True, crossref_title=cr_title,
                    title_token_overlap=round(len(set(re.findall(r"[a-z0-9]+", t)) &
                                                   set(re.findall(r"[a-z0-9]+", cr_title))) /
                                             max(len(set(re.findall(r"[a-z0-9]+", t))), 1), 3))
    except Exception as e:
        return dict(exists=False, error=str(e)[:160])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None)
    ap.add_argument("--online", action="store_true")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    X.arg_root()
    if a.demo:
        demo(os.path.join(X.OUT, "refs_template.csv"))
        return
    if not a.input:
        ap.error("需 --input refs.csv 或 --demo")
    rows = list(csv.DictReader(open(a.input, encoding="utf-8-sig")))
    seen_doi, seen_title, issues = {}, {}, []
    for r in rows:
        rid = r.get("id", "?")
        doi = (r.get("doi") or "").strip()
        title = (r.get("title") or "").strip()
        flags = []
        if not DOI_RE.match(doi):
            flags.append("DOI 格式不合法或缺失")
        if not title or len(title) < 8:
            flags.append("标题缺失或过短")
        if not (r.get("year") or "").strip().isdigit():
            flags.append("年份非法")
        if doi in seen_doi:
            flags.append("DOI 与 id=%s 重复" % seen_doi[doi])
        else:
            seen_doi[doi] = rid
        if title.lower() in seen_title:
            flags.append("标题与 id=%s 重复" % seen_title[title.lower()])
        else:
            seen_title[title.lower()] = rid
        if a.online and DOI_RE.match(doi):
            cr = crossref_check(doi, title)
            r["crossref"] = cr
            if not cr.get("exists"):
                flags.append("Crossref 查无此 DOI")
            elif cr.get("title_token_overlap", 0) < 0.5:
                flags.append("Crossref 标题与所填标题重合度低，需人工核对")
        r["flags"] = flags
        if flags:
            issues.append(dict(id=rid, flags=flags))
    obj = dict(experiment="s4_1_ref_doi_audit", n_refs=len(rows),
               online=a.online, n_issues=len(issues), issues=issues, rows=rows,
               note="新增文献必须真实存在且 DOI 核实；严禁引用未核实的缩写（如来源不明的 UIoU/AUIoU）")
    p = X.jdump("s4_1_ref_doi_audit.json", obj)
    print("S4-1 完成 ->", p, "| 文献数:", len(rows), "| 问题条目:", len(issues))
    for it in issues:
        print("  [id=%s] %s" % (it["id"], "; ".join(it["flags"])))


if __name__ == "__main__":
    main()
