# -*- coding: utf-8 -*-
"""从最新实验操作流程纯文本解析 22 个方向的结构化数据，输出 JSON 供建表使用。"""
import io, re, json, os
from pathlib import Path

BASE = Path(__file__).resolve().parent
SRC = BASE / "doc_latest_plain.txt"
# 默认写回脚本目录；可用环境变量 DIRECTIONS_JSON_OUT 覆盖（便于验证/另存）
OUT = Path(os.environ.get("DIRECTIONS_JSON_OUT", str(BASE / "directions.json")))

lines = [l.strip() for l in io.open(SRC, encoding="utf-8").read().split("\n") if l.strip()]

CN = "一二三四五六七八九十百"
# 方向标题行
dir_idx = []
for i, l in enumerate(lines):
    m = re.match(r'^方向([一-龥]+)、\s*(.+)$', l)
    if m:
        dir_idx.append((i, m.group(1), m.group(2).strip()))
# 过滤掉正文里误匹配（标题必须以"方向X、"开头且 X 为纯中文数字）
dir_idx = [(i, n, t) for i, n, t in dir_idx if re.fullmatch(r'[一二三四五六七八九十百]+', n)]
print("found directions:", len(dir_idx))

def num_cn(s):
    mp = {"一":1,"二":2,"三":3,"四":4,"五":5,"六":6,"七":7,"八":8,"九":9,"十":10,
          "十一":11,"十二":12,"十三":13,"十四":14,"十五":15,"十六":16,"十七":17,
          "十八":18,"十九":19,"二十":20,"二十一":21,"二十二":22}
    return mp.get(s, 0)

# 最终结果判定抽取
VERDICT_PAT = [
    (r'PASS_BEYOND_SALSA_V2B', 'PASS（V2b终考通过）'),
    (r'FAIL_FULL_PAIR', 'FAIL（V1终考判负）'),
    (r'方向十九封存|封存', '封存'),
    (r'NO[-－]?GO|No-Go|NO_GO', 'No-Go'),
    (r'停止|止损|停止推进', '停止'),
    (r'已完成', '已完成'),
    (r'待启动|待定|未启动', '待启动'),
    (r'阴性', '阴性'),
    (r'阳性', '阳性'),
]

def verdict_of(text):
    for pat, v in VERDICT_PAT:
        if re.search(pat, text):
            return v
    return ""

def extract_numbers(text):
    """从段落里抽取数值 token（含 ±、区间、百分号），去重保序。"""
    pats = [
        r'-?\d+\.\d+(?:[eE][+-]?\d+)?\s*[±＋/-]\s*\d+\.\d+(?:[eE][+-]?\d+)?',
        r'\[\s*-?\d+\.\d+\s*,\s*-?\d+\.\d+\s*\]',
        r'-?\d+\.\d+(?:[eE][+-]?\d+)?\s*%',
        r'-?\d+(?:\.\d+)?\s*(?:帧|点|像素|参数|ms|MiB|GB|min|秒|轮|序列|个)',
        r'-?\d+\.\d+(?:[eE][+-]?\d+)?',
    ]
    out, seen = [], set()
    for p in pats:
        for m in re.finditer(p, text):
            s = m.group(0).strip()
            if s not in seen:
                seen.add(s); out.append(s)
    return "；".join(out[:14]) if out else ""

dirs = []
for di, (start, name_cn, title) in enumerate(dir_idx):
    end = dir_idx[di + 1][0] if di + 1 < len(dir_idx) else len(lines)
    seg = lines[start:end]
    no = num_cn(name_cn)

    section = "目的方向"
    rows = []
    purpose_lines, final_lines = [], []
    for ln in seg[1:]:
        if re.match(r'^\d+\.\d+\s', ln):
            head = re.match(r'^(\d+\.\d+)\s*(.*)$', ln)
            num = head.group(1); rest = head.group(2)
            if num.endswith('.1'): section = "目的方向"
            elif num.endswith('.2'): section = "操作过程"
            elif num.endswith('.3'): section = "最终结果"
            # 小节标题本身也作为一行记录
            rows.append(dict(section=section, stage=ln[:60], config="", metrics="",
                             verdict="", evidence="", detail=rest, conclusion=""))
            continue
        stage = ""
        sm = re.match(r'^(阶段[0-9一二三四五六七八九十]+[（(][^）)]*[）)]|【[^】]+】|[①②③④⑤⑥⑦⑧⑨⑩])', ln)
        if sm:
            stage = sm.group(1)
        if section == "目的方向":
            purpose_lines.append(ln)
        if section == "最终结果":
            final_lines.append(ln)
        rows.append(dict(section=section, stage=stage, config="", metrics=extract_numbers(ln),
                         verdict=verdict_of(ln), evidence="", detail=ln, conclusion=""))

    final_text = " ".join(final_lines)
    overall = verdict_of(final_text) or verdict_of(" ".join(seg))
    if overall == "PASS（V2b终考通过）" and no == 20:
        overall = "V1 FAIL / V2 val 增益"
    if no == 22:
        overall = "先导完成，主方案待启动"

    dirs.append(dict(no=no, name_cn=name_cn, title=title,
                     purpose=" ".join(purpose_lines)[:600],
                     final_summary=" ".join(final_lines)[:600],
                     overall=overall, rows=rows,
                     n_rows=len(rows)))

json.dump(dirs, io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for d in dirs:
    print(f"方向{d['no']:02d} {d['title'][:24]} rows={d['n_rows']} verdict={d['overall']}")
print("saved", OUT)
