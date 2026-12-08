# -*- coding: utf-8 -*-
"""重建 实验数据记录.xlsx：一方向一页 + 总览 + 口径纪律。"""
import io, json, os, re
from pathlib import Path
try:
    import openpyxl
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "openpyxl>=3.1.0"])
    import openpyxl
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

BASE = Path(__file__).resolve().parent
SRC = BASE / "directions.json"
# 默认写回论文根目录；可用环境变量 EXPERIMENT_RECORD_XLSX 覆盖（便于验证/另存）
OUT = Path(os.environ.get(
    "EXPERIMENT_RECORD_XLSX",
    str(BASE.parents[2] / "实验数据记录_按方向重构.xlsx"),
))

def xl_color(css_hex: str) -> str:
    value = css_hex.removeprefix("#").upper()
    if len(value) != 6:
        raise ValueError(f"Expected #RRGGBB, got: {css_hex}")
    return "FF" + value

XL_HEAD = xl_color("#4472C4")
XL_HEAD_TXT = xl_color("#FFFFFF")
XL_TITLE = xl_color("#2F5597")
XL_LIGHT = xl_color("#D9E2F3")
XL_CALC = xl_color("#F2F2F2")
XL_GREEN = xl_color("#C6EFCE")
XL_GREEN_TXT = xl_color("#006100")
XL_RED = xl_color("#FFC7CE")
XL_RED_TXT = xl_color("#9C0006")
XL_YELLOW = xl_color("#FFEB9C")
XL_YELLOW_TXT = xl_color("#9C6500")
XL_BORDER = xl_color("#BFBFBF")

thin = Side(style="thin", color=XL_BORDER)
BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)
F_TITLE = Font(name="微软雅黑", size=13, bold=True, color=XL_HEAD_TXT)
F_HEAD = Font(name="微软雅黑", size=10, bold=True, color=XL_HEAD_TXT)
F_BODY = Font(name="微软雅黑", size=10)
F_BOLD = Font(name="微软雅黑", size=10, bold=True)
FILL_HEAD = PatternFill("solid", fgColor=XL_HEAD)
FILL_TITLE = PatternFill("solid", fgColor=XL_TITLE)
FILL_LIGHT = PatternFill("solid", fgColor=XL_LIGHT)
FILL_CALC = PatternFill("solid", fgColor=XL_CALC)
AL_WRAP = Alignment(wrap_text=True, vertical="top", horizontal="left")
AL_CTR = Alignment(horizontal="center", vertical="center", wrap_text=True)

dirs = json.load(io.open(SRC, encoding="utf-8"))

wb = Workbook()
wb.properties.title = "实验数据记录（按方向）"
wb.remove(wb.active)

# ============ 1. 总览页 ============
ws = wb.create_sheet("00 方向总览")
ws.merge_cells("A1:H1")
ws["A1"] = "实验数据记录 · 方向总览（22 方向）"
ws["A1"].font = F_TITLE; ws["A1"].fill = FILL_TITLE; ws["A1"].alignment = AL_CTR
ws.row_dimensions[1].height = 26
heads = ["方向编号", "方向名称", "核心目的（摘要）", "执行状态", "证据等级", "最终判定", "最终结果摘要", "明细行数"]
for j, h in enumerate(heads, 1):
    c = ws.cell(2, j, h); c.font = F_HEAD; c.fill = FILL_HEAD; c.alignment = AL_CTR; c.border = BORDER
ws.row_dimensions[2].height = 22

for i, d in enumerate(dirs, 3):
    purpose = d["purpose"]
    state = "已完成" if d["overall"] in ("阴性", "阳性", "封存", "停止", "No-Go", "V1 FAIL / V2 val 增益", "PASS（V2b终考通过）") else ("先导完成，主方案待启动" if "待启动" in d["overall"] else d["overall"])
    evidence = ("正式多种子/终考" if d["no"] in (1,2,3,19,20,21) else
                "先导/单种子" if d["no"] in (4,5,16,17,22) else
                "诊断/代理/未执行")
    vals = [d["no"], d["title"], purpose[:180], state, evidence, d["overall"], d["final_summary"][:220], d["n_rows"]]
    for j, v in enumerate(vals, 1):
        c = ws.cell(i, j, v); c.font = F_BODY; c.alignment = AL_WRAP if j in (2,3,7) else AL_CTR; c.border = BORDER
        if j == 8: c.fill = FILL_CALC
    ws.row_dimensions[i].height = 46
widths = [10, 30, 40, 16, 16, 22, 48, 10]
for j, w in enumerate(widths, 1): ws.column_dimensions[get_column_letter(j)].width = w
ws.freeze_panes = "C3"
ws.auto_filter.ref = f"A2:H{2+len(dirs)}"
# 判定色
for i, d in enumerate(dirs, 3):
    v = d["overall"]
    c = ws.cell(i, 6)
    if "PASS" in v or v == "阳性":
        c.fill = PatternFill("solid", fgColor=XL_GREEN); c.font = Font(name="微软雅黑", size=10, color=XL_GREEN_TXT, bold=True)
    elif "FAIL" in v or "No-Go" in v or v in ("阴性", "封存", "停止"):
        c.fill = PatternFill("solid", fgColor=XL_RED); c.font = Font(name="微软雅黑", size=10, color=XL_RED_TXT)
    elif "待启动" in v:
        c.fill = PatternFill("solid", fgColor=XL_YELLOW); c.font = Font(name="微软雅黑", size=10, color=XL_YELLOW_TXT)

# ============ 2. 每方向一页 ============
HEADERS = ["序号", "章节", "阶段/条目", "配置/方法", "关键数值（文中）", "判定", "原文实验记录", "结论/边界"]
COLW = [7, 12, 30, 22, 34, 18, 78, 46]

def verdict_norm(v):
    if not v: return ""
    return v

for d in dirs:
    title = f"{d['no']:02d} 方向{d['name_cn']}"
    sh = wb.create_sheet(title[:31])
    # 顶部信息区
    sh.merge_cells("A1:H1")
    sh["A1"] = f"方向{d['name_cn']}、{d['title']}"
    sh["A1"].font = F_TITLE; sh["A1"].fill = FILL_TITLE; sh["A1"].alignment = AL_CTR
    sh.row_dimensions[1].height = 26
    info = [
        ("方向编号", d["no"], "最终判定", d["overall"]),
        ("核心目的", d["purpose"][:400], "明细记录数", d["n_rows"]),
        ("最终结果", d["final_summary"][:500], "数据来源", "实验操作流程.docx（唯一叙述源）"),
    ]
    r = 2
    for k1, v1, k2, v2 in info:
        sh.cell(r, 1, k1).font = F_BOLD; sh.cell(r, 1).fill = FILL_LIGHT; sh.cell(r, 1).alignment = AL_CTR
        sh.merge_cells(start_row=r, start_column=2, end_row=r, end_column=4)
        sh.cell(r, 2, v1).font = F_BODY; sh.cell(r, 2).alignment = AL_WRAP
        sh.cell(r, 5, k2).font = F_BOLD; sh.cell(r, 5).fill = FILL_LIGHT; sh.cell(r, 5).alignment = AL_CTR
        sh.merge_cells(start_row=r, start_column=6, end_row=r, end_column=8)
        sh.cell(r, 6, v2).font = F_BODY; sh.cell(r, 6).alignment = AL_WRAP
        sh.row_dimensions[r].height = 42 if r > 2 else 24
        r += 1
    # 表头
    hr = r + 1
    for j, h in enumerate(HEADERS, 1):
        c = sh.cell(hr, j, h); c.font = F_HEAD; c.fill = FILL_HEAD; c.alignment = AL_CTR; c.border = BORDER
    sh.row_dimensions[hr].height = 22
    # 明细
    rr = hr + 1
    for idx, row in enumerate(d["rows"], 1):
        detail = row["detail"]
        stage = row["stage"]
        config = ""
        sm = re.search(r'^(阶段[0-9一二三四五六七八九十]+[（(]([^）)]*)[）)]|【([^】]+)】)', detail)
        if sm:
            config = (sm.group(2) or sm.group(3) or "")[:60]
        conclusion = detail if row["section"] == "最终结果" else ""
        vals = [idx, row["section"], stage, config, row["metrics"], verdict_norm(row["verdict"]), detail, conclusion]
        for j, v in enumerate(vals, 1):
            c = sh.cell(rr, j, v); c.font = F_BODY; c.border = BORDER
            c.alignment = AL_WRAP if j in (3,4,5,7,8) else AL_CTR
            if j == 5: c.fill = FILL_CALC
        # 行高按文本长度粗估（长文本列开启 wrap）
        est = max(len(detail)//38, 1)
        sh.row_dimensions[rr].height = min(16 + est*14, 92)
        rr += 1
    for j, w in enumerate(COLW, 1): sh.column_dimensions[get_column_letter(j)].width = w
    sh.freeze_panes = f"A{hr+1}"
    sh.auto_filter.ref = f"A{hr}:H{rr-1}"
    # 判定列条件格式
    dv = DataValidation(type="list", formula1='"阴性,阳性,封存,停止,No-Go,先导,待启动,PASS,FAIL,已完成,未完成"', allow_blank=True)
    sh.add_data_validation(dv)
    dv.add(f"F{hr+1}:F{rr-1}")

# ============ 3. 口径与纪律页 ============
ws = wb.create_sheet("99 口径与纪律")
ws.merge_cells("A1:C1")
ws["A1"] = "公共口径与实验纪律（所有方向共用，源自实验操作流程 0.1–0.3）"
ws["A1"].font = F_TITLE; ws["A1"].fill = FILL_TITLE; ws["A1"].alignment = AL_CTR
for j, h in enumerate(["类别", "条款", "内容"], 1):
    c = ws.cell(2, j, h); c.font = F_HEAD; c.fill = FILL_HEAD; c.alignment = AL_CTR; c.border = BORDER
RULES = [
("最高原则", "学术诚信", "阴性如实报、CI 跨零写证据不足、测试集每配置只评一次、不事后挑天气/种子、不预设阳性、不声称 SOTA 或 SCI 已稳。"),
("环境", "硬件", "联想拯救者 Y9000P：RTX 4070 Laptop 8GB；Python 3.13.9 / PyTorch 2.7.1+cu118 / open3d 0.20 / numpy 2.5.4 / sklearn 1.7.2。"),
("数据管线", "投影与划分", "s02 独立传感器参数投影为 64×2048 距离图、视场外点剔除、npz 含 point_idx；s03 official 划分+序列互斥+SHA 封存；s25 单测全过。"),
("统计", "种子与指标", "种子 42/123/2024；三种子均值±样本标准差（ddof=1）；损失只在 mask & y>0 上算、类0权重置0；配对先帧内求均值再帧级 bootstrap 10000。"),
("统计", "校正", "主要比较 Holm 校正；CI 跨零写证据不足，不写显著提升。"),
("测试集", "红线", "先导只用验证集、测试集零访问；最终确认每配置只评一次（test_once_manifest）；禁止拿历史测试数值与验证集比较；测试集不调参、不挑方向。"),
("预注册", "冻结", "每个新方法测试前冻结 pre_registration_vN.md（假设/终点/最小增益/种子/Go-No-Go/超参/机制对照/阴性处理）+ SHA-256；冻结后修改须登记重算。"),
("结果源", "唯一来源", "正文/表格/图只允许从 05_results/final/ 唯一结果源取数；异常与 bug 修复写入异常记录。"),
("口径隔离", "不可混用", "旧管线终值（B1 0.2190 / O1 0.1701 / A8 0.2093）、新管线封箱、第二轮归档、方向三 ledger_v2 属不同口径，禁止跨口径相减。"),
("表格使用", "一方向一页", "本工作簿每页记录一个方向产生的实验数据；总览页为索引；数值列为文中数值摘录，完整口径以原文记录列为准。"),
]
for i, (a, b, ctext) in enumerate(RULES, 3):
    for j, v in enumerate((a, b, ctext), 1):
        c = ws.cell(i, j, v); c.font = F_BODY; c.border = BORDER; c.alignment = AL_WRAP
    ws.row_dimensions[i].height = 42
for j, w in enumerate([14, 18, 96], 1): ws.column_dimensions[get_column_letter(j)].width = w
ws.freeze_panes = "A3"

wb.save(OUT)
print("SAVED", OUT)
print("sheets", len(wb.sheetnames), wb.sheetnames)
