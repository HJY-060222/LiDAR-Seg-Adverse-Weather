# -*- coding: utf-8 -*-
"""方向27 定论入口：补人工金标是唯一堵点。

本脚本不替人标注、不伪造任何标签，只做两件事：
  1) gold_labels.csv 不存在 -> 生成"待标注工作副本" gold_labels.blank.csv
     （列结构与 gold_template.csv 相同，答案列留空，仅把模板原样拷贝，便于标注者填 A/B），
     并输出 κ 判据分支说明，状态 AWAITING_GOLD（红/绿都未定）。
  2) gold_labels.csv 存在 -> 复用 s64c_void_eval 的评估逻辑（双人 κ、金标宏F1、
     三种子配对 CI、Holm、KITTI 特异性）给出 GO/NARROWED/NO_GO，不改判据、不重跑 s64a/b。

κ<0.4 的分支由 s64c 自身处理（NARROWED=阴性收窄），此处不重复实现判据。
"""
import csv
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as K

D27 = os.path.join(K.D27_31, "outputs", "d27")
GOLD = os.path.join(D27, "gold_labels.csv")
TEMPLATE = os.path.join(D27, "gold_template.csv")
BLANK = os.path.join(K.OUT, "d27", "gold_labels.blank.csv")


def prepare_blank():
    """从冻结的盲标模板生成待标注副本；答案列保持空白，绝不预填银标。"""
    K.require_file(TEMPLATE, "方向27 盲标模板 gold_template.csv")
    with open(TEMPLATE, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    fields = list(rows[0].keys()) if rows else []
    if not fields:
        raise RuntimeError("gold_template.csv 为空")
    # 校验模板不含银标答案列（盲标纪律）
    banned = {"heuristic_label", "label", "silver", "y"}
    leaked = [c for c in fields if c.lower() in banned]
    if leaked:
        raise RuntimeError("盲标模板含银标答案列 %s，拒绝生成工作副本" % leaked)
    for r in rows:
        for c in ("annotatorA", "annotatorB", "arbitrated"):
            if c in r:
                r[c] = ""  # 强制留空
    K.ensure(BLANK)
    with open(BLANK, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return BLANK, len(rows), fields


def main():
    K.banner("方向27 定论入口（补人工金标）", {"金标文件": GOLD})
    K.jload(os.path.join(K.D27_31, "config.json"))  # 确保目录与产物可读
    K.require_file(os.path.join(D27, "decision.json"), "方向27 既有 decision")

    result = {
        "direction": "27", "stage": "finalize_gold_gate",
        "gold_labels_path": GOLD,
        "test_access": "forbidden",
    }
    if not os.path.exists(GOLD):
        blank, n, fields = prepare_blank()
        result.update({
            "status": "AWAITING_GOLD",
            "reason": ("人工金标未回填，唯一主终点（金标宏F1）未评；按预注册不出定量结论。"
                       "已生成待标注工作副本 %s（%d 单元，答案列全空）。" %
                       (os.path.relpath(blank, K.HERE), n)),
            "blank_template": os.path.relpath(blank, K.HERE),
            "n_units_to_annotate": n,
            "template_fields": fields,
            "procedure": [
                "把 gold_labels.blank.csv 交两名标注者背靠背盲标 annotatorA/annotatorB（shadow/attenuation）",
                "分歧单元由第三人仲裁填 arbitrated；不得参考银标 heuristic_label",
                "另存为 E:/大三/论文/Scratch_Experiment/03_code（2）/s64_s68_directions/outputs/d27/gold_labels.csv",
                "重跑本脚本；s64a/s64b 不必重跑",
            ],
            "decision_branches": {
                "kappa_lt_0.4": "两类空洞物理可分性证据不足 -> NARROWED（阴性收窄，定论红），不再评主终点",
                "kappa_ge_0.4": "跑 s64c 评金标宏F1：增益>=+0.05 且三种子配对CI下界>0 且 Holm 显著 且 KITTI特异性>=0.9 -> GO(绿)，否则 NO_GO(红)",
            },
        })
        K.jdump(os.path.join(K.OUT, "d27", "finalize.json"), result)
        K.log("状态 AWAITING_GOLD：待标注 %d 单元，工作副本 %s" % (n, blank))
        K.log("κ<0.4 -> 红(NARROWED)；κ>=0.4 -> 按宏F1判据 绿/红。")
        return

    # 金标已回填：交给 s64c 原评估逻辑（唯一真源），本脚本不改判据
    import subprocess
    py = sys.executable
    s64c = os.path.join(K.D27_31, "s64c_void_eval.py")
    K.log("检测到 gold_labels.csv，调用 s64c 评估（不改判据）…")
    cp = subprocess.run([py, s64c], cwd=K.D27_31, capture_output=True, text=True, encoding="utf-8")
    tail = "\n".join((cp.stdout or "").splitlines()[-8:])
    K.log("s64c 输出尾部：\n" + tail)
    dec = K.jload(os.path.join(D27, "decision.json"))
    result.update({
        "status": dec.get("status"),
        "reason": dec.get("reason"),
        "kappa": dec.get("kappa"),
        "s64c_returncode": cp.returncode,
        "gold_decision_source": "outputs/d27/decision.json（s64c 生成）",
        # 玻尔口径：κ<0.4 -> NARROWED 属阴性收窄，定论红；只有 GO 才是绿
        "color": "绿" if dec.get("status") == "GO" else "红",
        "narrowed_is_red": (dec.get("status") == "NARROWED"),
        "note": ("即便 GO，贡献边界仅为『把几何启发式蒸馏进CNN』，不得包装为物理成因建模；"
                 "κ<0.4 的 NARROWED 按阴性(红)定论，不再评主终点。"),
    })
    if cp.returncode != 0:
        result["status"] = "ERROR"
        result["reason"] = "s64c 评估返回非零：" + (cp.stderr or "")[-500:]
    K.jdump(os.path.join(K.OUT, "d27", "finalize.json"), result)
    K.log("判定：%s —— %s" % (result["status"], result.get("reason")))


if __name__ == "__main__":
    main()
