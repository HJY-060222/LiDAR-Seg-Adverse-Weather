# -*- coding: utf-8 -*-
"""方向29 定论：数据天花板，正式关闭（不是实验）。

dense_fog 仅 36 序列 < 预注册 40 序列门槛，同域无更多序列可加，继续跑不会增加序列数。
本脚本把 PILOT_ONLY 记为终态"功效不足-关闭"，写死两句边界；不编造红/绿结论，
不改既有 d29/decision.json（封存），关闭记录只写 finalize_outputs/。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as K

D29_DECISION = os.path.join(K.D27_31, "outputs", "d29", "decision.json")


def main():
    K.banner("方向29 定论（正式关闭：数据天花板）", {"判定源": D29_DECISION})
    K.require_file(D29_DECISION, "方向29 decision")
    dec = K.jload(D29_DECISION)
    power = dec.get("power", {})
    gate = power.get("gate", {})
    n_seq = int(power.get("n_sequences", 0))
    n_pos = int(power.get("n_positive", 0))
    min_seq = int(gate.get("min_sequences", 40))
    min_pos = int(gate.get("min_positives", 8))
    auroc = dec.get("auroc", {})

    seq_ok = n_seq >= min_seq
    pos_ok = n_pos >= min_pos
    if seq_ok and pos_ok:
        # 数据已达标却仍 PILOT_ONLY，属不一致，拒绝"关闭"并报出，避免掩盖可评实验
        K.log("[warn] 功效门槛已达（序列 %d/%d，正例 %d/%d），不执行关闭；需人工复核为何仍 PILOT_ONLY。"
              % (n_seq, min_seq, n_pos, min_pos))
        status = "REVIEW_REQUIRED"
        reason = "功效门槛已达标但状态仍为 PILOT_ONLY，可能可评，拒绝自动关闭。"
    elif dec.get("status") != "PILOT_ONLY":
        status = "REVIEW_REQUIRED"
        reason = "原判定非 PILOT_ONLY（%s），不执行关闭。" % dec.get("status")
    else:
        status = "PILOT_ONLY（功效不足-关闭）"
        reason = ("序列 %d < %d 未达预注册功效下限；同域无更多序列可加，继续实验不改变样本量。"
                  "按纪律冻结为先导证据并关闭，不出定量红/绿结论。"
                  % (n_seq, min_seq))

    boundary = [
        "①当前数据域 dense_fog 序列数 %d < %d，无法达到功效门槛，按纪律不出定量结论。" % (n_seq, min_seq),
        ("②先导 AUROC 均值 %.4f（三子 %s），接近随机 0.5 且不确定性标量基线更强，为负面信号；"
         "但因样本不足，不构成对『序列早期预警不可行』的正式否证。"
         % (auroc.get("mean", float("nan")),
            [round(x, 4) for x in auroc.get("per_seed", [])])),
    ]

    result = {
        "direction": "29", "stage": "finalize_close",
        "status": status, "reason": reason,
        "boundary": boundary,
        "power": {"n_sequences": n_seq, "min_sequences": min_seq,
                  "n_positive": n_pos, "min_positives": min_pos},
        "auroc_mean": auroc.get("mean"),
        "color": "黄（关闭，非红非绿）",
        "not_a_red_or_green": True,
        "source_decision_sha256": K.sha256(D29_DECISION),
        "source_decision_unmodified": True,
        "reinstatement_condition": ("唯一出路是合并其他天气序列或换数据集凑够 >=%d 序列，"
                                    "但那改变数据定义、需重新预注册，实质为新方向；先导信号偏负，不建议。" % min_seq),
        "test_access": "forbidden",
    }
    K.jdump(os.path.join(K.OUT, "d29", "finalize.json"), result)
    md = "\n".join([
        "# 方向29 关闭记录", "",
        "- 状态：**%s**" % status, "- 原因：%s" % reason, "",
        "## 边界（写死）", "",
    ] + ["- " + b for b in boundary] + [
        "", "## 重启条件", "", "- " + result["reinstatement_condition"], "",
        "- 原 d29/decision.json 未改动（SHA 见 finalize.json）。",
    ])
    K.md([os.path.join(K.OUT, "d29", "finalize.md"), md])
    K.log("判定：%s —— %s" % (status, reason))


if __name__ == "__main__":
    main()
