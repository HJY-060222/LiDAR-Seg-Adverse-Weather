# -*- coding: utf-8 -*-
"""方向十九门控与汇总：
- check-part2：读 part2_recheck.json 的 gate，退出码 0=进入 Part3，1=停机汇报。
- s123-decision：Seed123 复评后按任务书 3.4 判据决定是否补 2024。
- report：生成 full_pair_audit_and_s123_report.md 汇总报告。
全部产物写入 outputs/full_pair_audit/，只读其他文件。
"""
import os
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
AUDIT = os.path.join(OUT, "full_pair_audit")


def jload(p):
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def check_part2():
    p = os.path.join(AUDIT, "part2_recheck.json")
    d = jload(p)
    if d is None:
        print(json.dumps(dict(decision="STOP", reason="MISSING part2_recheck.json"),
                         ensure_ascii=False, indent=2))
        return 1
    gate = d.get("check_2_4", {}).get("gate", {})
    ok = bool(gate.get("enter_part3", False))
    print(json.dumps(dict(decision=gate.get("decision"), enter_part3=ok,
                          loo_min_global=gate.get("loo_min_global"),
                          loo_min_ge_005=gate.get("loo_min_ge_005"),
                          n_seq_improve=gate.get("n_seq_with_sign_or_trunk_improve"),
                          clean_reversal=gate.get("clean_group_reversal"),
                          source=p), ensure_ascii=False, indent=2))
    return 0 if ok else 1


def s123_decision():
    p = os.path.join(AUDIT, "part2_recheck_s123.json")
    d = jload(p)
    if d is None:
        print(json.dumps(dict(decision="STOP", reason="MISSING part2_recheck_s123.json"),
                         ensure_ascii=False, indent=2))
        return 1
    c21 = d.get("check_2_1", {})
    checks = c21.get("checks", {})
    delta_raw = c21.get("delta")
    frame = d.get("check_2_3", {}).get("F2_union_present", {})
    seq = d.get("check_2_4", {}).get("sequence_table", [])
    n_improve = sum(1 for r in seq if r.get("sign_improved") or r.get("trunk_improved"))
    cond1 = (delta_raw is not None and delta_raw >= 0.005)
    cond2 = (frame.get("paired_mean_delta", float("-inf")) > 0)
    cond3 = (n_improve >= 3)
    passed = bool(cond1 and cond2 and cond3)
    res = dict(seed=123,
               delta_global_pair_minus_full=(round(delta_raw, 6) if delta_raw is not None else None),
               delta_frame=frame.get("paired_mean_delta"),
               frame_ci95=[frame.get("ci95_low"), frame.get("ci95_high")],
               n_seq_improve=n_improve,
               cond1_delta_ge_005=bool(cond1), cond2_frame_positive=bool(cond2),
               cond3_multiseq_improve=bool(cond3),
               decision="ENTER_SEED_2024" if passed else "STOP_NO_2024",
               note="通过则补 Seed 2024；未通过立即保存完整 CM 与日志停止，不临时改网络重跑")
    with open(os.path.join(AUDIT, "seed123_decision.json"), "w", encoding="utf-8") as h:
        json.dump(res, h, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _fmt(v, nd=6):
    if v is None:
        return "MISSING"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def report():
    p1 = jload(os.path.join(AUDIT, "part1_bundle_manifest.json"))
    p2 = jload(os.path.join(AUDIT, "part2_recheck.json"))
    p2s = jload(os.path.join(AUDIT, "part2_recheck_s123.json"))
    dec = jload(os.path.join(AUDIT, "seed123_decision.json"))
    L = []
    L.append("# 方向十九 full_pair 序列集中度核查、源码审计与 Seed 123 验证报告\n")
    L.append("> 全部数值由脚本读盘实算；生成时间见产物时间戳。红线：未访问 test，未改既有资产，"
             "新产物仅写入 `outputs/full_pair_audit/`。\n")

    L.append("## Part 1 源码与产物回传\n")
    if p1:
        L.append(f"- 回传目录：`{p1.get('environment',{}).get('EXP_ROOT')}` → "
                 f"`outputs/full_pair_audit/audit_bundle/`")
        L.append(f"- 源码文件 {len(p1.get('source_files',{}))} 个（含 .py 行数+SHA-256 见 manifest）")
        L.append(f"- 单测最近记录：{p1.get('unit_tests',{}).get('summary_line')}")
    else:
        L.append("- MISSING：part1_bundle_manifest.json 未生成\n")

    L.append("\n## Part 2 零重训深度复核（Seed 42）\n")
    if p2:
        c1 = p2.get("check_2_1", {})
        L.append(f"- 协议：{p2['protocol']['n_frames']} 帧 FP32/batch=1/eval，"
                 f"权重键 full={p2['protocol']['weight_keys']['full']}, "
                 f"full_pair={p2['protocol']['weight_keys']['full_pair']}；"
                 f"两者均无 shape_head={p2['protocol'].get('shape_head_in_full')}/"
                 f"{p2['protocol'].get('shape_head_in_full_pair')}")
        L.append(f"- 2.1 一致性：full={_fmt(c1.get('gm_full'))}, "
                 f"full_pair={_fmt(c1.get('gm_full_pair'))}, "
                 f"Δ={_fmt(c1.get('delta'))}；base_consistent={c1.get('base_consistent')}")
        L.append(f"  - {c1.get('note','')}")
        c3 = p2.get("check_2_3", {})
        for tag in ("F1_gt_present", "F2_union_present"):
            v = c3.get(tag, {})
            L.append(f"- 2.3 {tag}: full={_fmt(v.get('full_mean'))}, "
                     f"pair={_fmt(v.get('pair_mean'))}, Δ={_fmt(v.get('paired_mean_delta'))}, "
                     f"bootstrap95%=[{_fmt(v.get('ci95_low'))},{_fmt(v.get('ci95_high'))}], "
                     f"帧数 >/==/< = {v.get('n_pair_gt')}/{v.get('n_equal')}/{v.get('n_pair_lt')}")
        g = p2.get("check_2_4", {}).get("gate", {})
        L.append(f"- 2.4 门控：LOO 最小 Δglobal={_fmt(g.get('loo_min_global'))} "
                 f"(≥0.005={g.get('loo_min_ge_005')})；改善序列数="
                 f"{g.get('n_seq_with_sign_or_trunk_improve')}；"
                 f"干净组反转={g.get('clean_group_reversal')}；"
                 f"→ **{g.get('decision')}**")
        ce = p2.get("check_2_2", {}).get("exclude_traffic_sign", {})
        bm = ce.get("_match_minus_001434", {}).get("best", {})
        L.append(f"- 排除 traffic-sign：-0.001434 归属 → {bm.get('pair')} / {bm.get('method')} "
                 f"(实测 {_fmt(bm.get('value'))})")
    else:
        L.append("- MISSING：part2_recheck.json 未生成\n")

    L.append("\n## Part 3 Seed 123 验证\n")
    if p2s and dec:
        L.append(f"- 复评 full={_fmt(p2s.get('check_2_1',{}).get('gm_full'))}, "
                 f"full_pair={_fmt(p2s.get('check_2_1',{}).get('gm_full_pair'))}, "
                 f"Δ={_fmt(p2s.get('check_2_1',{}).get('delta'))}")
        L.append(f"- 3.4 判据：cond1 Δ≥0.005={dec.get('cond1_delta_ge_005')}, "
                 f"cond2 frame>0={dec.get('cond2_frame_positive')}, "
                 f"cond3 多序列={dec.get('cond3_multiseq_improve')} → "
                 f"**{dec.get('decision')}**")
    else:
        L.append("- MISSING：Seed 123 复评或判据未生成（若 Part 2 门控未过则跳过，符合任务书）\n")

    L.append("\n## 判读边界\n")
    L.append("- Part 2 门控决定能否进 Seed 123；Seed 123 的 3.4 判据决定是否补 2024。")
    L.append("- 双圈形状分支（shape/shape_ce）已正式 No-Go，本轮不补种子。")
    L.append("- 若 Seed 123 未通过，不临时改网络重跑，交 GPT 结合 Part 1 源码审阅重评路线。")

    path = os.path.join(AUDIT, "full_pair_audit_and_s123_report.md")
    with open(path, "w", encoding="utf-8") as h:
        h.write("\n".join(L) + "\n")
    print(path)
    return 0


def main():
    if len(sys.argv) < 2:
        print("usage: part3_gate.py {check-part2|s123-decision|report}")
        return 2
    cmd = sys.argv[1]
    return {"check-part2": check_part2, "s123-decision": s123_decision,
            "report": report}[cmd]()


if __name__ == "__main__":
    raise SystemExit(main())
