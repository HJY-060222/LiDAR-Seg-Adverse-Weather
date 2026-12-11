# -*- coding: utf-8 -*-
"""方向29 功效分析：补多少序列才能"可靠地定论"（红或绿）。

两种功效口径都报告（避免确认偏误）：
  1) red_confidence(a, n)   = P(以单侧95%置信排除 AUROC>=0.75 | 真实效应=a)
     即：若真实效应就是先导的 0.5685，补多少序列能让我们有把握判"红"（阴性结论可靠）。
     随 n 增大而上升（估计更精确，更有把握否定门槛）。
  2) green_power(a, n)      = P(观测 AUROC 达 >=0.75 | 真实效应=a>=0.75)
     标准检验功效：若方向其实有效(a>=0.75)，补多少序列能检出阳性。
     随 n 增大而上升。

方法：Hanley–McNeil AUROC 方差近似 + 正态抽样；量级估计，非严格检验。
效应量不确定，故对 a=0.5685(先导)/0.60/0.65/0.70/0.75 分别报告。

诚实声明：
  - 若真值接近先导 0.5685，判红所需序列数远少于判绿——因为真值离 0.75 很远，
    少量序列即可有把握否定；这也说明方向29"变绿"无望而"变红"可行。
  - 先核对四天气合并实际序列数(见 build.json)，再选一个可实现且功效>=0.80 的口径写入预注册。
  - 本脚本不改任何判据，只回答"补多少数据才足以可靠定论"。
"""
import argparse

import numpy as np

import dr_common as R

GATE_AUC = float(R.CFGD29["gates"]["auroc"])   # 0.75
TARGET = 0.80
PILOT_AUC = 0.5685
EFFECTS = [PILOT_AUC, 0.60, 0.65, 0.70, 0.75]
N_POS_FRAC = 0.28    # 由合并域正例率的量级估计；build.json 出来后可用实测值替换
N_GRID = [40, 60, 80, 100, 120, 160, 240, 320]
N_BOOT = 4000
Z95 = 1.6448536269514722   # 单侧 95%


def auroc_se(a, n, n_pos_frac=N_POS_FRAC):
    """Hanley–McNeil AUROC 标准误近似；SE 随 n 增大而减小。"""
    n1 = max(2, int(round(n * n_pos_frac)))
    n0 = max(2, n - n1)
    q1 = a / (2 - a)
    q2 = 2 * a * a / (1 + a)
    var = (a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0)
    return float(np.sqrt(max(var, 1e-12)))


def red_confidence(a, n, n_boot=N_BOOT, seed=0):
    """P(obs + z95*SE < 0.75 | true=a)：能单侧95%排除 AUROC>=0.75 的概率。"""
    se = auroc_se(a, n)
    rng = np.random.default_rng(seed)
    obs = rng.normal(a, se, size=n_boot)
    return float(((obs + Z95 * se) < GATE_AUC).mean())


def green_power(a, n, n_boot=N_BOOT, seed=0):
    """P(obs >= 0.75 | true=a)：标准检验功效（a 需 >=0.75 才有意义）。"""
    se = auroc_se(a, n)
    rng = np.random.default_rng(seed)
    obs = rng.normal(a, se, size=n_boot)
    return float((obs >= GATE_AUC).mean())


def min_n(fn, a, lo=40, hi=4000, step=20):
    for n in range(lo, hi + 1, step):
        if fn(a, n) >= TARGET:
            return n
    return None


def main():
    ap = argparse.ArgumentParser(description="方向29 功效分析：补多少序列可可靠定论")
    ap.add_argument("--root", default=None)
    args = ap.parse_args()
    R.exp_root(args.root)
    R.stage_banner("方向29 功效分析（重新预注册前置）", {"gate_auroc": GATE_AUC, "target": TARGET})

    out = []
    for a in EFFECTS:
        row = {
            "effect_auroc": a,
            "red_confidence_by_n": {str(n): round(red_confidence(a, n), 4) for n in N_GRID},
            "green_power_by_n": {str(n): round(green_power(a, n), 4) for n in N_GRID},
            "n_for_80pct_red_confidence": min_n(red_confidence, a),
            "n_for_80pct_green_power": min_n(green_power, a) if a >= GATE_AUC else None,
        }
        out.append(row)

    res = {
        "purpose": "估算补多少序列才能让方向29可靠定论（红=排除>=0.75；绿=检出>=0.75）",
        "gate_auroc": GATE_AUC, "target": TARGET, "pilot_auroc": PILOT_AUC,
        "n_pos_frac_used": N_POS_FRAC, "z95_one_sided": Z95,
        "method": "Hanley-McNeil AUROC 方差近似 + 正态抽样；量级估计，非严格检验",
        "effects": out,
        "caveat": ("效应量不确定：若真值≈0.5685，判红易、判绿几乎不可能；"
                   "若真值≈0.75，判绿需大量序列。绝不可事后按结果改门槛或换效应量档。"),
        "decision": ("以先导效应量 0.5685 为主口径：报告判红所需序列数；"
                     "同时报告判绿功效以说明'补数据也不会变绿'。选可实现且 red_confidence>=0.80 的规模写入预注册。"),
        "test_access": "forbidden",
    }
    R.jdump(R.out_path("power.json"), res)
    lines = ["# 方向29 功效分析", "",
             "- 门槛 AUROC>=%.2f，目标置信/功效 %.0f%%，先导效应量 %.4f" % (GATE_AUC, TARGET * 100, PILOT_AUC),
             "- 方法：Hanley–McNeil 方差近似（量级估计，非严格检验）", "",
             "## 判红可靠性（排除 AUROC>=0.75 的把握）", "",
             "| 真实AUROC | 40序列 | 80序列 | 120序列 | 达80%%把握所需序列 |", "|---|---|---|---|---|"]
    for r in out:
        b = r["red_confidence_by_n"]
        lines.append("| %.4f | %s | %s | %s | %s |" %
                     (r["effect_auroc"], b["40"], b["80"], b["120"],
                      r["n_for_80pct_red_confidence"] or ">4000"))
    lines += ["", "## 判绿功效（检出 AUROC>=0.75）", "",
              "| 真实AUROC | 40序列 | 120序列 | 240序列 | 达80%%功效所需序列 |", "|---|---|---|---|---|"]
    for r in out:
        g = r["green_power_by_n"]
        lines.append("| %.4f | %s | %s | %s | %s |" %
                     (r["effect_auroc"], g["40"], g["120"], g["240"],
                      r["n_for_80pct_green_power"] or ("n/a" if r["effect_auroc"] < GATE_AUC else ">4000")))
    lines += ["", res["caveat"], "", res["decision"]]
    with open(R.out_path("power.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    for r in out:
        R.log("a=%.4f: 判红80%%把握需 %s 序列；判绿80%%功效需 %s" %
              (r["effect_auroc"], r["n_for_80pct_red_confidence"] or ">4000",
               r["n_for_80pct_green_power"] or "n/a"))
    R.log("结果：d29_power_red/outputs/power.json")


if __name__ == "__main__":
    main()
