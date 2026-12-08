# -*- coding: utf-8 -*-
"""消融汇总：λ 敏感性 + present-only vs 全类，输出对比表与结论。

只读 dense_fog val 的消融 CM（outputs/ablation_v2b/<variant>_s<seed>/val_cm_*.npz），
与基线 full_v2 / v2b(λ=0.5,present) 对比。缺失的变体标记为 pending，不报错。

指标口径与 eval_v2b 完全一致：F2 = 逐帧 union>0 类 IoU 均值再全帧均值；
global = 累计 CM 的 macro IoU；sign/trunk 空白帧误报像素数。
"""
import os
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
ABL_ROOT = os.path.join(OUT, "ablation_v2b")
AUD = os.path.join(OUT, "v2b_final_test")
SEEDS = (42, 123, 2024)
NC = 20

from ablation_v2b import variant_name, safe_out_dir
from eval_v2b import f2_frame, blank_fp
from metrics import global_miou


def load_ablation_cm(scope, lam, seed):
    variant = variant_name(scope, lam)
    d = safe_out_dir(variant, seed)
    p = os.path.join(d, f"val_cm_{variant}_s{seed}.npz")
    if not os.path.isfile(p):
        return None
    with np.load(p) as z:
        cm = z["cm"].astype(np.float64).copy()
        cm[..., 0] = 0.0
        return dict(ids=z["ids"], seq=z["seq"], cm=cm, sha=str(z["weight_sha256"]))


def load_baseline_cm(tag, seed):
    """读已归档的 val 基线 CM：full_v2 或 v2b(λ=0.5, present)。"""
    if tag == "full_v2":
        path = os.path.join(OUT, f"val_cm_full_v2_s{seed}.npz")
    elif tag == "present_l0500":
        path = os.path.join(OUT, f"v2b_seed{seed}", f"val_cm_full_lovasz_v2b_s{seed}.npz")
    else:
        raise ValueError(f"unknown baseline tag {tag}")
    if not os.path.isfile(path):
        return None
    with np.load(path) as z:
        cm = z["cm"].astype(np.float64).copy()
        cm[..., 0] = 0.0
        return dict(ids=z["ids"], seq=z["seq"], cm=cm, sha=str(z["weight_sha256"]))


def metrics_of(cm_stack):
    f2 = float(np.mean(f2_frame(cm_stack)))
    gm = float(global_miou(cm_stack.sum(0))[0])
    sign = blank_fp(cm_stack, 19)
    trunk = blank_fp(cm_stack, 16)
    return dict(F2=f2, global_miou=gm,
                sign_absent_fp=sign["fp_pixels"], trunk_absent_fp=trunk["fp_pixels"])


def main():
    # λ=0.5 present 即已归档的 V2b 基线，直接读归档 CM，无需重训；
    # full_v2 是无 Lovász 的对照；其余为新训练消融。
    variants = [
        ("full_v2", None, None, "baseline"),
        ("present_l0000", "present", 0.0, "ablation"),
        ("present_l0250", "present", 0.25, "ablation"),
        ("present_l0500", "present", 0.5, "archived_v2b"),
        ("present_l1000", "present", 1.0, "ablation"),
        ("all_l0500", "all", 0.5, "ablation"),
    ]
    table = {}
    for name, scope, lam, source in variants:
        rows = {}
        for seed in SEEDS:
            if source == "baseline":
                d = load_baseline_cm("full_v2", seed)
            elif source == "archived_v2b":
                d = load_baseline_cm("present_l0500", seed)
            else:
                d = load_ablation_cm(scope, lam, seed)
            rows[f"s{seed}"] = metrics_of(d["cm"]) if d is not None else None
        have = [v for v in rows.values() if v is not None]
        if have:
            table[name] = dict(
                scope=scope, lam=lam, per_seed=rows,
                F2_mean=float(np.mean([v["F2"] for v in have])),
                F2_sd_ddof1=float(np.std([v["F2"] for v in have], ddof=1)) if len(have) > 1 else None,
                global_mean=float(np.mean([v["global_miou"] for v in have])),
                sign_absent_fp_mean=float(np.mean([v["sign_absent_fp"] for v in have])),
                trunk_absent_fp_mean=float(np.mean([v["trunk_absent_fp"] for v in have])),
                n_seeds=len(have))
        else:
            table[name] = dict(scope=scope, lam=lam, per_seed=rows, status="pending")

    base = table.get("full_v2", {})
    def delta(name, key):
        r = table.get(name, {})
        if "status" in r or not base or "F2_mean" not in base:
            return None
        return float(r[key] - base[key])
    for name in table:
        table[name]["delta_F2_vs_full_v2"] = delta(name, "F2_mean")
        table[name]["delta_global_vs_full_v2"] = delta(name, "global_mean")

    res = dict(part="V2b 闭环消融汇总（dense_fog val，仅 val）",
               note="基线 full_v2 与 v2b λ=0.5 present 读已归档 val CM；其余变体读 ablation_v2b 输出；缺失标 pending",
               table=table)
    os.makedirs(ABL_ROOT, exist_ok=True)
    jp = os.path.join(ABL_ROOT, "ablation_summary.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, allow_nan=False)

    L = []; A = L.append
    A("# V2b 消融汇总（dense_fog val）\n")
    A("> 只用于论证方法选择（λ 与监督范围），不接触 test。\n")
    A("| 变体 | λ | scope | F2 (mean±sd) | ΔF2 vs full_v2 | Δglobal | sign误报 | trunk误报 | 状态 |")
    A("|---|---:|---|---:|---:|---:|---:|---:|---|")
    for name, r in table.items():
        if "status" in r:
            A(f"| {name} | {r['lam']} | {r['scope']} | — | — | — | — | — | pending |")
            continue
        sd = r["F2_sd_ddof1"]
        sds = f"±{sd:.5f}" if sd is not None else ""
        df2 = r["delta_F2_vs_full_v2"]; dg = r["delta_global_vs_full_v2"]
        A(f"| {name} | {r['lam']} | {r['scope']} | {r['F2_mean']:.5f}{sds} | "
          f"{df2:+.5f} | {dg:+.5f} | {r['sign_absent_fp_mean']:.0f} | "
          f"{r['trunk_absent_fp_mean']:.0f} | {r['n_seeds']} seeds |")
    A("")
    A("## 结论口径\n")
    A("- λ 敏感性：比较 present_l0000/0250/0500/1000 的 ΔF2 与 sign/trunk 误报，选增益最大且副作用可控者。")
    A("- 监督范围：比较 present_l0500 vs all_l0500，论证 present-only 是否必要。")
    A("- 所有数值来自 dense_fog val（78 帧 × 种子），与终考 test 独立，不可直接混用。")
    mp = os.path.join(ABL_ROOT, "ablation_summary_report.md")
    with open(mp, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    done = [k for k, v in table.items() if "status" not in v]
    print(json.dumps(dict(json=jp, report=mp, ready=done,
                          pending=[k for k, v in table.items() if "status" in v]),
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
