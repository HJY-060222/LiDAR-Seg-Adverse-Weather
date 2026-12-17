# -*- coding: utf-8 -*-
"""第二步：生成最小可审查复现包 ZIP（不覆盖旧包）。

收录：权威源JSON/NPZ + 重算脚本 + 重算产物 + 不变量测试结果 + 比对结果 +
74序列清单 + README + SHA256SUMS。零训练，只打包。
用法：python build_pack.py
"""
import os, json, hashlib, zipfile, datetime
import d3e_common_bridge as B

ROOT = B.ROOT
STAGE = os.path.join(B.OUT_REPRO, "pack_stage")
ZIP = os.path.join(B.ROOT, "05_results", "reanalysis",
                   "d3e_repro_pack_%s.zip" % datetime.datetime.now().strftime("%Y%m%d"))


def add(src, arc):
    if not os.path.exists(src):
        print("  [SKIP 缺失]", arc); return 0
    os.makedirs(os.path.dirname(os.path.join(STAGE, arc)) or STAGE, exist_ok=True)
    import shutil
    shutil.copy2(src, os.path.join(STAGE, arc)); return 1


def main():
    sha, _ = B.freeze("build_pack", ["只打包冻结文件与重算产物,不改任何源文件",
                                     "不覆盖旧v7_d3e_fix_pack;SHA256SUMS逐件校验"])
    import shutil
    shutil.rmtree(STAGE, ignore_errors=True); os.makedirs(STAGE, exist_ok=True)
    n = 0
    # 1 重算脚本（第三方可独立重跑）
    for f in ("d3e_common_bridge.py", "recompute_tables.py", "run_invariant_tests.py",
              "reproduce_figure.py", "compare_with_paper.py", "RUNME.md"):
        n += add(os.path.join(os.path.dirname(__file__), f), "scripts/" + f)
    # 2 权威源
    for ent in B.source_manifest():
        if ent.get("exists"):
            n += add(os.path.join(ROOT, ent["path"]), "frozen/" + ent["path"])
    # 3 重算产物
    for f in ("tables_recomputed.json", "invariant_results.json", "comparison_result.json",
              "figure4_reproduced.png", "figure4_reproduced.json"):
        n += add(os.path.join(B.OUT_REPRO, f), "out/" + f)
    # 4 README
    readme = os.path.join(STAGE, "README.md")
    with open(readme, "w", encoding="utf-8") as fh:
        fh.write("# 方向三最小可审查复现包（第二步）\n\n"
                 "零训练、零新前向。用 scripts/ 下脚本从 frozen/ 逐点重算 Table 3–5 与 Figure 4。\n\n"
                 "## 复核顺序\n"
                 "1. `python recompute_tables.py` → out/tables_recomputed.json\n"
                 "2. `python run_invariant_tests.py` → 4项不变量（156→74映射、20类CM保留invalid=20、"
                 "各基线自身冻结阈值、proxy≠原生DSOR）\n"
                 "3. `python reproduce_figure.py` → out/figure4_reproduced.png\n"
                 "4. `python compare_with_paper.py` → 与论文逐格比对（容差1e-4）\n\n"
                 "## 边界\n"
                 "test 仅在冻结工作点评一次；density proxy 标 protocol-inconsistent 禁作阳性；\n"
                 "R3 的500次bootstrap为粗估、R5 旧CI已撤回。数据受 SemanticSTF 再分发条款约束。\n")
    # 5 SHA256SUMS
    lines = []
    for dp, _, fs in os.walk(STAGE):
        for f in sorted(fs):
            p = os.path.join(dp, f); rel = os.path.relpath(p, STAGE).replace("\\", "/")
            if rel == "SHA256SUMS.txt": continue
            h = hashlib.sha256(open(p, "rb").read()).hexdigest()
            lines.append("%s  %s" % (h, rel))
    open(os.path.join(STAGE, "SHA256SUMS.txt"), "w").write("\n".join(lines) + "\n")
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for dp, _, fs in os.walk(STAGE):
            for f in fs:
                p = os.path.join(dp, f)
                z.write(p, os.path.relpath(p, STAGE).replace("\\", "/"))
    z = zipfile.ZipFile(ZIP)
    bad = z.testzip(); z.close()
    print("复现包生成:", ZIP)
    print("  文件数", n + 2, "字节", os.path.getsize(ZIP), "CRC", bad or "PASS",
          "SHA256", hashlib.sha256(open(ZIP, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
