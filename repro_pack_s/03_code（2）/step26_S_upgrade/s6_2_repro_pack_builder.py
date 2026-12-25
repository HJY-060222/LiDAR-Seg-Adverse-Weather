# -*- coding: utf-8 -*-
"""S6-2 复现包 v4 构建辅助（只整理清单与 SHA-256，不联网、不上传）。

功能：
  - 扫描 step26_S_upgrade 产物与 06_archive 预注册文件，生成 SHA256SUMS.txt；
  - 生成英文 README 骨架（环境、执行顺序、预期输出对照、诚信边界）；
  - 检查公开脚本中是否存在本地中文硬编码路径（E:\\大三 / 03_code（2） 字面量），
    发现则列入整改清单（本目录脚本均已参数化，仅作兜底校验）。

上传 GitHub 新分支由人工执行（保留旧三个冻结分支不动）。

用法：python s6_2_repro_pack_builder.py [--pack-dir <目标打包目录>]
"""
import os
import re
import argparse
import s26_common as X

HARDCODED = [r"E:\\大三", r"03_code（2）", r"E:/大三"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-dir", default=None)
    a = ap.parse_args()
    X.arg_root()
    pack = a.pack_dir or os.path.join(X.ROOT, "repro_pack_s")
    os.makedirs(pack, exist_ok=True)

    # 1) 汇总可公开文件：本目录脚本 + S 级产物 JSON/CSV/图 + 06_archive 预注册
    files = []
    for folder in (X.HERE, X.OUT, X.ARCHIVE):
        if not os.path.isdir(folder):
            continue
        for fn in sorted(os.listdir(folder)):
            if not re.search(r"\.(py|json|md|csv|pdf|svg|png)$", fn, re.I):
                continue
            if fn.startswith("prereg_p1") or fn.startswith("pre_registration_p1") or fn.startswith("pre_registration_l"):
                continue  # 既有旧预注册已在其包内，避免重复纳入
            # 自引用防护：打包器/审计器自身带 generated 秒级时间戳的输出不得纳入清单，
            # 否则每次重建都会改写自身哈希，导致干净环境 sha256sum -c 无法稳定通过。
            if fn in ("s6_2_pack_manifest.json", "s7_1_submission_audit.json"):
                continue
            fp = os.path.join(folder, fn)
            if os.path.isfile(fp):
                files.append(fp)
    lines = ["%s  %s" % (X.sha256_file(fp), os.path.relpath(fp, X.ROOT).replace("\\", "/")) for fp in files]
    sums = os.path.join(pack, "SHA256SUMS.txt")
    with open(sums, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    # 2) 硬编码路径兜底校验
    # 只查真正用于路径/命令的代码字符串字面量；跳过本检查脚本自身（其 HARDCODED 词表与 docstring
    # 含这些特征串，属自检误报）、跳过 docstring 与注释行，避免把说明文字当违规。
    violations = []
    for fp in files:
        if not fp.endswith(".py") or os.path.abspath(fp) == os.path.abspath(__file__):
            continue
        lines = open(fp, encoding="utf-8").read().splitlines()
        in_doc = False
        for ln in lines:
            s = ln.strip()
            if s.startswith('"""') or s.startswith("'''"):
                # 单行或三引号起始/结束
                if s.count('"""') + s.count("'''") == 1:
                    in_doc = not in_doc
                continue
            if in_doc or s.startswith("#"):
                continue
            for pat in HARDCODED:
                for m in re.finditer(r"""["'][^"']*""" + re.escape(pat) + r"""[^"']*["']""", ln):
                    violations.append((os.path.basename(fp), pat, m.group(0)[:100]))

    readme = """# Reproducibility Package S (submission)

This directory accompanies "Learning Semantic Decidability in Snowy LiDAR Point Clouds with Explicit Invalid-Label Supervision".
It contains the S-level upgrade scripts, pre-registration records (SHA-256 anchored), and result summaries.

## Environment
Python 3.13, PyTorch 2.7.1+cu118, NumPy 2.x, scikit-learn, matplotlib, python-docx.
Set `EXP_ROOT` to the Scratch_Experiment root if running outside the original location (no hardcoded local paths).

## Execution order (see step26_S_upgrade/README.md)
1. S1 zero-training evidence: s1_1_matched_budget.py -> s1_2_budget_sweep.py -> s1_3_calibration_diag.py -> s1_4_seqsplit_audit.py
2. S2 unified CE protocol: s2_1_amask_ce.py --all ; s2_2_cfrozen_cosine.py --all ; s2_3_arms_table.py
3. S3 main-line replacement: s3_1_protocol_freeze.py (push to GitHub BEFORE any test eval) -> s3_2_t1_decoupled_train.py --all -> s3_3_t2t3_export.py --split test -> s3_4_wads_blind_confirm.py --export/--eval -> s3_5_external_forward.py
4. S4/S6: s4_1_ref_doi_audit.py ; s4_2_forest_plot.py ; s6_1_global_number_audit.py ; s6_2_repro_pack_builder.py

## Integrity & boundaries
- Pre-registration files in 06_archive are SHA-256 anchored and frozen before evaluation.
- Test/confirmation sets are evaluated once per configuration; thresholds are frozen on validation/calibration only.
- Negative and cross-zero CI outcomes are reported honestly. WADS active-snow and Snowy Scenes physical snow are
  label-mapping stress tests with non-equivalent label semantics, not external semantic-decidability validation.
- Older frozen packages (20261217, ce-20261220, v3-submission-20261224) remain untouched.
"""
    rp = os.path.join(pack, "README.md")
    with open(rp, "w", encoding="utf-8") as f:
        f.write(readme)
    X.jdump("s6_2_pack_manifest.json", dict(pack_dir=pack, n_files=len(files),
            hardcoded_violations=violations, sha256sums=os.path.basename(sums)))
    print("S6-2 完成 ->", pack, "| 文件数:", len(files), "| 硬编码路径违规:", len(violations))
    for v in violations[:10]:
        print("  [违规]", v)


if __name__ == "__main__":
    main()
