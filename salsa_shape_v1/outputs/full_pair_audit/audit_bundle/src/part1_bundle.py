# -*- coding: utf-8 -*-
"""方向十九 Part 1：源码 / 测试 / 已有产物的只读回传打包。

严格只读：只读取 salsa_shape_v1 源码与 outputs 已有产物，全部写入
outputs/full_pair_audit/audit_bundle/，不删改任何原文件，不访问 test 划分。

任务书 1.1：目录树 + 每个 .py 行数与 SHA-256 + EXP_ROOT / STF_RAW_ROOT 环境值。
任务书 1.2：须原文回传的源码文件（复制到 audit_bundle/src/，保持相对路径）。
任务书 1.3：Seed 42 已有结果产物（复制到 audit_bundle/results/）。
任务书 1.2.6：tests 文件名 + 最近一次运行记录（本脚本实跑单测并保存日志）。
"""
import os
import sys
import json
import shutil
import hashlib
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
RAW = os.environ.get("STF_RAW_ROOT", os.path.join(ROOT, "01_data", "SemanticSTF"))
AUDIT = os.path.join(OUT, "full_pair_audit")
BUNDLE = os.path.join(AUDIT, "audit_bundle")
SRC_DST = os.path.join(BUNDLE, "src")
RES_DST = os.path.join(BUNDLE, "results")
PY = sys.executable

MISSING = "MISSING"

SRC_FILES = [
    "main.py", "train.py", "data.py", "metrics.py", "bias_check.py",
    "signal_summary.py", "independent_recheck.py",
    # 方向十九本轮新增脚本（GPT 要做逐行代码级审计，必须一并回传）
    "part1_bundle.py", "full_pair_val_audit.py", "part3_gate.py",
    "models/salsa_full.py", "models/salsa_shape.py", "models/local_shape.py",
    "models/__init__.py",
    "tests/test_shape.py",
    "run_all.ps1", "run_attribution.ps1", "run_full_pair_d19.ps1", "README.md",
]
RESULT_FILES = [
    "parity.json", "audit.json", "audit_frames.json", "bench_1epoch.json",
    "run_manifest.json", "fit_pair_summary.json", "val_report_s42.json",
    "perm_control.json", "bias_check.json", "ablation_summary.json",
    "independent_recheck.json", "signal_summary.json",
    "smoke.json",
    "train_full_s42.csv", "train_shape_s42.csv",
    "ablation_full_pair/train_full_pair_s42.csv",
    "ablation_full_pair/val_report_full_pair_s42.json",
    "ablation_shape_ce/train_shape_ce_s42.csv",
    "ablation_shape_ce/val_report_shape_ce_s42.json",
]
LOG_FILES = ["run_all_20261207.log"]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def line_count(p):
    with open(p, "rb") as f:
        return sum(1 for _ in f)


def dir_tree(base, max_depth=2):
    """返回 base 下 max_depth 层的目录/文件相对路径树（只读）。"""
    rows = []
    base = os.path.abspath(base)
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        rel = os.path.relpath(root, base)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        if depth >= max_depth:
            dirs[:] = []
        for d in sorted(dirs):
            rows.append(os.path.join(rel, d).replace("\\", "/") + "/")
        for fn in sorted(files):
            rows.append(os.path.join(rel, fn).replace("\\", "/"))
    return sorted(rows)


def main():
    os.makedirs(SRC_DST, exist_ok=True)
    os.makedirs(RES_DST, exist_ok=True)

    # 1.1 源码指纹（行数 + SHA-256）
    py_meta = {}
    for rel in SRC_FILES:
        src = os.path.join(HERE, rel)
        if not os.path.isfile(src):
            py_meta[rel] = dict(status=MISSING)
            continue
        dst = os.path.join(SRC_DST, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)  # 只读原文件，写入隔离 bundle
        meta = dict(status="copied", sha256=sha256_file(src))
        if rel.endswith(".py"):
            meta["lines"] = line_count(src)
        py_meta[rel] = meta

    # 1.3 Seed 42 已有结果产物
    result_meta = {}
    for rel in RESULT_FILES:
        src = os.path.join(OUT, rel)
        if not os.path.isfile(src):
            result_meta[rel] = dict(status=MISSING)
            continue
        dst = os.path.join(RES_DST, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        result_meta[rel] = dict(status="copied", sha256=sha256_file(src),
                                bytes=os.path.getsize(src))
    for rel in LOG_FILES:
        src = os.path.join(OUT, rel)
        if os.path.isfile(src):
            dst = os.path.join(RES_DST, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            result_meta[rel] = dict(status="copied", sha256=sha256_file(src),
                                    bytes=os.path.getsize(src))
        else:
            result_meta[rel] = dict(status=MISSING)

    # 训练日志规范化：列出每轮实际存在的字段；lr / best_epoch 不臆造
    # train.py 的 CSV 无 lr 列 → 标 MISSING；best_epoch 从 val_global_miou 列实算。
    import csv
    norm = {}
    for tag, rel in (
        ("full", "train_full_s42.csv"),
        ("shape", "train_shape_s42.csv"),
        ("full_pair", "ablation_full_pair/train_full_pair_s42.csv"),
        ("shape_ce", "ablation_shape_ce/train_shape_ce_s42.csv"),
    ):
        p = os.path.join(OUT, rel)
        if not os.path.isfile(p):
            norm[tag] = dict(status=MISSING)
            continue
        with open(p, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        cols = list(rows[0].keys()) if rows else []
        best_ep = None
        if rows and "val_global_miou" in cols:
            vals = [(float(r["val_global_miou"]), int(r["epoch"])) for r in rows]
            best_ep = max(range(len(vals)), key=lambda i: vals[i][0])
            best_ep = vals[best_ep][1]
        norm[tag] = dict(status="ok", source=rel, epochs=len(rows), columns=cols,
                         lr_column="MISSING (train_*.csv 未记录 lr；冻结配置见任务书 3.2)",
                         best_epoch_from_val_global_miou=best_ep)
    result_meta["normalized_train_logs"] = norm

    # 1.2.6 单测最近一次运行记录：实跑并保存日志（不修改任何资产）
    test_files = sorted(fn for fn in os.listdir(os.path.join(HERE, "tests"))
                        if fn.endswith(".py"))
    env = dict(os.environ)
    env.setdefault("EXP_ROOT", ROOT)
    env["PYTHONUTF8"] = "1"
    try:
        proc = subprocess.run([PY, "-m", "unittest", "discover", "-s", "tests", "-v"],
                              cwd=HERE, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=600)
        test_log = proc.stdout.decode("utf-8", errors="replace")
        test_rc = proc.returncode
    except Exception as exc:  # 不允许因单测异常中断打包
        test_log = f"MISSING: unittest run failed: {type(exc).__name__}: {exc}"
        test_rc = None
    log_path = os.path.join(RES_DST, "unittest_last_run.log")
    with open(log_path, "w", encoding="utf-8") as h:
        h.write(test_log)

    report = dict(
        part="Part 1 - 源码与已有产物只读回传",
        environment=dict(EXP_ROOT=ROOT, STF_RAW_ROOT=RAW,
                         cwd=HERE, python=PY, note="来自环境变量 / 代码默认，未写入或修改"),
        source_tree=dir_tree(HERE, max_depth=2),
        outputs_tree=dir_tree(OUT, max_depth=2),
        source_files=py_meta,
        result_files=result_meta,
        unit_tests=dict(files=test_files, returncode=test_rc,
                        log="results/unittest_last_run.log",
                        summary_line=next((ln.strip() for ln in test_log.splitlines()
                                           if "OK" in ln or "FAILED" in ln), MISSING)),
        redlines=dict(test_access="forbidden (data.py split in {train,val} only)",
                      modified_originals=False,
                      write_scope="outputs/full_pair_audit/audit_bundle/ only"),
    )
    with open(os.path.join(AUDIT, "part1_bundle_manifest.json"), "w", encoding="utf-8") as h:
        json.dump(report, h, ensure_ascii=False, indent=2)
    print(json.dumps(dict(part=report["part"], bundle=BUNDLE,
                          source_files=len(py_meta), result_files=len(result_meta),
                          unit_test=report["unit_tests"]["summary_line"]),
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
