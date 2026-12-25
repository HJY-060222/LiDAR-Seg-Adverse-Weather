# -*- coding: utf-8 -*-
"""S 级旗舰升级公共底座（step26_S_upgrade）。

设计纪律（与 step12_p1 / step19 / step20 / step22 完全一致，不另造指标）：
  - 路径全部由 __file__ 推导，允许 EXP_ROOT 环境变量覆盖；严禁中文绝对路径硬编码。
  - 唯一的既有指标/口径来源：p1_common(S) 及 d3e_common.C；本模块在其上只做薄封装，
    纯 NumPy 脚本（S1 证据包）在模块级不 import torch，仅在需要时惰性加载。
  - 预注册先 SHA-256 冻结到 06_archive 再评估；独立产物目录，绝不覆盖既有 run / 结果 JSON。
  - 阈值只在 validation / calibration 冻结，test / confirmation 每配置只评一次；
    阴性 / CI 跨零如实报告；新增文献与数字零编造。
  - 复用既有逐点缓存 ce_points_{val,test}.npz（schema 见 p1_01_export_ce.py），
    S3 换主模型后 T1 的逐点缓存必须与之同构，S1 脚本只改路径即可重跑。

本模块只提供工具与路径，不执行任何脚本主体。
"""
import os
import sys
import json
import hashlib
import datetime
import numpy as np

# ------------------------------ 路径推导（无中文硬编码） ------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))          # .../03_code（2）/step26_S_upgrade
_CODE = os.path.dirname(_HERE)                               # .../03_code（2）
_EXP = os.path.dirname(_CODE)                                # .../Scratch_Experiment
HERE = _HERE                                                 # 代码目录（物理位置，不随 --root 变化）
CODE = _CODE
ROOT = os.environ.get("EXP_ROOT") or _EXP
os.environ.setdefault("EXP_ROOT", ROOT)

# 既有底座搜索路径（顺序无关紧要，均不重名）
for _p in (_HERE, os.path.join(_CODE, "step12_p1"),
           os.path.join(_CODE, "step19_floor_raising"),
           os.path.join(_CODE, "step20_p1_uplift"),
           os.path.join(_CODE, "step22_l1_backbone"),
           os.path.join(_CODE, "step23_l3_method"),
           os.path.join(_CODE, "d3e_closure"),
           os.path.join(_CODE, "d3_enhanced_directions"),
           os.path.join(_CODE, "legacy_03_code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

D3E = os.path.join(ROOT, "05_results", "final", "d3e")
OUT = os.path.join(D3E, "step26_S_upgrade")                  # S 级唯一产物目录
ARCHIVE = os.path.join(ROOT, "06_archive")                   # 预注册冻结目录
RUNS = os.path.join(ROOT, "04_runs", "step26_S_upgrade")     # S 级独立 run 目录
CE_DIR = os.path.join(D3E, "step12_p1")                      # 既有 CE 逐点缓存目录
L1_OUT = os.path.join(D3E, "step22_l1_backbone")             # 第 1 级 backbone 产物
L1_RUNS = os.path.join(ROOT, "04_runs", "l1_backbone")       # new_Spre 等 checkpoint
WADS_OUT = os.path.join(D3E, "step20_p1_uplift")             # WADS 既有缓存/冻结
SPLITS = os.path.join(ROOT, "02_processed", "splits")
RV = os.path.join(ROOT, "02_processed", "rangeview")

SEEDS = (42, 123, 2024)
TAU_GRID = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
BOOT_SEED = 20261215
NEW_WADS_SPLIT_SEED = 20261224                               # S3-2 全新 WADS 盲测划分种子
SCORE_PREFIXES = ("q", "msp", "entropy", "maxlogit", "energy", "density", "qC")
ZT_KEYS = ("msp", "entropy", "maxlogit", "energy", "density")


def _get_S():
    """惰性加载 p1_common（含 torch / d3e_common.C），仅需要模型/指标时调用。"""
    import p1_common as S
    return S


def C():
    """惰性返回 d3e_common.C（与 step12_p1 / step19 / step20 同源指标实现）。"""
    return _get_S().C


# ------------------------------ 预注册 / 落盘 ------------------------------
def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if not np.isfinite(v) else v
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def freeze(name, rules):
    """SHA-256 冻结预注册到 06_archive（先冻结正文算出 SHA，再追加 SHA 行）。
    返回 (sha, obj)。与 u_common.freeze 同构，先冻结后评估。
    """
    os.makedirs(ARCHIVE, exist_ok=True)
    path = os.path.join(ARCHIVE, "pre_registration_s26_%s.md" % name)
    body = "# 预注册 S26 %s\n\n" % name + "\n".join("- " + str(x) for x in rules) + "\n"
    sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
    with open(path, "w", encoding="utf-8") as f:
        f.write(body + "\nSHA-256: %s\n" % sha)
    return sha, dict(task=name, rules=list(rules), sha256=sha, path=path,
                     created=datetime.datetime.now().isoformat(timespec="seconds"))


def jdump(name, obj, out_dir=None):
    """统一 JSON 落盘（_clean 处理 NaN/Inf，allow_nan=False 强制有限值）。"""
    d = OUT if out_dir is None else out_dir
    os.makedirs(d, exist_ok=True)
    obj = _clean(dict(obj))
    obj.setdefault("generated", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    p = os.path.join(d, name)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
    return p


def jload(name, out_dir=None):
    d = OUT if out_dir is None else out_dir
    p = name if os.path.isabs(name) else os.path.join(d, name)
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha(obj):
    """结构化对象 SHA-256（sort_keys 稳定序列化），供锁文件哈希自洽校验。"""
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


# ------------------------------ 逐点缓存 / 指标 ------------------------------
def cache_path(split, path=None):
    """既有 CE 缓存；path 可指向 S3 换主模型后同构的 T1 逐点缓存。"""
    return path if path is not None else os.path.join(CE_DIR, "ce_points_%s.npz" % split)


def load_cache(split, path=None):
    p = cache_path(split, path)
    if not os.path.exists(p):
        raise FileNotFoundError("缺逐点分数缓存 %s；请先运行 p1_01_export_ce.py 或 S3 导出脚本" % p)
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}


def q3(z, seeds=SEEDS):
    """(3,n) 逐 seed 分数 → (n,) 按点三 seed 平均。"""
    return np.mean(np.asarray(z, dtype=np.float64), axis=0)


def qmean(d, prefix="q", seeds=SEEDS):
    """从逐点缓存 dict 取三 seed 平均（与 floor_common.qmean 同实现）。"""
    return q3(np.stack([d["%s_s%d" % (prefix, s)].astype(float) for s in seeds]), seeds)


def cm_metrics(y, base, score, tau):
    """统一 mIoU_OF 口径：yhat = 20 if score >= tau else base。"""
    cc = C()
    yhat = cc.closedloop_pred(np.asarray(score, float), np.asarray(base, np.int64), tau).astype(np.int64)
    r = cc.miou_of_from_cm(cc.miou_of_cm(y, yhat))
    return dict(miou_of=float(r["miou_of"]), fp_invalid=int(r["n_fp_invalid"]),
                fi=int(r["n_fi"]), rejected=int((yhat == 20).sum()))


def freeze_tau(y, base, score, grid=None):
    """在给定时序集合上按 pooled mIoU_OF 最大冻结 tau，并列取大 tau。"""
    grid = TAU_GRID if grid is None else grid
    best = None
    for tau in grid:
        m = cm_metrics(y, base, score, tau)["miou_of"]
        if best is None or (m, float(tau)) > (best[1], best[0]):
            best = (float(tau), float(m))
    return best[0], best[1]


def seq_boot_paired(diff, n_boot=10000, seed=BOOT_SEED):
    """序列级配对差成块 bootstrap CI（与 S.seq_boot_paired 同实现）。"""
    a = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    b = rng.choice(a, size=(n_boot, len(a))).mean(1)
    return [float(np.quantile(b, .025)), float(np.quantile(b, .975))]


def seq_ids_from_cache(d):
    """从 test 缓存读取 seq / frame_id；val 缓存无 seq 时返回 None。"""
    if "seq" in d:
        return np.asarray(d["seq"], dtype=np.int64)
    return None


def require_cache_keys(d, keys, who):
    miss = [k for k in keys if k not in d]
    if miss:
        raise KeyError("[%s] 逐点缓存缺键 %s；现有键 %s" % (who, miss, sorted(d.keys())[:12]))


def get_split(split, weather="snow"):
    """读 02_processed/splits/{weather}_split.json 的帧列表（str）。"""
    p = os.path.join(SPLITS, "%s_split.json" % weather)
    if not os.path.exists(p):
        raise FileNotFoundError("缺划分文件 %s" % p)
    return [str(x) for x in json.load(open(p, encoding="utf-8"))[split]]


# 兼容别名（供沿用既有 p1_common 命名习惯的脚本使用）
_get_split = get_split


def arg_root():
    """命令行可选 --root 覆盖 EXP_ROOT（便于在干净复现目录运行，无路径硬编码）。"""
    import argparse
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--root", default=None, help="覆盖 Scratch_Experiment 根目录")
    a, _ = ap.parse_known_args()
    if a.root:
        global ROOT, D3E, OUT, ARCHIVE, RUNS, CE_DIR, L1_OUT, L1_RUNS, WADS_OUT, SPLITS, RV
        ROOT = os.path.abspath(a.root)
        os.environ["EXP_ROOT"] = ROOT
        D3E = os.path.join(ROOT, "05_results", "final", "d3e")
        OUT = os.path.join(D3E, "step26_S_upgrade")
        ARCHIVE = os.path.join(ROOT, "06_archive")
        RUNS = os.path.join(ROOT, "04_runs", "step26_S_upgrade")
        CE_DIR = os.path.join(D3E, "step12_p1")
        L1_OUT = os.path.join(D3E, "step22_l1_backbone")
        L1_RUNS = os.path.join(ROOT, "04_runs", "l1_backbone")
        WADS_OUT = os.path.join(D3E, "step20_p1_uplift")
        SPLITS = os.path.join(ROOT, "02_processed", "splits")
        RV = os.path.join(ROOT, "02_processed", "rangeview")
    return ROOT
