# -*- coding: utf-8 -*-
"""方向27/24/29 定论实验公共底座。

只读冻结产物，不重跑训练、不访问 test。所有阈值/门槛从上游 config 读取，
不在此文件硬编码判据。产物只在 finalize_outputs/ 下新增，不改任何既有 decision。
"""
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)                       # 03_code（2）
V4 = os.path.join(REPO, "salsa_v4_beam")
D27_31 = os.path.join(REPO, "s64_s68_directions")
OUT = os.path.join(HERE, "finalize_outputs")

# V4 修正先导产物（唯一冻结 run，SHA 于 gate0.json 封存）
V4_RUN = os.path.join(V4, "outputs", "v4_beam", "271428835959", "s42")
SEAL = os.path.join(V4, "outputs", "seal", "s21_s22")


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def ensure(p):
    d = os.path.dirname(os.path.abspath(p))
    if d:
        os.makedirs(d, exist_ok=True)
    return p


def jload(p):
    with open(p, encoding="utf-8-sig") as f:
        return json.load(f)


def jdump(p, obj):
    ensure(p)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_jsonable(obj), f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(tmp, p)
    return p


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (bool,)) or o is None or isinstance(o, str):
        return o
    if isinstance(o, (int,)):
        return int(o)
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            v = float(o)
            return v if __import__("math").isfinite(v) else None
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return _jsonable(o.tolist())
    except ImportError:
        pass
    if isinstance(o, float):
        return o if __import__("math").isfinite(o) else None
    return o


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def md(text):
    """写出 Markdown 报告。"""
    ensure(text[0])
    with open(text[0], "w", encoding="utf-8") as f:
        f.write(text[1])
    return text[0]


def require_file(p, what):
    if not os.path.exists(p):
        raise RuntimeError("缺少 %s：%s" % (what, p))
    return p


def v4_cfg():
    return jload(os.path.join(V4, "config.json"))


def d2731_cfg():
    return jload(os.path.join(D27_31, "config.json"))


def banner(title, kv=None):
    log("=" * 68)
    log(title)
    if kv:
        for k, v in kv.items():
            log("  %s: %s" % (k, v))
    log("=" * 68)
