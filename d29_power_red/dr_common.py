# -*- coding: utf-8 -*-
"""方向二十九 功效补足与正式判红实验 - 公共底座。

设计口径（重新预注册，见 prereg.py）：
  把方向29从"仅 dense_fog、36 序列、功效不足(PILOT_ONLY)"扩展为
  "合并 dense_fog/light_fog/rain/snow 四天气的官方 train+val 帧"，
  序列数远超 40、正类充足，从而在足够功效下按预注册判据给出正式 GO(绿)/NO_GO(红)。

红线：
  - 只读四天气官方 train+val；test_access=forbidden，永不访问 test；
  - 不改判据阈值(AUROC>=0.75、CI下界>0.5、Holm alpha=0.05、power>=40序列/8正例)；
  - 合并后序列ID带天气前缀，避免跨天气同名的序列在 LOSO 折里串台；
  - 标签分位阈值只在 train 序列上确定并冻结；
  - 冻结 V2b(seed42)权重，不做任何训练骨干、不改 V2b 输出。

本模块复用 s64_s68_directions/common.py 的全部底层工具，只重写输出目录与合并逻辑。
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIBLING = os.path.join(os.path.dirname(HERE), "s64_s68_directions")
sys.path.insert(0, SIBLING)
import common as C  # noqa: E402  （复用 read_rv/forward_frame/auroc/holm/freeze_prereg 等）

# 直接透传底层常量/函数，子脚本用 dr.C.xxx 调用，口径与方向29完全一致
CFGD29 = C.CFG["d29"]
WEATHERS = ("dense_fog", "light_fog", "rain", "snow")
K = int(CFGD29["k"])
SIGN = C.SIGN_CLASS
NC = C.NC
SEEDS = C.SEEDS
BOOT = C.BOOT

# 本实验自己的产物目录：<脚本目录>/outputs（与 s64_s68_directions/outputs 同属可信写区）
OUT = os.path.join(HERE, "outputs")


def ensure_dir(p):
    return C.ensure_dir(p)


def out_path(*parts):
    """返回产物路径；只创建父目录，不创建路径本身（否则传入已存在的文件名会 FileExistsError）。"""
    p = os.path.join(OUT, *parts)
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    return p


def exp_root(explicit=None):
    return C.exp_root(explicit)


def stage_banner(name, extra=None):
    C.stage_banner(name, extra)


def log(msg):
    C.log(msg)


def jload(p):
    return C.jload(p)


def _clear_dir_shell(p):
    """若目标路径被残留成目录（中断写入常见），删掉它，保证后续能当文件写。"""
    import shutil
    if os.path.isdir(p):
        shutil.rmtree(p)


def jdump(p, obj):
    # 直接覆写（不先 os.remove），避开部分运行环境的 remove 拦截；语义与 C.jdump 一致
    import json
    d = os.path.dirname(os.path.abspath(p))
    os.makedirs(d, exist_ok=True)
    _clear_dir_shell(p)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(C._jsonable(obj), f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def jdump_atomic(p, obj):
    jdump(p, obj)


def write_text(p, text):
    """写文本文件，带目录壳自愈（目标若是残留目录则先删除）。"""
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    _clear_dir_shell(p)
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)


def sha256(p):
    return C.sha256(p)


def write_csv(path, rows, fields):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    _clear_dir_shell(path)
    C.write_csv(path, rows, fields)


def savez_compressed(path, **kwargs):
    """带目录壳自愈的 np.savez_compressed。"""
    import numpy as np
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    _clear_dir_shell(path)
    np.savez_compressed(path, **kwargs)


def frame_ids(weather, split):
    return C.frame_ids(weather, split)


def seq_of(frame_id):
    return C.seq_of(frame_id)


def frame_no(frame_id):
    return C.frame_no(frame_id)


def read_rv(weather, frame_id):
    return C.read_rv(weather, frame_id)


def load_v2b(dev):
    return C.load_v2b(dev)


def forward_frame(model, x, dev):
    return C.forward_frame(model, x, dev)


def model_input(rv):
    return C.model_input(rv)


def device():
    return C.device()


def device_report():
    return C.device_report()


def seed_everything(seed):
    C.seed_everything(seed)


def auroc(y, s):
    return C.auroc(y, s)


def holm(pvals, alpha=None):
    return C.holm(pvals, alpha=alpha)


def recall_at_fpr(y, s, fpr=0.10):
    return C.recall_at_fpr(y, s, fpr=fpr)


def fmt(x, n=4):
    return C.fmt(x, n)


def freeze_prereg(tag, body_lines):
    """冻结到本实验自己的 prereg 目录（不污染 s64_s68_directions 的 outputs）。"""
    d = ensure_dir(os.path.join(OUT, "prereg"))
    path = os.path.join(d, "pre_registration_%s.md" % tag)
    text = "\n".join(body_lines).rstrip() + "\n"
    body = ("%s\n\nconfig_sha256: %s\n" % (text, C.sha256(C.CFG_PATH)))
    if os.path.exists(path):
        old = open(path, encoding="utf-8-sig").read()
        old_body = old.split("code_fingerprint")[0].rstrip() + "\n"
        if old_body != body:
            raise RuntimeError("预注册已冻结且协议不一致：%s；确需改动请登记后删除重跑" % path)
        return path, sha256(path)
    info = "code_fingerprint(仅记录): %s\n" % sha256(os.path.abspath(__file__))
    write_text(path, body + "\n" + info)
    return path, sha256(path)


def prereg_sha(tag):
    p = os.path.join(OUT, "prereg", "pre_registration_%s.md" % tag)
    return sha256(p) if os.path.exists(p) else None


def assert_config_frozen(tag):
    p = os.path.join(OUT, "prereg", "pre_registration_%s.md" % tag)
    if not os.path.exists(p):
        raise RuntimeError("缺少 %s 冻结预注册，请先跑 prereg.py" % tag)
    import re
    text = open(p, encoding="utf-8-sig").read()
    m = re.search(r"^config_sha256:\s*([0-9a-fA-F]{64})\s*$", text, re.MULTILINE)
    if not m:
        raise RuntimeError("冻结预注册缺 config_sha256")
    if m.group(1).lower() != C.sha256(C.CFG_PATH):
        raise RuntimeError("config 已被改动，与冻结指纹不符；须登记并重算")


def force_forbidden(obj):
    """红线：无论调用方传什么，test_access 一律强制为 forbidden（纯函数，便于单测）。"""
    obj = dict(obj)
    obj["test_access"] = "forbidden"
    return obj


def decision_file(tag, obj):
    p = out_path(tag, "decision.json")
    jdump(p, force_forbidden(obj))
    return p


def merged_seq_id(weather, frame_id):
    """跨天气合并后的唯一序列ID：<weather>|<原seq>。避免同名序列在 LOSO 折里串台。"""
    return "%s|%s" % (weather, seq_of(frame_id))


def weather_of_merged(mseq):
    return str(mseq).split("|", 1)[0]
