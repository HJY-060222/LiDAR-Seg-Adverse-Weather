# -*- coding: utf-8 -*-
"""方向二十七至三十一共享底座：路径、切分、冻结、统计口径、IO。

红线（与 99 口径与纪律一致）：
  1) 只读 train/val，任何 "test" 入口在读取帧之前就拒绝；
  2) 不读取任何真实天气标签来构造方向二十七/三十/三十一的监督（方向二十八除外，它本来就是用 WADS 真值）；
  3) 阈值/超参只在 train（或训练折）上定，val 一次性使用；
  4) 统计口径：种子 42/123/2024，三种子均值±样本标准差(ddof=1)，
     配对先帧内求均值再按序列块 bootstrap 10000 次，主要比较 Holm 校正。
"""
import csv
import hashlib
import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CFG_PATH = os.path.join(HERE, "config.json")
OUT = os.path.join(HERE, "outputs")
TESTS = os.path.join(HERE, "tests")

with open(CFG_PATH, encoding="utf-8-sig") as _f:
    CFG = json.load(_f)

H = int(CFG["image"]["H"])
W = int(CFG["image"]["W"])
NC = int(CFG["image"]["NC"])
ALLOWED_SPLITS = tuple(CFG["allowed_splits"])
SEEDS = [int(s) for s in CFG["seeds"]]
BOOT = CFG["bootstrap"]
VOID_LABEL = int(CFG["void_label"])
SIGN_CLASS = int(CFG["sign_class"])


# --------------------------------------------------------------------------- #
# 基础 IO / 环境
# --------------------------------------------------------------------------- #
def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def out_path(*parts):
    """拼输出路径并建好目录：末段无扩展名时本身当目录建（d27/d31...），有扩展名时建其父目录。"""
    p = os.path.join(OUT, *parts)
    ensure_dir(os.path.dirname(os.path.abspath(p)))
    if not os.path.splitext(p)[1]:
        ensure_dir(p)
    return p


def jload(path):
    # utf-8-sig：容忍 Windows 编辑器/PowerShell 写入的 BOM
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def jdump(path, obj):
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    if os.path.exists(path):
        os.remove(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_jsonable(obj), f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def db_sha(*paths):
    return {os.path.basename(p): sha256(p) for p in paths if os.path.exists(p)}


def write_csv(path, rows, fields):
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _csv_cell(r.get(k, "")) for k in fields})
    return path


def _csv_cell(v):
    if isinstance(v, (np.floating,)):
        return "%.10g" % float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return int(bool(v))
    return v


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def seed_everything(seed):
    random.seed(int(seed))
    np.random.seed(int(seed) % (2 ** 32 - 1))
    try:
        import torch
        torch.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    except Exception:
        pass


def device(prefer_cuda=True):
    import torch
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def device_report():
    try:
        import torch
        ok = torch.cuda.is_available()
        return {"torch": torch.__version__, "cuda": bool(ok),
                "device": torch.cuda.get_device_name(0) if ok else "cpu"}
    except Exception as exc:  # pragma: no cover
        return {"torch": None, "cuda": False, "device": "cpu", "error": str(exc)}


def exp_root(explicit=None):
    if explicit:
        p = os.path.abspath(explicit)
    else:
        p = os.environ.get("EXP_ROOT") or CFG.get("exp_root")
    if not p:
        cur = HERE
        for _ in range(8):
            cur = os.path.dirname(cur)
            if os.path.isdir(os.path.join(cur, "02_processed", "splits")):
                p = cur
                break
    if not p or not os.path.isdir(os.path.join(p, "02_processed", "splits")):
        raise RuntimeError("找不到实验根目录（含 02_processed/splits）；请设置环境变量 EXP_ROOT")
    return os.path.abspath(p)


# --------------------------------------------------------------------------- #
# 切分与帧读取
# --------------------------------------------------------------------------- #
def check_split(split):
    if split not in ALLOWED_SPLITS:
        raise PermissionError("test access forbidden: split=%r（本方向只允许 train/val）" % (split,))


def split_json(weather):
    return os.path.join(exp_root(), "02_processed", "splits", "%s_split.json" % weather)


def frame_ids(weather, split, allow_empty=False):
    check_split(split)
    d = jload(split_json(weather))
    ids = sorted(set(str(x) for x in d[split]))
    if not ids and not allow_empty:
        raise RuntimeError("%s/%s 为空" % (weather, split))
    return ids


def all_trainval_frames(weather):
    d = jload(split_json(weather))
    tr = set(str(x) for x in d["train"])
    va = set(str(x) for x in d["val"])
    return sorted(tr | va), sorted(tr), sorted(va)


def seq_of(frame_id):
    return str(frame_id).rsplit("_", 1)[0]


def frame_no(frame_id):
    tail = str(frame_id).rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else -1


def seq_disjoint_split(weather, val_ratio=None, seed=None):
    """在官方 train+val 并集上按整序列重划，返回 seq 互斥的 train/val 帧表。

    官方划分是帧级随机的，dense_fog 的 train/val 共享 16 个序列；方向二十七要求序列互斥，
    因此这里以序列为单位重划（序列名单只来自 train+val，test 不进入）。
    """
    val_ratio = float(CFG["d27"]["seq_split"]["val_ratio"] if val_ratio is None else val_ratio)
    seed = int(CFG["d27"]["seq_split"]["seed"] if seed is None else seed)
    frames, _, _ = all_trainval_frames(weather)
    by_seq = {}
    for fid in frames:
        by_seq.setdefault(seq_of(fid), []).append(fid)
    seqs = sorted(by_seq)
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(len(seqs)))
    n_val = int(round(val_ratio * len(seqs)))
    n_val = max(1, min(len(seqs) - 1, n_val))
    val_seqs = set(seqs[i] for i in order[:n_val])
    train = sorted(f for s in seqs if s not in val_seqs for f in by_seq[s])
    val = sorted(f for s in seqs if s in val_seqs for f in by_seq[s])
    meta = {"weather": weather, "val_ratio": val_ratio, "seed": seed,
            "n_seq": len(seqs), "val_seqs": sorted(val_seqs),
            "train_seqs": sorted(s for s in seqs if s not in val_seqs),
            "n_train": len(train), "n_val": len(val),
            "source": "official train+val union, sequence-disjoint re-split"}
    return train, val, meta


def rv_npz(weather, frame_id):
    return os.path.join(exp_root(), "02_processed", "rangeview", str(weather), "%s.npz" % frame_id)


def read_rv(weather, frame_id):
    """读一帧距离视图，保留原始 label（20=invalid 不改写）。"""
    p = rv_npz(weather, frame_id)
    with np.load(p, allow_pickle=False) as z:
        rng = np.asarray(z["range"], dtype=np.float32)
        it = np.asarray(z["intensity"], dtype=np.float32)
        lab = np.asarray(z["label"], dtype=np.int64)
        m = np.asarray(z["mask"], dtype=bool)
        pid = np.asarray(z["point_idx"], dtype=np.int32) if "point_idx" in z.files else np.full((H, W), -1, np.int32)
        snw = np.asarray(z["snow"], dtype=np.int64) if "snow" in z.files else np.zeros((H, W), np.int64)
    if rng.shape != (H, W):
        raise ValueError("bad rangeview shape %s/%s: %s" % (weather, frame_id, rng.shape))
    return {"range": rng, "intensity": it, "label": lab, "mask": m, "point_idx": pid, "snow": snw}


def raw_points(weather, frame_id):
    """读原始点云（N,4 或 N,5）。只用于方向三十/三十一需要真几何的场景。"""
    root = os.path.join(exp_root(), "01_data")
    if weather.startswith("kitti"):
        seq = weather.split("_", 1)[1]
        p = os.path.join(root, "SemanticKITTI", "sequences", seq, "velodyne", "%s.bin" % frame_id)
        pts = np.fromfile(p, dtype=np.float32).reshape(-1, 4)
    elif weather.startswith("wads"):
        seq = weather.split("_", 1)[1]
        p = os.path.join(root, "WADS", seq, "velodyne", "%s.bin" % frame_id)
        pts = np.fromfile(p, dtype=np.float32).reshape(-1, 4)
    else:
        p = os.path.join(root, "SemanticSTF", weather, "velodyne", "%s.bin" % frame_id)
        pts = np.fromfile(p, dtype=np.float32).reshape(-1, 5)
    return pts


def raw_labels(weather, frame_id):
    """读 WADS/SemanticKITTI 原始 .label（uint32）。STF 不支持。"""
    root = os.path.join(exp_root(), "01_data")
    if weather.startswith("wads"):
        seq = weather.split("_", 1)[1]
        p = os.path.join(root, "WADS", seq, "labels", "%s.label" % frame_id)
    elif weather.startswith("kitti"):
        seq = weather.split("_", 1)[1]
        p = os.path.join(root, "SemanticKITTI", "sequences", seq, "labels", "%s.label" % frame_id)
    else:
        raise ValueError("raw_labels 只支持 WADS / SemanticKITTI")
    return np.fromfile(p, dtype=np.uint32).reshape(-1).astype(np.int64) & 0xFFFF


def kitti_poses(seq):
    p = os.path.join(exp_root(), "01_data", "SemanticKITTI", "sequences", str(seq), "poses.txt")
    m = np.loadtxt(p, dtype=np.float64)
    if m.ndim == 1:
        m = m[None, :]
    return {i: m[i].reshape(3, 4) for i in range(m.shape[0])}


def kitti_frame_ids(seq, split):
    """SemanticKITTI 单序列的官方划分帧（保留 6 位零填充字符串）。"""
    check_split(split)
    d = jload(os.path.join(exp_root(), "02_processed", "splits", "kitti_%s_split.json" % seq))
    return [str(x).zfill(6) for x in d[split]]


# --------------------------------------------------------------------------- #
# 冻结预注册
# --------------------------------------------------------------------------- #
def freeze_prereg(tag, body_lines):
    """把该方向的预注册文本连同 config 指纹写死；同一 tag 内容不一致即拒绝运行。

    只绑定 config 指纹（协议参数），不绑定代码行——否则修一个不改协议的 bug 也要解冻，
    反而逼着人乱删冻结点。代码侧指纹作为信息字段记录，不参与一致性判定。
    """
    d = ensure_dir(os.path.join(OUT, "prereg"))
    path = os.path.join(d, "pre_registration_%s.md" % tag)
    text = "\n".join(body_lines).rstrip() + "\n"
    body = ("%s\n\nconfig_sha256: %s\n" % (text, sha256(CFG_PATH)))
    info = "code_fingerprint(仅记录): %s\n" % sha256(os.path.abspath(__file__))
    if os.path.exists(path):
        old = open(path, encoding="utf-8-sig").read()
        old_body = old.split("code_fingerprint")[0].rstrip() + "\n"
        if old_body != body:
            raise RuntimeError(
                "预注册已冻结且协议不一致：%s\n"
                "若确需修改协议，请显式删除该文件、在实验记录里登记改动与重算范围后重跑。" % path)
        return path, sha256(path)
    with open(path, "w", encoding="utf-8") as f:
        f.write(body + "\n" + info)
    return path, sha256(path)


def prereg_sha(tag):
    """已冻结预注册的 SHA-256；缺失时返回 None（不抛异常，便于分阶段单跑）。"""
    p = os.path.join(OUT, "prereg", "pre_registration_%s.md" % tag)
    return sha256(p) if os.path.exists(p) else None


def frozen_config_sha(tag):
    """从已冻结预注册文本中读出 config_sha256；缺失/格式错误返回 None。"""
    import re
    p = os.path.join(OUT, "prereg", "pre_registration_%s.md" % tag)
    if not os.path.exists(p):
        return None
    text = open(p, encoding="utf-8-sig").read()
    m = re.search(r"^config_sha256:\s*([0-9a-fA-F]{64})\s*$", text, re.MULTILINE)
    return m.group(1).lower() if m else None


def assert_config_frozen(tag):
    """校验 config 未被改动：冻结文件缺失或指纹不符即拒绝（防止阶段间偷改协议）。"""
    want = frozen_config_sha(tag)
    if want is None:
        raise RuntimeError("缺少 %s 的冻结预注册，无法校验 config 指纹；请先跑阶段1冻结" % tag)
    got = sha256(CFG_PATH)
    if want != got:
        raise RuntimeError("%s 冻结的 config_sha256=%s，当前=%s：协议已被改动，"
                           "须登记并重算（删除冻结文件后重跑阶段1）" % (tag, want[:16], got[:16]))


def decision_file(tag, obj):
    obj = dict(obj)
    # 强制覆盖：调用方即便误传 "allowed" 也必须被改回 forbidden，红线不可被参数绕过
    obj["test_access"] = "forbidden"
    path = out_path(tag, "decision.json")
    jdump(path, obj)
    return path


# --------------------------------------------------------------------------- #
# 统计口径
# --------------------------------------------------------------------------- #
def cm2(true, pred, n=2):
    """cm[i,j] = 真值 i 预测 j 的计数。"""
    t = np.asarray(true, dtype=np.int64).reshape(-1)
    p = np.asarray(pred, dtype=np.int64).reshape(-1)
    ok = (t >= 0) & (t < n) & (p >= 0) & (p < n)
    return np.bincount(t[ok] * n + p[ok], minlength=n * n).reshape(n, n).astype(np.float64)


def f1_from_cm(cm):
    cm = np.asarray(cm, dtype=np.float64)
    out = []
    for i in range(cm.shape[0]):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        denom = 2 * tp + fp + fn
        out.append(float(2 * tp / denom) if denom > 0 else float("nan"))
    return out


def macro_f1(cm, classes=None):
    f = f1_from_cm(cm)
    if classes is None:
        classes = [i for i in range(len(f)) if not np.isnan(f[i])]
    vals = [f[i] for i in classes if not np.isnan(f[i])]
    return float(np.mean(vals)) if vals else float("nan")


def iou_from_cm(cm, cls=1):
    cm = np.asarray(cm, dtype=np.float64)
    tp = cm[cls, cls]
    fp = cm[:, cls].sum() - tp
    fn = cm[cls, :].sum() - tp
    denom = tp + fp + fn
    return float(tp / denom) if denom > 0 else float("nan")


def auroc(y, score):
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    # 处理并列：同分取平均秩
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    avg = sums / cnt
    ranks = avg[inv]
    n_pos = int((y == 1).sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def cohen_kappa(a, b, labels=(0, 1)):
    a = np.asarray(a, dtype=np.int64).reshape(-1)
    b = np.asarray(b, dtype=np.int64).reshape(-1)
    lab = list(labels)
    idx = {v: i for i, v in enumerate(lab)}
    ok = np.array([(x in idx) and (y in idx) for x, y in zip(a, b)], dtype=bool)
    if ok.sum() == 0:
        return float("nan"), int(ok.sum())
    ai = np.array([idx[x] for x in a[ok]])
    bi = np.array([idx[y] for y in b[ok]])
    n = len(ai)
    po = float((ai == bi).mean())
    pe = 0.0
    for i in range(len(lab)):
        pe += float((ai == i).mean()) * float((bi == i).mean())
    k = (po - pe) / (1.0 - pe) if pe < 1.0 else float("nan")
    return float(k), int(n)


def _block_sums(values, groups):
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    g = np.asarray(groups)
    uniq, inv = np.unique(g, return_inverse=True)
    sums = np.bincount(inv, weights=v, minlength=len(uniq))
    cnts = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    return uniq, sums, cnts


def boot_mean_ci(values, groups, n_boot=None, seed=None, ci=None):
    """序列块 bootstrap：按整块（序列）有放回重采样，返回点估计与百分位 CI。"""
    n_boot = int(BOOT["n"] if n_boot is None else n_boot)
    seed = int(BOOT["seed"] if seed is None else seed)
    ci = BOOT["ci"] if ci is None else ci
    raw = np.asarray(values, dtype=np.float64).reshape(-1)
    mask = np.isfinite(raw)
    v = raw[mask]
    if len(v) == 0:
        return {"point": None, "lo": None, "hi": None, "sd": None, "n_boot": n_boot, "n_blocks": 0}
    if groups is None:
        g = np.zeros(len(v), dtype=np.int64)
    else:
        g = np.asarray(groups).reshape(-1)
        if len(g) != len(raw):
            raise ValueError("values 与 groups 长度不一致: %d vs %d" % (len(raw), len(g)))
        g = g[mask]
    uniq, sums, cnts = _block_sums(v, g)
    if len(uniq) < 2:
        return {"point": float(v.mean()), "lo": None, "hi": None, "sd": None,
                "n_boot": 0, "n_blocks": int(len(uniq))}
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    means = sums[pick].sum(1) / np.maximum(cnts[pick].sum(1), 1e-12)
    return {"point": float(v.mean()),
            "lo": float(np.percentile(means, ci[0])),
            "hi": float(np.percentile(means, ci[1])),
            "sd": float(np.std(means, ddof=int(BOOT["ddof"]))),
            "n_boot": int(n_boot), "n_blocks": int(len(uniq))}


def boot_metric_ci(cm_by_block, metric_fn, n_boot=None, seed=None, ci=None):
    """对"每块一个混淆矩阵"做块 bootstrap，指标由 metric_fn(累加后的 cm) 给出。"""
    n_boot = int(BOOT["n"] if n_boot is None else n_boot)
    seed = int(BOOT["seed"] if seed is None else seed)
    ci = BOOT["ci"] if ci is None else ci
    cms = [np.asarray(c, dtype=np.float64) for c in cm_by_block]
    if len(cms) < 2:
        pt = metric_fn(np.sum(cms, axis=0)) if cms else float("nan")
        return {"point": float(pt), "lo": None, "hi": None, "sd": None,
                "n_boot": 0, "n_blocks": len(cms)}
    stack = np.stack(cms, axis=0)
    point = float(metric_fn(stack.sum(0)))
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(cms), size=(n_boot, len(cms)))
    stats = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        stats[b] = metric_fn(stack[pick[b]].sum(0))
    ok = np.isfinite(stats)
    if ok.sum() == 0:
        return {"point": point, "lo": None, "hi": None, "sd": None,
                "n_boot": int(ok.sum()), "n_blocks": len(cms)}
    stats = stats[ok]
    return {"point": point,
            "lo": float(np.percentile(stats, ci[0])),
            "hi": float(np.percentile(stats, ci[1])),
            "sd": float(np.std(stats, ddof=int(BOOT["ddof"]))),
            "n_boot": int(ok.sum()), "n_blocks": int(len(cms))}


def boot_paired_metric_delta(cm_a_by_block, cm_b_by_block, metric_fn, n_boot=None, seed=None, ci=None):
    """配对块 bootstrap：同一批块同时重采样 A/B，返回 delta=A-B 的 CI。"""
    n_boot = int(BOOT["n"] if n_boot is None else n_boot)
    seed = int(BOOT["seed"] if seed is None else seed)
    ci = BOOT["ci"] if ci is None else ci
    a = np.stack([np.asarray(c, dtype=np.float64) for c in cm_a_by_block], axis=0)
    b = np.stack([np.asarray(c, dtype=np.float64) for c in cm_b_by_block], axis=0)
    if a.shape != b.shape:
        raise ValueError("配对 bootstrap 需要相同块数")
    point = float(metric_fn(a.sum(0)) - metric_fn(b.sum(0)))
    n = a.shape[0]
    if n < 2:
        return {"point": point, "lo": None, "hi": None, "sd": None, "n_boot": 0, "n_blocks": n}
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, n, size=(n_boot, n))
    stats = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        stats[i] = metric_fn(a[pick[i]].sum(0)) - metric_fn(b[pick[i]].sum(0))
    ok = np.isfinite(stats)
    stats = stats[ok]
    if len(stats) == 0:
        return {"point": point, "lo": None, "hi": None, "sd": None, "n_boot": 0, "n_blocks": n,
                "p_one_sided": None}
    return {"point": point,
            "lo": float(np.percentile(stats, ci[0])),
            "hi": float(np.percentile(stats, ci[1])),
            "sd": float(np.std(stats, ddof=int(BOOT["ddof"]))),
            "n_boot": int(len(stats)), "n_blocks": int(n),
            "p_one_sided": float((stats <= 0.0).mean())}


def boot_paired_mean_delta(values_a, values_b, groups, n_boot=None, seed=None):
    """配对均值差（如逐帧 ΔMAE ΔRPE）的块 bootstrap。

    统一对差值 d=a-b 做有限值过滤后一次性生成 bootstrap 分布，CI 与两侧 p 来自同一批样本：
      - p_le_zero = P(d<=0)：d 越小越好时（如 RPE/MAE 的 model-baseline）用作改善证据；
      - p_ge_zero = P(d>=0)：d 越大越好时用作改善证据。
    所有返回路径都补齐 p_le_zero / p_ge_zero / p_one_sided 三个键，避免调用方 KeyError。
    """
    n_boot = int(BOOT["n"] if n_boot is None else n_boot)
    seed = int(BOOT["seed"] if seed is None else seed)
    ci = BOOT["ci"]
    a = np.asarray(values_a, dtype=np.float64).reshape(-1)
    b = np.asarray(values_b, dtype=np.float64).reshape(-1)
    d = a - b
    finite = np.isfinite(d)
    v = d[finite]
    g_all = np.zeros(len(d), dtype=np.int64) if groups is None else np.asarray(groups).reshape(-1)
    g = g_all[finite]
    empty = {"point": None, "lo": None, "hi": None, "sd": None,
             "n_boot": 0, "n_blocks": 0,
             "p_le_zero": None, "p_ge_zero": None, "p_one_sided": None}
    if len(v) == 0:
        return empty
    point = float(v.mean())
    uniq, sums, cnts = _block_sums(v, g)
    n_blocks = int(len(uniq))
    if n_blocks < 2:
        out = dict(empty)
        out.update({"point": point, "n_blocks": n_blocks})
        return out
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, n_blocks, size=(n_boot, n_blocks))
    means = sums[pick].sum(1) / np.maximum(cnts[pick].sum(1), 1e-12)
    p_le = float((means <= 0.0).mean())
    p_ge = float((means >= 0.0).mean())
    return {"point": point,
            "lo": float(np.percentile(means, ci[0])),
            "hi": float(np.percentile(means, ci[1])),
            "sd": float(np.std(means, ddof=int(BOOT["ddof"]))),
            "n_boot": int(n_boot), "n_blocks": n_blocks,
            "p_le_zero": p_le, "p_ge_zero": p_ge, "p_one_sided": p_le}


def holm(pvals, alpha=None):
    """Holm 逐步校正，返回 (adjusted_p, reject_mask)。"""
    alpha = float(CFG["d27"]["gates"]["holm_alpha"] if alpha is None else alpha)
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    adj = np.ones(m, dtype=np.float64)
    order = np.argsort(p)
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * p[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    return adj.tolist(), [bool(a <= alpha) for a in adj]


def nanify(x):
    """给 %f 格式化用：None -> nan（不要用 `x or nan`，那会把合法的 0.0 变成 nan）。"""
    return float("nan") if x is None else float(x)


def average_precision(y, score):
    """AP（平均精度）：按分数降序的 step 积分（与 sklearn 的 AP 定义一致，不做插值）。"""
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    P = int((y == 1).sum())
    if P == 0 or len(y) == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / P
    drec = np.diff(np.concatenate([[0.0], rec]))
    return float((prec * drec).sum())


def recall_at_fpr(y, score, fpr=0.10):
    """等 FPR 召回：取使阴性假阳率 <= fpr 的最高阈值。"""
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    npos = int((y == 1).sum())
    nneg = int((y == 0).sum())
    if npos == 0 or nneg == 0:
        return float("nan"), None
    thr = np.quantile(s[y == 0], 1.0 - fpr)
    pred = s >= thr
    return float((pred & (y == 1)).sum() / npos), float(thr)


def fmt(x, nd=4):
    if x is None:
        return "NA"
    try:
        v = float(x)
    except Exception:
        return str(x)
    if not np.isfinite(v):
        return "NA"
    return ("%." + str(nd) + "f") % v


def mean_pm_sd(values):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=np.float64)
    if len(v) == 0:
        return {"mean": None, "sd": None, "n": 0}
    return {"mean": float(v.mean()),
            "sd": float(v.std(ddof=int(BOOT["ddof"]))) if len(v) > 1 else None,
            "n": int(len(v))}


# --------------------------------------------------------------------------- #
# 冻结 V2b（仅方向二十七/二十九需要；调用前不会 import torch）
# --------------------------------------------------------------------------- #
def _v4_dir():
    """定位冻结 V2b 的适配层目录：同级 → 实验根的 03_code（2）/03_code → 环境变量。"""
    env = os.environ.get("V4_DIR")
    if env and os.path.isdir(env):
        return os.path.abspath(env)
    cands = [os.path.join(os.path.dirname(HERE), "salsa_v4_beam"),
             os.path.join(exp_root(), "03_code（2）", "salsa_v4_beam"),
             os.path.join(exp_root(), "03_code", "salsa_v4_beam")]
    for c in cands:
        if os.path.isdir(c):
            return os.path.abspath(c)
    raise RuntimeError("找不到 salsa_v4_beam（冻结 V2b 适配层）；可用环境变量 V4_DIR 指定")


def load_v2b(dev):
    """复用 salsa_v4_beam/adapter 的严格加载（权重 SHA/键数/参数量三重校验）。"""
    v4 = _v4_dir()
    if not os.path.isdir(v4):
        raise RuntimeError("找不到 %s（需要其中的冻结 V2b 适配层）" % v4)
    added = v4 not in sys.path
    if added:
        sys.path.insert(0, v4)
    try:
        import adapter as A
    finally:
        if added:
            try:
                sys.path.remove(v4)
            except ValueError:
                pass
    cfg = A.load_config(os.path.join(v4, "config.json"))
    model, sha = A.load_model(exp_root(), cfg, dev)
    return model, sha, cfg, A


def forward_frame(model, x, dev):
    import torch
    t = torch.as_tensor(x, dtype=torch.float32, device=dev).unsqueeze(0)
    with torch.no_grad():
        logits, _ = model(t)
    return logits.detach().float().cpu().numpy()[0]


def model_input(rv):
    """与冻结 V2b 训练口径一致的两通道输入（range, intensity）。"""
    return np.stack([rv["range"], rv["intensity"]]).astype(np.float32)


def stage_banner(name, extra=None):
    log("=" * 70)
    log(name)
    if extra:
        for k, v in extra.items():
            log("  %s: %s" % (k, v))
    log("=" * 70)
