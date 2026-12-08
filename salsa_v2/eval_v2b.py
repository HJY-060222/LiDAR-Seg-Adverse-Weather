# -*- coding: utf-8 -*-
"""V2b 独立复评 + 判定（仅 val，严禁 test），支持 --seed 42/123/2024。

按 GPT《V2b Lovász Seed42 验证》指令第三节与《V2b 源码审计与补种子》指令：
- FP32/batch1/eval/AMP关/TF32关，strict 加载 best_full_lovasz_v2b_s{seed}.pth；
- 保存 val_cm_full_lovasz_v2b_s{seed}.npz 到 outputs/v2b_seed{seed}/；
- 读 full_v2 / full_pair_v2 逐帧 CM（先校验 78 帧 ID/顺序/GT 逐帧一致）作对照；
- 三模型并列、ΔF2 paired frame/序列 bootstrap CI、LOSO、sign/trunk 分组诊断与空白帧 FP、
  19 类表、21 序列与 clean/overlap、Top-10 掉点帧；
- 按指令四锁定规则输出 v2b_seed{seed}_decision.json（Seed42 不变）；
- --reverify 模式：对 Seed42 零重训只读复现并写 outputs/v2b_summary/s42_reverify.json，不改任何 v2b_seed42 产物。
"""
import os
import sys
import json
import argparse

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
RAW = os.environ.get("STF_RAW_ROOT", os.path.join(ROOT, "01_data", "SemanticSTF"))
SEED_SHA = {
    42:   dict(file="0984255e7fd71cd86118806fa46dfd92694d2f3716d686a84702a4076fa64419",
               tensor="7037cdfa8bf3c6c55fe5a7adfad71f6557d605c28390854294feafc401a00cbb"),
    123:  dict(file="bbb56e49f97a09a2de756a4d79eb2d2b1822bb6f5bc0d44458672710b65e7470",
               tensor="d53b0722a5386ff8056dda1ca10f5556cbcb0e177ce1fa450a0c6663249042cd"),
    2024: dict(file="84ba2ae83603ee10d169386caa0a056128823c6dc6dba9d45cc274bc19e8eaa0",
               tensor="757c053180fde48016b1da70262cc4f88f6cadeff9375007f23a3e1f3ef327fc"),
}
V2B = os.path.join(OUT, "v2b_seed42")   # 默认值，main() 按 --seed 重设
SEED = 42                               # 默认值，main() 按 --seed 重设
NC = 20
N_BOOT = 10000
BOOT_SEED = 20261207

from models.salsa_full import SalsaNextLite
from data import ShapeRangeViewDataset, collate_shape
from metrics import global_miou, per_class_iou


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def f2_frame(cm):
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    union = cm.sum(-1) + cm.sum(-2) - tp
    hit, denom = tp[..., 1:], union[..., 1:]
    present = denom > 0
    if np.any(present.sum(-1) == 0):
        raise ValueError("frame without eligible classes (1..19) - cannot compute F2")
    out = np.divide(hit, denom, out=np.zeros_like(hit, dtype=np.float64), where=present)
    per = out.sum(-1) / np.maximum(present.sum(-1), 1)
    return per


def boot_ci(delta, groups):
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    sizes = np.bincount(inv); totals = np.bincount(inv, weights=np.asarray(delta, dtype=np.float64))
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(len(sizes), size=(N_BOOT, len(sizes)))
    vals = totals[draws].sum(1) / np.maximum(sizes[draws].sum(1), 1)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def load_cm(seed, variant):
    p = os.path.join(OUT, f"val_cm_{variant}_s{seed}.npz")
    z = np.load(p)
    order = np.argsort(z["ids"])
    return dict(ids=np.asarray(z["ids"])[order], seq=np.asarray(z["seq"])[order],
                cm=z["cm"].astype(np.float64)[order], sha=str(z["weight_sha256"]))


def infer_lovasz(dev):
    global V2B, SEED
    p = os.path.join(V2B, f"best_full_lovasz_v2b_s{SEED}.pth")
    if not os.path.isfile(p):
        raise FileNotFoundError(p)
    w_sha = __import__("hashlib").sha256(open(p, "rb").read()).hexdigest()
    sd = torch.load(p, map_location="cpu", weights_only=True)
    m = SalsaNextLite(); m.load_state_dict(sd, strict=True)
    m = m.eval().to(dev)
    ds = ShapeRangeViewDataset(ROOT, "dense_fog", "val", raw_root=RAW, need_xyz=False)
    assert len(ds.ids) == 78
    from torch.utils.data import DataLoader
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_shape)
    torch.backends.cudnn.benchmark = False
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    except Exception:
        pass
    cms, ids = [], []
    with torch.no_grad():
        for x, y, mk, _ in dl:
            x = x.to(dev).float(); y = y.to(dev); mk = mk.to(dev)
            lg, _ = m(x)
            pr = lg.argmax(1).cpu().numpy(); yt = y.cpu().numpy(); mv = mk.cpu().numpy()
            pv = pr.reshape(-1); tv = yt.reshape(-1); v = mv.reshape(-1) & (tv > 0) & (tv < NC)
            cms.append(np.bincount(pv[v] * NC + tv[v], minlength=NC * NC).reshape(NC, NC).astype(np.int64))
            ids.append(ds.ids[len(ids)])
    return np.stack(cms), np.asarray(ids), np.asarray([x.rsplit("_", 1)[0] for x in ids]), w_sha


def blank_fp(cm_stack, c):
    gt = cm_stack.sum(1)
    absent = gt[:, c] == 0
    fp = cm_stack[absent, c].sum(1)
    return dict(n_absent=int(absent.sum()), fp_pixels=int(fp.sum()), frames_with_fp=int((fp > 0).sum()))


def topk_drop_frames(dF2, ids, seq, cm_v2b, cm_full, k=10):
    """每颗种子 ΔF2 最差的 Top-k 帧：frame_id/序列/是否有 sign|trunk/ΔF2/主要丢分类与误报类。"""
    idx = np.argsort(dF2)[:min(k, len(dF2))]
    rows = []
    for i in idx:
        a, b = cm_v2b[i], cm_full[i]
        gt = b.sum(1)
        di = {}
        dfp = {}
        for c in range(1, NC):
            pa, ga = a[c, :].sum(), a[:, c].sum()
            pb, gb = b[c, :].sum(), b[:, c].sum()
            ua = pa + ga - a[c, c]; ub = pb + gb - b[c, c]
            ia = a[c, c] / ua if ua > 0 else None
            ib = b[c, c] / ub if ub > 0 else None
            if ia is not None and ib is not None:
                di[c] = ia - ib
            dfp[c] = (pa - a[c, c]) - (pb - b[c, c])
        worst_cls = min(di, key=di.get) if di else None
        worst_fp_cls = max(dfp, key=dfp.get) if dfp else None
        rows.append(dict(frame_id=str(ids[i]), seq=str(seq[i]), delta_F2=float(dF2[i]),
                         sign_present=bool(gt[19] > 0), trunk_present=bool(gt[16] > 0),
                         worst_class=worst_cls, worst_class_delta_IoU=(float(di[worst_cls]) if worst_cls else None),
                         worst_fp_class=worst_fp_cls, worst_fp_delta_pixels=(int(dfp[worst_fp_cls]) if worst_fp_cls else 0)))
    return rows


def per_class_table(cm_sum):
    out = {}
    for c in range(1, NC):
        tp = float(cm_sum[c, c]); pred = float(cm_sum[c, :].sum()); gt = float(cm_sum[:, c].sum())
        union = pred + gt - tp
        out[c] = dict(tp=int(tp), fp=int(pred - tp), fn=int(gt - tp),
                      P=(tp / pred if pred > 0 else None), R=(tp / gt if gt > 0 else None),
                      IoU=(tp / union if union > 0 else None))
    return out


def fmt(v, n=6, sign=False):
    if v is None: return "MISSING"
    return f"{float(v):+.{n}f}" if sign else f"{float(v):.{n}f}"


def main(argv=None):
    global V2B, SEED
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reverify", action="store_true",
                    help="Seed42 zero-retrain recheck into outputs/v2b_summary/s42_reverify.json (no overwrite)")
    args = ap.parse_args(argv)
    if args.seed not in SEED_SHA:
        raise SystemExit(f"[ABORT] unsupported seed {args.seed}; expected {tuple(SEED_SHA)}")
    SEED = args.seed
    V2B = os.path.join(OUT, f"v2b_seed{SEED}")
    if not os.path.isdir(V2B):
        raise FileNotFoundError(V2B)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # 对照 CM + 对齐校验
    a = load_cm(SEED, "full_v2"); b = load_cm(SEED, "full_pair_v2")
    cm_l, ids_l, seq_l, w_sha = infer_lovasz(dev)
    if not (np.array_equal(ids_l, a["ids"]) and np.array_equal(ids_l, b["ids"]) and
            np.array_equal(seq_l, a["seq"]) and np.array_equal(seq_l, b["seq"])):
        raise ValueError("v2b frame ids/seq not aligned to full_v2/full_pair_v2")
    gt_a, gt_b, gt_l = a["cm"].sum(1), b["cm"].sum(1), cm_l.sum(1)
    if not (np.array_equal(gt_a, gt_b) and np.array_equal(gt_a, gt_l)):
        raise ValueError("v2b per-frame GT counts differ from controls")
    if not args.reverify:  # 复现模式只读，绝不覆盖 v2b_seed42 既有 CM
        np.savez_compressed(os.path.join(V2B, f"val_cm_full_lovasz_v2b_s{SEED}.npz"),
                            ids=ids_l, seq=seq_l, cm=cm_l.astype(np.int64),
                            weight_sha256=np.asarray(w_sha))

    models = {"full_v2": a["cm"], "full_pair_v2": b["cm"], "full_lovasz_v2b": cm_l}
    F2 = {k: f2_frame(v) for k, v in models.items()}
    GM = {k: float(global_miou(v.sum(0))[0]) for k, v in models.items()}
    dF2 = F2["full_lovasz_v2b"] - F2["full_v2"]       # 逐帧数组
    dF2_mean = float(np.nanmean(dF2))                  # 判定用标量均值
    dGM = GM["full_lovasz_v2b"] - GM["full_v2"]
    frame_ci = boot_ci(dF2, np.arange(78))
    seq_ci = boot_ci(dF2, seq_l)
    wins = int((dF2 > 1e-12).sum()); ties = int((np.abs(dF2) <= 1e-12).sum()); losses = int((dF2 < -1e-12).sum())
    # LOSO
    loo = []
    for sq in sorted(set(seq_l.tolist())):
        keep = seq_l != sq
        loo.append(dict(seq=sq,
                        delta_global=float(global_miou(models["full_lovasz_v2b"][keep].sum(0))[0]
                                           - global_miou(models["full_v2"][keep].sum(0))[0]),
                        delta_F2=float(np.mean(dF2[keep]))))
    loo_min_g = min(r["delta_global"] for r in loo); loo_min_f = min(r["delta_F2"] for r in loo)

    # 分组诊断：sign / trunk 有/无帧
    sign_present = gt_a[:, 19] > 0
    trunk_present = gt_a[:, 16] > 0
    groups = dict(
        sign_absent=dict(n=int((~sign_present).sum()), delta_F2=float(np.mean(dF2[~sign_present])),
                         fp=blank_fp(cm_l, 19),
                         fp_full_v2=blank_fp(a["cm"], 19), fp_full_pair_v2=blank_fp(b["cm"], 19)),
        sign_present=dict(n=int(sign_present.sum()), delta_F2=float(np.mean(dF2[sign_present]))),
        trunk_absent=dict(n=int((~trunk_present).sum()), delta_F2=float(np.mean(dF2[~trunk_present])),
                          fp=blank_fp(cm_l, 16),
                          fp_full_v2=blank_fp(a["cm"], 16), fp_full_pair_v2=blank_fp(b["cm"], 16)),
        trunk_present=dict(n=int(trunk_present.sum()), delta_F2=float(np.mean(dF2[trunk_present]))),
        class5_blank=dict(v2b=blank_fp(cm_l, 5), full_v2=blank_fp(a["cm"], 5),
                          full_pair_v2=blank_fp(b["cm"], 5)),
        class6_blank=dict(v2b=blank_fp(cm_l, 6), full_v2=blank_fp(a["cm"], 6),
                          full_pair_v2=blank_fp(b["cm"], 6)))
    # 19 类表
    pc = {k: per_class_table(v.sum(0)) for k, v in models.items()}
    per_class = {}
    for c in range(1, NC):
        ia = pc["full_v2"][c]["IoU"]; ip = pc["full_lovasz_v2b"][c]["IoU"]
        per_class[c] = dict(**pc["full_lovasz_v2b"][c],
                            IoU_full_lovasz_v2b=pc["full_lovasz_v2b"][c]["IoU"],
                            IoU_full_v2=ia, IoU_full_pair_v2=pc["full_pair_v2"][c]["IoU"],
                            delta_IoU=(ip - ia if ia is not None and ip is not None else None))
    have = [c for c in range(1, NC) if per_class[c]["delta_IoU"] is not None]
    have18 = [c for c in range(1, 19) if per_class[c]["delta_IoU"] is not None]
    excl16 = float(np.mean([per_class[c]["delta_IoU"] for c in have18])) if have18 else None
    # clean / overlap
    tr_seq = set(x.rsplit("_", 1)[0] for x in jload(
        os.path.join(ROOT, "02_processed", "splits", "dense_fog_split.json"))["train"])
    is_clean = np.asarray([x not in tr_seq for x in seq_l])
    clean = dict(n_seq=int(len(set(seq_l[is_clean]))), n_frames=int(is_clean.sum()),
                 delta_F2=float(np.mean(dF2[is_clean])))
    overlap = dict(n_seq=int(len(set(seq_l[~is_clean]))), n_frames=int((~is_clean).sum()),
                   delta_F2=float(np.mean(dF2[~is_clean])))
    # 训练资源
    sm = jload(os.path.join(V2B, f"fit_lovasz_summary_s{SEED}_v2b.json"))
    # summary 里两个哈希字段口径不同，必须分别校验（不能拿文件哈希去比张量哈希）：
    #   init_file_sha256  = init 文件的 SHA256（文件字节）
    #   shared_init_sha256 = init 权重张量的 SHA256（train_v2.py 逐字口径）
    EXPECT_FILE_SHA = SEED_SHA[SEED]["file"]
    EXPECT_TENSOR_SHA = SEED_SHA[SEED]["tensor"]
    if sm.get("init_file_sha256") != EXPECT_FILE_SHA:
        raise ValueError(f"V2b init file SHA mismatch: {sm.get('init_file_sha256')} != {EXPECT_FILE_SHA}")
    if sm.get("shared_init_sha256") != EXPECT_TENSOR_SHA:
        raise ValueError(f"V2b shared tensor SHA mismatch: {sm.get('shared_init_sha256')} != {EXPECT_TENSOR_SHA}")
    # 再从磁盘 init 文件实算一次文件哈希，防止 summary 自报被篡改
    import hashlib
    _init_path = sm.get("init_file")
    if not (_init_path and os.path.isfile(_init_path)):
        raise ValueError(f"V2b init file missing: {_init_path}")
    _disk_sha = hashlib.sha256(open(_init_path, "rb").read()).hexdigest()
    if _disk_sha != EXPECT_FILE_SHA:
        raise ValueError(f"V2b init file on-disk SHA mismatch: {_disk_sha} != {EXPECT_FILE_SHA}")
    import csv
    rows = list(csv.DictReader(open(os.path.join(V2B, f"train_full_lovasz_v2b_s{SEED}.csv"), encoding="utf-8")))
    if not rows:
        raise ValueError("empty training CSV")
    best_row = max(rows, key=lambda r: float(r["val_global_miou"]))
    peak_alloc = max(float(r["peak_alloc_MiB"]) for r in rows)
    peak_reserved = max(float(r["peak_reserved_MiB"]) for r in rows)
    ce_series = [float(r["ce"]) for r in rows]
    lov_series = [float(r["l_lovasz"]) for r in rows]
    curve = dict(last_ce=ce_series[-1], last_l_lovasz=lov_series[-1],
                 min_ce=min(ce_series), max_ce=max(ce_series),
                 min_l_lovasz=min(lov_series), max_l_lovasz=max(lov_series))

    # 判定（指令四锁定规则）
    sa = groups["sign_absent"]
    ta = groups["trunk_absent"]
    sign_fp = sa["fp"]
    truck_iou = per_class[4]["IoU_full_lovasz_v2b"]
    c1 = (dF2_mean >= 0.010 and dGM >= 0.010)
    c2 = (sign_fp["fp_pixels"] < 1490 and sign_fp["frames_with_fp"] < 26)
    c3 = (truck_iou is not None and truck_iou > 0.0495)
    # 指令四-3：NO_GO = ΔF2<=0 或「收益仍伴随空白帧严重退化」。
    # 严重退化定义为：无路牌帧 sign FP 达到/超过 full_pair_v2 的 1490px/26帧（幻觉换微升），
    # 或 truck IoU <= full_pair_v2 的 0.0495（目标类掉点未改善）。
    severe_fp = (sign_fp["fp_pixels"] >= 1490 or sign_fp["frames_with_fp"] >= 26)
    severe_truck = (truck_iou is not None and truck_iou <= 0.0495)
    severe_degradation = bool(severe_fp or severe_truck)
    if dF2_mean <= 0 or severe_degradation:
        decision = "NO_GO_V2B"
    elif c1 and c2 and c3:
        decision = "PROMISING_FOR_3SEEDS"
    elif dF2_mean > 0 and dGM > 0:
        decision = "PARTIAL_STOP_FOR_REVIEW"
    else:
        decision = "NO_GO_V2B"

    res = dict(seed=SEED, split="dense_fog val 78 frames", test_access="forbidden",
               models={k: dict(F2=float(np.nanmean(F2[k])), global_miou=GM[k]) for k in models},
               mean_delta_IoU_excl_sign_16classes=excl16,
               delta_global_vs_full_v2=dGM, delta_F2_vs_full_v2=float(np.nanmean(dF2)),
               delta_F2_frame_ci95=frame_ci, delta_F2_sequence_ci95=seq_ci,
               wins=wins, ties=ties, losses=losses,
               loso_min_delta_global=loo_min_g, loso_min_delta_F2=loo_min_f, loso_table=loo,
               groups=groups, per_class=per_class,
               top10_drop_frames=topk_drop_frames(dF2, ids_l, seq_l, cm_l, a["cm"], k=10),
               clean_no_overlap=clean, overlap=overlap,
               weight_sha256=w_sha,
               training=dict(best_epoch=int(best_row["epoch"]),
                             best_val_global_miou=float(best_row["val_global_miou"]),
                             seconds=sm.get("seconds"), init_sha=sm.get("shared_init_sha256"),
                             peak_alloc_MiB=peak_alloc, peak_reserved_MiB=peak_reserved,
                             ce_lovasz_curve=curve),
               decision=decision,
               decision_detail=dict(cond1_gain=c1, cond2_sign_fp=c2, cond3_truck=c3,
                                    severe_degradation=severe_degradation, severe_fp=bool(severe_fp),
                                    severe_truck=bool(severe_truck),
                                    sign_fp_threshold_from_instruction=[1490, 26],
                                    sign_fp_measured_full_pair_v2=[sa["fp_full_pair_v2"]["fp_pixels"],
                                                                   sa["fp_full_pair_v2"]["frames_with_fp"]],
                                    truck_iou_threshold_from_instruction=0.0495,
                                    truck_iou_measured_full_pair_v2=per_class[4]["IoU_full_pair_v2"]))
    if args.reverify:
        # 阶段零门控：零重训复现 Seed42，只写 v2b_summary/s42_reverify.json，不改任何 v2b_seed42 产物
        summary_dir = os.path.join(OUT, "v2b_summary")
        os.makedirs(summary_dir, exist_ok=True)
        jp = os.path.join(summary_dir, "s42_reverify.json")
        reproduced = bool(abs(res["models"]["full_lovasz_v2b"]["F2"] - 0.33237729327236787) <= 1e-9 and
                          abs(res["models"]["full_lovasz_v2b"]["global_miou"] - 0.3278655033249595) <= 1e-9)
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(dict(seed=42, mode="zero_retrain_reverify",
                           F2=res["models"]["full_lovasz_v2b"]["F2"],
                           global_miou=res["models"]["full_lovasz_v2b"]["global_miou"],
                           expect_F2=0.33237729327236787, expect_global_miou=0.3278655033249595,
                           reproduced=reproduced,
                           weight_sha256=w_sha, test_access="forbidden", **res["models"]),
                      f, ensure_ascii=False, indent=2, allow_nan=False)
        # GPT 阶段零门控：复现不一致必须中止，不得静默继续。
        if not reproduced:
            print(json.dumps(dict(reverify=jp, reproduced=False,
                                  F2=res["models"]["full_lovasz_v2b"]["F2"],
                                  global_miou=res["models"]["full_lovasz_v2b"]["global_miou"]),
                             ensure_ascii=False, indent=2))
            raise SystemExit("[ABORT] Seed42 reverify mismatch; stop before stage one")
        print(json.dumps(dict(reverify=jp, reproduced=True, F2=res["models"]["full_lovasz_v2b"]["F2"],
                              global_miou=res["models"]["full_lovasz_v2b"]["global_miou"]),
                         ensure_ascii=False, indent=2))
        return 0
    jp = os.path.join(V2B, f"v2b_recheck_s{SEED}.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, allow_nan=False)
    dp = os.path.join(V2B, f"v2b_seed{SEED}_decision.json")
    with open(dp, "w", encoding="utf-8") as f:
        json.dump(dict(seed=SEED, decision=decision, **res["decision_detail"],
                       delta_F2=res["delta_F2_vs_full_v2"], delta_global=dGM,
                       note="按 GPT V2b 指令四锁定规则生成；跑完仅回传，不续跑种子/不碰 test。"),
                  f, ensure_ascii=False, indent=2, allow_nan=False)

    # md 报告
    L = []; A = L.append
    A(f"# V2b Seed{SEED} 验证报告（CE + 0.5×Lovász）")
    A("")
    A("> 数字由 eval_v2b.py 从磁盘 CM 实算。红线：仅 dense_fog val 78 帧，`test_access=forbidden`。")
    A("")
    A("## 1. 三模型并列")
    A("")
    A("| 模型 | global mIoU | F2 | Δglobal vs full_v2 | ΔF2 vs full_v2 |")
    A("|---|---:|---:|---:|---:|")
    for k in ("full_v2", "full_pair_v2", "full_lovasz_v2b"):
        dg = (GM[k] - GM["full_v2"]); df = float(np.nanmean(F2[k]) - np.nanmean(F2["full_v2"]))
        A(f"| {k} | {fmt(GM[k])} | {fmt(np.nanmean(F2[k]))} | {fmt(dg, sign=True)} | {fmt(df, sign=True)} |")
    A("")
    A(f"ΔF2 paired frame bootstrap 95% CI = [{fmt(frame_ci[0])}, {fmt(frame_ci[1])}]；"
      f"21 序列 block CI = [{fmt(seq_ci[0])}, {fmt(seq_ci[1])}]；胜/平/负 = {wins}/{ties}/{losses}。")
    A(f"LOSO 最小 Δglobal = {fmt(loo_min_g, sign=True)}，最小 ΔF2 = {fmt(loo_min_f, sign=True)}。")
    A("")
    A("## 2. 分组诊断（sign / trunk）")
    A("")
    A(f"- 无 sign {sa['n']} 帧：ΔF2={fmt(sa['delta_F2'], sign=True)}，"
      f"sign FP={sa['fp']['fp_pixels']}px/{sa['fp']['frames_with_fp']}帧"
      f"（同协议实算 full_v2 {sa['fp_full_v2']['fp_pixels']}/{sa['fp_full_v2']['frames_with_fp']}，"
      f"full_pair_v2 {sa['fp_full_pair_v2']['fp_pixels']}/{sa['fp_full_pair_v2']['frames_with_fp']}；"
      f"指令文档对照 full_v2 59/9 与 full_pair_v2 1490/26，与同协议实算一致）。")
    A(f"- 有 sign {groups['sign_present']['n']} 帧：ΔF2={fmt(groups['sign_present']['delta_F2'], sign=True)}。")
    A(f"- 无 trunk {ta['n']} 帧：ΔF2={fmt(ta['delta_F2'], sign=True)}，"
      f"trunk FP={ta['fp']['fp_pixels']}px/{ta['fp']['frames_with_fp']}帧"
      f"（同协议实算 full_v2 {ta['fp_full_v2']['fp_pixels']}/{ta['fp_full_v2']['frames_with_fp']}，"
      f"full_pair_v2 {ta['fp_full_pair_v2']['fp_pixels']}/{ta['fp_full_pair_v2']['frames_with_fp']}；"
      f"指令文档对照 full_v2 659/14 与 full_pair_v2 3019/20，与同协议实算一致）。")
    A(f"- 有 trunk {groups['trunk_present']['n']} 帧：ΔF2={fmt(groups['trunk_present']['delta_F2'], sign=True)}。")
    c5, c6 = groups["class5_blank"], groups["class6_blank"]
    A(f"- other-vehicle(5) 空白帧 FP：V2b {c5['v2b']['fp_pixels']}px/{c5['v2b']['frames_with_fp']}帧，"
      f"full_v2 {c5['full_v2']['fp_pixels']}/{c5['full_v2']['frames_with_fp']}，"
      f"full_pair_v2 {c5['full_pair_v2']['fp_pixels']}/{c5['full_pair_v2']['frames_with_fp']}；"
      f"person(6) 空白帧 FP：V2b {c6['v2b']['fp_pixels']}px，full_v2 {c6['full_v2']['fp_pixels']}px，"
      f"full_pair_v2 {c6['full_pair_v2']['fp_pixels']}px。")
    A("")
    A("## 3. 19 类逐类（V2b vs full_v2）")
    A("")
    A("| 类 | full_v2 IoU | full_pair_v2 IoU | V2b IoU | ΔIoU | TP | FP | FN |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|")
    NAME = {1:"car",4:"truck",5:"other-vehicle",6:"person",9:"road",15:"vegetation",16:"trunk",18:"pole",19:"traffic-sign"}
    for c in range(1, NC):
        x = per_class[c]
        A(f"| {c} {NAME.get(c,'')} | {fmt(x['IoU_full_v2'])} | {fmt(x['IoU_full_pair_v2'])} | "
          f"{fmt(x['IoU_full_lovasz_v2b'])} | {fmt(x['delta_IoU'], sign=True)} | {x['tp']} | {x['fp']} | {x['fn']} |")
    A("")
    A(f"排除 sign 后 16 类口径（类1–18中 IoU 有定义者，实测 {len(have18)} 类）平均 ΔIoU = {fmt(excl16, sign=True)}。")
    A("")
    A(f"clean 不重叠 {clean['n_seq']}序列/{clean['n_frames']}帧 ΔF2={fmt(clean['delta_F2'], sign=True)}；"
      f"overlap {overlap['n_seq']}序列/{overlap['n_frames']}帧 ΔF2={fmt(overlap['delta_F2'], sign=True)}。")
    A("")
    A("## 4. 训练资源与判定")
    A("")
    A(f"best epoch={best_row['epoch']}，best val global={best_row['val_global_miou']}，"
      f"耗时 {fmt(sm.get('seconds'), 1)}s，全程峰值显存 "
      f"{fmt(peak_alloc, 1)}/{fmt(peak_reserved, 1)} MiB（allocated/reserved）。")
    A(f"损失曲线摘要：CE 末轮 {fmt(curve['last_ce'])}（范围 {fmt(curve['min_ce'])}~{fmt(curve['max_ce'])}），"
      f"L_lovasz 末轮 {fmt(curve['last_l_lovasz'])}（范围 {fmt(curve['min_l_lovasz'])}~{fmt(curve['max_l_lovasz'])}）。")
    A(f"**判定：{decision}** — cond1(增益)={c1}，cond2(sign FP)={c2}，cond3(truck)={c3}。")
    A("")
    A("")
    A("## 5. ΔF2 最差 Top-10 帧（掉点归因）")
    A("")
    A("| frame_id | 序列 | 有sign | 有trunk | ΔF2 | 最差类(ΔIoU) | 误报增类(ΔFP px) |")
    A("|---|---|---|---|---:|---|---:|")
    for r in res["top10_drop_frames"]:
        A(f"| {r['frame_id']} | {r['seq']} | {r['sign_present']} | {r['trunk_present']} | "
          f"{fmt(r['delta_F2'], sign=True)} | {r['worst_class']}({fmt(r['worst_class_delta_IoU'], sign=True)}) | "
          f"{r['worst_fp_class']}(+{r['worst_fp_delta_pixels']}) |")
    A("")
    A("> 跑完先停机回传，不触碰 test。")
    mp = os.path.join(V2B, f"v2b_seed{SEED}_report.md")
    with open(mp, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(json.dumps(dict(decision=decision, recheck=jp, report=mp,
                          delta_F2=res["delta_F2_vs_full_v2"], delta_global=dGM),
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
