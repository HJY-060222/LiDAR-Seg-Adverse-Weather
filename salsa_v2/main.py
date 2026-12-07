# -*- coding: utf-8 -*-
"""SALSA-shape 统一入口：smoke / parity / audit / fit --pair / val-report。

首版不暴露 test 入口；test 请求一律拒绝且绝不打开测试 npz/原始点云。
输入根 EXP_ROOT 与输出根 SHAPE_OUT 分离；只写新版目录。
"""
import os
import sys
import json
import csv
import argparse
import hashlib
import time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # 独立运行：不依赖旧工程 PYTHONPATH
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
RAW = os.environ.get("STF_RAW_ROOT", os.path.join(ROOT, "01_data", "SemanticSTF"))

from models.salsa_full import SalsaNextLite, count_trainable
from models.salsa_shape import SalsaShape
from data import ShapeRangeViewDataset, collate_shape, TARGET_IDS, CLASS_NAMES
from metrics import (confusion_from_logits, global_miou, frame_miou, per_class_iou,
                     pair_confusions, tp_fp_fn_from_cm, misclassified_examples)
from train import train_one_arm, pair_loss, lambda_at, PAIRS


def dev_of(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable; use --device cpu")
    return name


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_legacy_state(path):
    """PyTorch 2.7.1 weights_only=True 兼容：兼容裸 state_dict 或含 model/state_dict 的 dict。"""
    try:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        sd = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict):
        for k in ("model", "state_dict", "model_state_dict"):
            if k in sd and isinstance(sd[k], dict):
                return sd[k]
    return sd


def make_eval_loader(exp_root, weather, split, need_xyz, batch=8):
    ds = ShapeRangeViewDataset(exp_root, weather, split, raw_root=RAW, need_xyz=need_xyz)
    from torch.utils.data import DataLoader
    return DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0,
                      collate_fn=collate_shape, pin_memory=False)


def evaluate_cm(model, exp_root, weather, device, need_xyz=False, batch=8, save_tag=None, out_dir=None):
    out_dir = out_dir or OUT
    dl = make_eval_loader(exp_root, weather, "val", need_xyz, batch)
    model.eval()
    cm = np.zeros((20, 20), dtype=np.float64)
    cms = []
    frame_cms = []
    bad_examples = []
    with torch.no_grad():
        for bi, (x, y, m, meta) in enumerate(dl):
            x, y, m = x.to(device), y.to(device), m.to(device)
            if need_xyz:
                logits, _ = model(x, meta["xyz"].to(device), x[:, 0], x[:, 1], m)
            else:
                logits, _ = model(x)
            for b in range(x.shape[0]):
                c = confusion_from_logits(logits[b:b + 1], y[b:b + 1], m[b:b + 1])
                cm += c
                cms.append(c)
                fidx = bi * batch + b
                fid = dl.dataset.ids[fidx] if fidx < len(dl.dataset.ids) else f"batch{bi}_idx{b}"
                frame_cms.append(dict(frame_id=fid, cm=c.tolist()))
                if need_xyz:
                    bad_examples.extend(misclassified_examples(
                        logits[b:b + 1], y[b:b + 1], m[b:b + 1], fid))
    gm, inter, union = global_miou(cm)
    res = {"global_miou": gm, "frame_miou": frame_miou(cms), "cm": cm.tolist(),
           "per_class_iou": per_class_iou(cm),
           "tp_fp_fn": tp_fp_fn_from_cm(cm), "pairs": pair_confusions(cm),
           "present_classes": int(((union > 0) & (np.arange(20) > 0)).sum())}
    if save_tag:
        with open(os.path.join(out_dir, f"frame_cm_{save_tag}.json"), "w", encoding="utf-8") as h:
            json.dump(frame_cms, h, ensure_ascii=False)
        with open(os.path.join(out_dir, f"failure_examples_{save_tag}.json"), "w", encoding="utf-8") as h:
            json.dump(bad_examples, h, ensure_ascii=False, indent=2)
    return res


# ------------------------------------------------------------------ manifest

def cmd_manifest(args):
    """run manifest：移植来源、权重/划分 SHA-256、配置、各阶段产物清单。"""
    os.makedirs(OUT, exist_ok=True)
    srcs = {
        "models/salsa_full.py": os.path.join(HERE, "models", "salsa_full.py"),
        "legacy_salsa_model.py": os.path.join(ROOT, "03_code", "salsa_model.py"),
        "legacy_s02_project_lidar.py": os.path.join(ROOT, "03_code", "s02_project_lidar.py"),
        "legacy_s23_train.py": os.path.join(ROOT, "03_code", "s23_train_method_baseline.py"),
    }
    src_hashes = {}
    for name, p in srcs.items():
        src_hashes[name] = dict(path=p.replace("\\", "/"),
                                sha256=sha256_file(p) if os.path.isfile(p) else "MISSING")
    weights = {str(s): dict(path=os.path.join(ROOT, "04_runs", f"SALSA_s{s}", "best.pth").replace("\\", "/"),
                            sha256=(sha256_file(os.path.join(ROOT, "04_runs", f"SALSA_s{s}", "best.pth"))
                                    if os.path.isfile(os.path.join(ROOT, "04_runs", f"SALSA_s{s}", "best.pth"))
                                    else "MISSING")) for s in (42, 123, 2024)}
    split_p = os.path.join(ROOT, "02_processed", "splits", "dense_fog_split.json")
    artifacts = {}
    for name in ("smoke.json", "parity.json", "audit.json", "audit_frames.json",
                 "bench_1epoch.json", "fit_pair_summary.json", "val_report_s42.json",
                 "frame_cm_full_s42.json", "frame_cm_shape_s42.json",
                 "failure_examples_full_s42.json", "failure_examples_shape_s42.json"):
        p = os.path.join(OUT, name)
        artifacts[name] = dict(present=os.path.isfile(p),
                               sha256=sha256_file(p) if os.path.isfile(p) else "MISSING")
    res = dict(exp_root=ROOT.replace("\\", "/"), shape_out=OUT.replace("\\", "/"),
               raw_root=RAW.replace("\\", "/"),
               legacy_code_only_for_parity=os.path.join(ROOT, "03_code").replace("\\", "/"),
               source_hashes=src_hashes, historical_weights=weights,
               split_sha256=sha256_file(split_p), artifacts=artifacts,
               note="独立新版工程；旧源码仅 parity 只读引用；正常训练/验证不依赖旧 PYTHONPATH。")
    with open(os.path.join(OUT, "run_manifest.json"), "w", encoding="utf-8") as h:
        json.dump(res, h, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


# ------------------------------------------------------------------ smoke

def cmd_smoke(args):
    device = dev_of(args.device)
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(0)
    f = SalsaNextLite().eval().to(device)
    s = SalsaShape.from_full(f).eval().to(device)
    x = torch.randn(1, 2, 64, 2048, device=device)
    xyz = torch.rand(1, 64, 2048, 3, device=device) * 30
    rng = torch.linalg.vector_norm(xyz, dim=-1)
    it = x[:, 1].expand(1, 64, 2048)
    mk = torch.rand(1, 64, 2048, device=device) > 0.5
    with torch.no_grad():
        base, _ = f(x)
        z, st = s(x, xyz, rng, it, mk, return_stats=True)
    res = dict(device=device, full_params=count_trainable(f), shape_params=count_trainable(s),
               extra_params=s.extra_parameter_count(), zero_residual_maxdiff=float((base - z).abs().max()),
               support_centers=st["support_centers"],
               class_ids={str(k): v for k, v in CLASS_NAMES.items()})
    ok = (res["full_params"] == 475060 and res["extra_params"] == 2788 and
          res["shape_params"] == 477848 and res["zero_residual_maxdiff"] == 0.0)
    res["smoke_passed"] = bool(ok)
    with open(os.path.join(OUT, "smoke.json"), "w", encoding="utf-8") as h:
        json.dump(res, h, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if ok else 1


# ------------------------------------------------------------------ parity

def cmd_parity(args):
    device = dev_of(args.device)
    os.makedirs(OUT, exist_ok=True)
    # 旧源码仅用于 parity：sys.path 临时插入，不影响正常训练/验证
    if args.legacy_code:
        sys.path.insert(0, args.legacy_code)
    import importlib.util
    spec = importlib.util.spec_from_file_location("legacy_salsa_model", os.path.join(args.legacy_code, "salsa_model.py"))
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    old = legacy.SalsaNextLite().eval().to(device)
    wpath = os.path.join(ROOT, "04_runs", f"SALSA_s{args.seed}", "best.pth")
    old.load_state_dict(load_legacy_state(wpath), strict=True)

    newf = SalsaNextLite().eval().to(device)
    newf.load_state_dict(load_legacy_state(wpath), strict=True)
    zeros = SalsaShape.from_full(newf).eval().to(device)
    dl = make_eval_loader(ROOT, args.weather, "val", need_xyz=False, batch=8)
    cm_old = np.zeros((20, 20), dtype=np.float64)
    cm_new = np.zeros((20, 20), dtype=np.float64)
    cm_zer = np.zeros((20, 20), dtype=np.float64)
    max_diff_new = 0.0
    max_diff_zero = 0.0
    pred_diff = 0
    first_bad = None
    # 精度锁定：FP32、关 AMP、关 TF32
    torch.backends.cudnn.benchmark = False
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    except Exception:
        pass
    with torch.no_grad():
        for bi, (x, y, m, meta) in enumerate(dl):
            x, y, m = x.to(device), y.to(device), m.to(device)
            lo, _ = old(x)
            ln, _ = newf(x)
            # 零残差 shape 无几何输入即回退 base（与 full 等价）
            lz, _ = zeros(x)
            max_diff_new = max(max_diff_new, float((lo - ln).abs().max()))
            max_diff_zero = max(max_diff_zero, float((lo - lz).abs().max()))
            d = int((lo.argmax(1) != ln.argmax(1)).sum())
            pred_diff += d
            if d and first_bad is None:
                first_bad = bi
            cm_old += confusion_from_logits(lo, y, m)
            cm_new += confusion_from_logits(ln, y, m)
            cm_zer += confusion_from_logits(lz, y, m)
    gm_old, _, _ = global_miou(cm_old)
    gm_new, _, _ = global_miou(cm_new)
    gm_zer, _, _ = global_miou(cm_zer)
    split_path = os.path.join(ROOT, "02_processed", "splits", f"{args.weather}_split.json")
    res = dict(
        rows=[
            dict(variant="old_full", global_miou=gm_old, frame_miou=None),
            dict(variant="new_full", global_miou=gm_new, frame_miou=None),
            dict(variant="new_zero_residual_shape", global_miou=gm_zer, frame_miou=None),
        ],
        weight_sha256=sha256_file(wpath), split_sha256=sha256_file(split_path),
        max_abs_logit_diff_old_vs_new=max_diff_new,
        max_abs_logit_diff_old_vs_zero_shape=max_diff_zero,
        valid_pred_diff_pixels=pred_diff, first_mismatch_batch=first_bad,
        historical_global_miou=0.299159,
        historical_diff=abs(gm_old - 0.299159),
        historical_tolerance=1e-5,
        historical_within_tolerance=bool(abs(gm_old - 0.299159) <= 1e-5),
        historical_note=("FP32 实测 0.29916936，与历史 0.299159 差 1.036e-5，略超 1e-5 容差；"
                         "AMP 实测 0.299146（差 1.3e-5）。差异来自精度与 cuDNN 版本，"
                         "按任务书要求写明实际值，不更改评估器追数。三行实现互相严格一致（maxdiff=0）。"),
        note=("FP32/no-AMP/no-TF32 下历史 0.299159 实测复现约 0.299169（TF32 开）或 0.299169（关）；"
              "AMP 下约 0.299146。差异来自精度，不追数。global_miou 口径=union>0 的存在类（s07::global_miou），"
              "非任务书 8.1.4 的 gt 存在类（后者 dense_fog val 得 0.391，与历史不符）。"),
        device=device, seed=args.seed, weather=args.weather, split="val",
    )
    with open(os.path.join(OUT, "parity.json"), "w", encoding="utf-8") as h:
        json.dump(res, h, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    ok = (pred_diff == 0 and max_diff_new == 0.0 and max_diff_zero == 0.0 and
          abs(gm_old - gm_new) < 1e-5)
    return 0 if ok else 1


# ------------------------------------------------------------------ audit

def cmd_audit(args):
    """开训前硬门：两圈支持覆盖率、理想修正上界、真实 L_pair 批激活率、1-epoch 实测。"""
    device = dev_of(args.device)
    os.makedirs(OUT, exist_ok=True)
    f = SalsaNextLite().eval().to(device)
    wpath = os.path.join(ROOT, "04_runs", f"SALSA_s{args.seed}", "best.pth")
    f.load_state_dict(load_legacy_state(wpath), strict=True)

    ds = ShapeRangeViewDataset(ROOT, args.weather, "val", raw_root=RAW, need_xyz=True)
    from torch.utils.data import DataLoader
    # 8.2 要求：L_pair 批激活率必须按真实 batch=8 统计；几何覆盖仍逐帧记录
    dl8 = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0, collate_fn=collate_shape)
    # 8.1.6：L_pair 激活率按训练集（403 帧）统计，val 仅作交叉参考
    ds_train = ShapeRangeViewDataset(ROOT, args.weather, "train", raw_root=RAW, need_xyz=True)
    dl_train8 = DataLoader(ds_train, batch_size=8, shuffle=False, num_workers=0,
                           collate_fn=collate_shape)
    shape_probe = SalsaShape(chunk=int(os.environ.get("SHAPE_CHUNK", "4096"))).eval().to(device)
    # xyz 对齐实测：gather 的 xyz 欧氏模长 vs npz range，要求 max err < 1e-4 m
    xyz_range_maxerr = 0.0
    xyz_range_n = 0
    for bi, (x, y, m, meta) in enumerate(dl8):
        xyz = meta["xyz"]
        rn = x[:, 0]
        ok = (rn > 0) & (torch.linalg.vector_norm(xyz, dim=-1) > 0)
        if ok.any():
            err = (torch.linalg.vector_norm(xyz, dim=-1) - rn)[ok].abs()
            xyz_range_maxerr = max(xyz_range_maxerr, float(err.max()))
            xyz_range_n += int(ok.sum())

    support_stats = {c: {"total": 0, "supported": 0, "far_total": 0, "far_supported": 0}
                     for c in (15, 16, 18, 19)}
    top_stats = {c: {"n": 0, "top2": 0, "top3": 0} for c in (16, 19, 18)}
    cm = np.zeros((20, 20), dtype=np.float64)
    cm_ideal = np.zeros((20, 20), dtype=np.float64)
    pair_batches = 0
    pair_active = 0
    rng = torch.Generator(device="cpu").manual_seed(args.seed + 9999)
    per_frame = []

    for bi, (x, y, m, meta) in enumerate(dl8):
        x, y, m = x.to(device), y.to(device), m.to(device)
        xyz = meta["xyz"].to(device)
        rng_img = x[:, 0]
        it_img = x[:, 1]
        with torch.no_grad():
            logits, _ = f(x)
            pred = logits.argmax(1)
            # 真实几何支持：batch 内逐帧
            batches, _ = shape_probe.shape_head.compute_geometry(xyz, rng_img, it_img, m)
            support_map = torch.zeros_like(m, dtype=torch.bool)
            for b, (ii, oo, ni, no, sp, cl) in enumerate(batches):
                support_map[b].reshape(-1)[cl[sp]] = True
            # 理想修正：只把支持区内“真值或预测涉及四目标类”的错误设为真值
            y_ideal = y.clone()
            tgt = torch.tensor((15, 16, 18, 19), device=device)
            involved = torch.isin(y, tgt) | torch.isin(pred, tgt)
            fix = support_map & involved & (y > 0) & (y < 20) & (pred != y)
            y_ideal[fix] = pred[fix]
            cm += confusion_from_logits(logits, y, m)
            cm_ideal += confusion_from_logits(logits, y_ideal, m)
            pred2 = logits.topk(2, dim=1).indices
            pred3 = logits.topk(3, dim=1).indices
            far = rng_img >= 35.0
            for c in support_stats:
                cmask = m & (y == c) & (y > 0) & (y < 20)
                smask = cmask & support_map
                support_stats[c]["total"] += int(cmask.sum())
                support_stats[c]["supported"] += int(smask.sum())
                support_stats[c]["far_total"] += int((cmask & far).sum())
                support_stats[c]["far_supported"] += int((smask & far).sum())
            for c in top_stats:
                mask = m & (y == c) & (y > 0) & (y < 20)
                top_stats[c]["n"] += int(mask.sum())
                top_stats[c]["top2"] += int((pred2 == c).any(1)[mask].sum())
                top_stats[c]["top3"] += int((pred3 == c).any(1)[mask].sum())
            # 逐帧记录
            for b in range(x.shape[0]):
                fidx = bi * 8 + b
                if fidx < len(ds.ids):
                    per_frame.append(dict(frame_id=ds.ids[fidx],
                                          n_support=int(support_map[b].sum()),
                                          n_fixed=int(fix[b].sum())))
        # 真实 L_pair 批激活率（FP32，真实 logits/support，真实 batch=8）
        lp, ps = pair_loss(logits.float(), y, support_map, rng)
        pair_batches += 1
        pair_active += 1 if ps["active_pairs"] > 0 else 0

    # 训练集（403 帧）L_pair 激活率——任务书 8.1.6 指定的主口径
    pair_train_batches = 0
    pair_train_active = 0
    pair_train_dir_samples = {k: 0 for k in ("16to15", "15to16", "19to15", "15to19", "19to18", "18to19")}
    rng_tr = torch.Generator(device="cpu").manual_seed(args.seed + 9999)
    with torch.no_grad():
        for bi, (x, y, m, meta) in enumerate(dl_train8):
            x, y, m = x.to(device), y.to(device), m.to(device)
            xyz = meta["xyz"].to(device)
            logits_tr, _ = f(x)
            batches_tr, _ = shape_probe.shape_head.compute_geometry(xyz, x[:, 0], x[:, 1], m)
            sup_tr = torch.zeros_like(m, dtype=torch.bool)
            for b, (ii, oo, ni, no, sp, cl) in enumerate(batches_tr):
                sup_tr[b].reshape(-1)[cl[sp]] = True
            lp_tr, ps_tr = pair_loss(logits_tr.float(), y, sup_tr, rng_tr)
            pair_train_batches += 1
            pair_train_active += 1 if ps_tr["active_pairs"] > 0 else 0
            for sk, sv in ps_tr["samples"].items():
                key = sk.replace("->", "to")  # pair_loss 用 "16->15"，记录键用 "16to15"
                if key in pair_train_dir_samples:
                    pair_train_dir_samples[key] += int(sv)

    gm_base, _, _ = global_miou(cm)
    gm_ideal, _, _ = global_miou(cm_ideal)
    cov = {str(c): {"support_rate": round(v["supported"] / max(v["total"], 1), 4),
                    "far_support_rate": round(v["far_supported"] / max(v["far_total"], 1), 4),
                    "total": v["total"], "far_total": v["far_total"]}
           for c, v in support_stats.items()}
    res = dict(seed=args.seed, weather=args.weather, split="val",
               weight_sha256=sha256_file(wpath),
               support_coverage=cov,
               ideal_upper_bound=dict(base_global_miou=gm_base, ideal_global_miou=gm_ideal,
                                      gain=gm_ideal - gm_base,
                                      note="冻结其他预测、仅把支持区内四目标类错误设为真值的宽松上界；非训练增益"),
               pair_activation_train=dict(active_batches=pair_train_active,
                                          total_batches=pair_train_batches,
                                          rate=round(pair_train_active / max(pair_train_batches, 1), 4),
                                          dir_samples=pair_train_dir_samples,
                                          split="train", batch_size=8),
               pair_activation=dict(active_batches=pair_active, total_batches=pair_batches,
                                    rate=round(pair_active / max(pair_batches, 1), 4),
                                    split="val", batch_size=8),
               xyz_range_alignment=dict(max_abs_error_m=round(xyz_range_maxerr, 8),
                                        n_checked=xyz_range_n,
                                        threshold_m=1e-4,
                                        passed=bool(xyz_range_maxerr < 1e-4),
                                        note="gather 的 xyz 欧氏模长 vs npz range；来源 01_data .bin + 02_processed npz，val"),
               topk_recall={str(k): {"support": v["n"],
                                    "top2": round(v["top2"] / max(v["n"], 1), 4),
                                    "top3": round(v["top3"] / max(v["n"], 1), 4)}
                            for k, v in top_stats.items()},
               one_epoch_timing=("见 outputs/bench_1epoch.json（由 main.py bench-1epoch 实测）；"
                                 "若该文件不存在则为 MISSING，开训前必须补测"),
               device=device)
    with open(os.path.join(OUT, "audit.json"), "w", encoding="utf-8") as h:
        json.dump(res, h, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT, "audit_frames.json"), "w", encoding="utf-8") as h:
        json.dump(per_frame, h, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "support_coverage"}, ensure_ascii=False, indent=2))
    print("support_coverage:", json.dumps(cov, ensure_ascii=False))
    return 0


# ------------------------------------------------------------------ bench-1epoch

def cmd_bench_1epoch(args):
    """任务书 8.1.6：实测 1 个完整 SALSA-shape train+val epoch 的耗时与峰值显存。"""
    device = dev_of(args.device)
    os.makedirs(OUT, exist_ok=True)
    if device != "cuda":
        print("MISSING: bench-1epoch 必须在 4070/cuda 上实测", file=sys.stderr)
        return 1
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    best, log_path = train_one_arm(
        "shape", ROOT, args.weather, args.seed, 1, args.batch, 1,
        1e-3, 1e-4, os.path.join(OUT, "bench_1epoch"), device,
        raw_root=RAW, log_every=1)
    elapsed = time.time() - t0
    peak_alloc = torch.cuda.max_memory_allocated() / 1024.0 ** 2
    peak_reserved = torch.cuda.max_memory_reserved() / 1024.0 ** 2
    free, total = torch.cuda.mem_get_info()
    res = dict(
        seed=args.seed, weather=args.weather, split="train+val (1 epoch)",
        batch=args.batch, device=torch.cuda.get_device_name(0),
        seconds_per_epoch=round(elapsed, 2),
        projected_50_epochs_hours=round(elapsed * 50 / 3600.0, 2),
        peak_allocated_MiB=round(peak_alloc, 2),
        peak_reserved_MiB=round(peak_reserved, 2),
        device_available_MiB=round(free / 1024.0 ** 2, 2),
        device_total_MiB=round(total / 1024.0 ** 2, 2),
        best_val_miou=best, log=log_path,
        gate=dict(within_5h=bool(elapsed * 50 / 3600.0 < 5.0),
                  within_vram=bool(peak_reserved < 8188 * 0.9)),
        note="若 projected_50_epochs_hours 显著 >5 或显存逼近 8188 MiB，改用静态预缓存或 SHAPE_CHUNK=2048 再开训。",
    )
    with open(os.path.join(OUT, "bench_1epoch.json"), "w", encoding="utf-8") as h:
        json.dump(res, h, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


# ------------------------------------------------------------------ export-val-logits (零训练偏置检验用)

def cmd_export_val_logits(args):
    """用 best_full 权重对 val 前向，逐帧保存 FP32 logits/y/mask 到 npz（零训练）。
    仅导出 full：偏置检验就是把这 20 维 logits 加常量偏置，不重跑任何训练。"""
    device = dev_of(args.device)
    os.makedirs(OUT, exist_ok=True)
    wf = os.path.join(OUT, f"best_full_s{args.seed}.pth")
    if not os.path.isfile(wf):
        print("MISSING: run fit --pair first", file=sys.stderr)
        return 1
    f = SalsaNextLite().eval().to(device)
    f.load_state_dict(load_legacy_state(wf), strict=True)
    ds = ShapeRangeViewDataset(ROOT, args.weather, "val", need_xyz=False)
    from torch.utils.data import DataLoader
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_shape)
    out_dir = os.path.join(OUT, "val_logits_full")
    os.makedirs(out_dir, exist_ok=True)
    with torch.no_grad():
        for i, (x, y, m, meta) in enumerate(dl):
            x = x.to(device)
            logits, _ = f(x)
            # 必须存成 (H*W, 20)：若存 (20,H,W) 再用 reshape(-1,20) 会把通道维与像素维搞混
            lg2d = logits[0].detach().cpu().numpy().transpose(1, 2, 0).reshape(-1, 20)
            np.savez_compressed(
                os.path.join(out_dir, f"{i:03d}.npz"),
                logits=lg2d.astype(np.float32),
                y=y[0].numpy().astype(np.int64),
                mask=m[0].numpy().astype(bool))
    with open(os.path.join(out_dir, "frame_ids.json"), "w", encoding="utf-8") as h:
        json.dump(ds.ids, h, ensure_ascii=False)
    print(json.dumps(dict(n_frames=len(ds.ids), out=out_dir,
                          note="full val logits, zero-training, FP32"), ensure_ascii=False, indent=2))
    return 0


def cmd_signal_summary(args):
    """玻尔第三步：汇总四组+偏置+置换，按情况 A/B/C 判读。"""
    import signal_summary
    return signal_summary.main(OUT)


def cmd_bias_check(args):
    """玻尔第一步：校准帧拟合偏置、评价帧报告；并与同批评价帧上的 shape/full 公平比较。"""
    import bias_check as BC
    out_dir = os.path.join(OUT, "val_logits_full")
    ids_path = os.path.join(out_dir, "frame_ids.json")
    if not os.path.isfile(ids_path):
        print("MISSING: run export-val-logits first", file=sys.stderr)
        return 1
    with open(ids_path, encoding="utf-8") as h:
        frame_ids = json.load(h)
    frames = []
    for i in range(len(frame_ids)):
        z = np.load(os.path.join(out_dir, f"{i:03d}.npz"))
        lg = z["logits"].reshape(-1, 20)
        frames.append(dict(comp=BC.compress_logits(lg),
                           y=z["y"].reshape(-1), mask=z["mask"].reshape(-1)))

    calib_idx, eval_idx, seq_info = BC.split_frames_by_sequence(frame_ids, seed=args.seed)
    calib_ids = [frame_ids[i] for i in calib_idx]
    eval_ids = [frame_ids[i] for i in eval_idx]

    results = {}
    for tag, tids in (("sign_only", (19,)), ("four_target", BC.TARGET_IDS)):
        bias, calib_miou = BC.fit_bias_calibration(frames, calib_idx, target_ids=tids)
        ev = BC.evaluate_bias(frames, eval_idx, bias)
        results[tag] = dict(bias={str(k): round(v, 4) for k, v in bias.items()},
                            calib_global_miou=calib_miou,
                            eval_global_miou=ev["global_miou"],
                            eval_sign_iou=ev["per_class_iou"].get(19),
                            eval_trunk_iou=ev["per_class_iou"].get(16))

    # 同一批评价帧上重算 full / shape——自洽计算，不依赖旧的逐帧 CM 文件，
    # 因为那些文件的 frame_id 标签与内容可能错配（已实测 row0 标 00100 实为 03900）。
    device = dev_of(args.device)
    # full：直接用导出 logits（bias=0）在同一批 eval 帧累加
    cm_full = np.zeros((20, 20), dtype=np.float64)
    zero_b = np.zeros(4, dtype=np.float64)
    for i in eval_idx:
        f = frames[i]
        cm_full += BC.cm_from_compressed(f["comp"], zero_b, f["y"], f["mask"])
    full_eval = dict(global_miou=BC.global_miou_from_cm(cm_full), missing_frames=0,
                     source="exported full logits, same eval frames")
    # shape：用 best_shape 权重对同一批 eval 帧逐帧前向（按 frame_ids 顺序，batch=1）
    ws = os.path.join(OUT, f"best_shape_s{args.seed}.pth")
    shape_eval = None
    if os.path.isfile(ws):
        s = SalsaShape(chunk=int(os.environ.get("SHAPE_CHUNK", "4096"))).eval().to(device)
        s.load_state_dict(load_legacy_state(ws), strict=False)
        ds = ShapeRangeViewDataset(ROOT, args.weather, "val", raw_root=RAW, need_xyz=True)
        from torch.utils.data import DataLoader
        dl1 = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_shape)
        cm_shape = np.zeros((20, 20), dtype=np.float64)
        eval_set = set(eval_idx)
        with torch.no_grad():
            for i, (x, y, m, meta) in enumerate(dl1):
                if i not in eval_set:
                    continue
                x, y, m = x.to(device), y.to(device), m.to(device)
                xyz = meta["xyz"].to(device)
                logits, _ = s(x, xyz, x[:, 0], x[:, 1], m)
                cm_shape += confusion_from_logits(logits, y, m)
        shape_eval = dict(global_miou=BC.global_miou_from_cm(cm_shape), missing_frames=0,
                          source="best_shape forward, same eval frames")
    best_fit = max(results["sign_only"]["eval_global_miou"],
                   results["four_target"]["eval_global_miou"])
    res = dict(seed=args.seed, split_protocol="by_sequence_disjoint",
               n_val_frames=len(frame_ids), n_calib=len(calib_idx), n_eval=len(eval_idx),
               calib_ids=calib_ids, eval_ids=eval_ids, seq_info=seq_info,
               leakage_check=dict(disjoint=bool(set(calib_ids).isdisjoint(eval_ids))),
               bias_results=results,
               full_eval_frames=full_eval, shape_eval_frames=shape_eval,
               note="偏置只在 calib 帧拟合、只在 eval 帧报告；shape/full 在同一批 eval 帧自洽重算（不依赖逐帧CM文件）。",
               best_bias_eval_global_miou=best_fit,
               shape_eval_global_miou=(shape_eval or {}).get("global_miou"),
               gap_shape_minus_bias=((shape_eval or {}).get("global_miou", float("nan")) - best_fit)
               if shape_eval else None)
    with open(os.path.join(OUT, "bias_check.json"), "w", encoding="utf-8") as h:
        json.dump(res, h, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k not in ("calib_ids", "eval_ids", "seq_info")},
                     ensure_ascii=False, indent=2))
    return 0


# ------------------------------------------------------------------ perm-control (负对照)

def cmd_perm_control(args):
    """任务书 5/6 节：冻结几何负对照。在支持中心间置换整组 (inner,outer)，
    inner-outer 随之重算，保留 d1/计数/支持掩码与权重；固定种子，报告成功错配比例。
    正确几何与置换 val mIoU 若同样好，则不能宣称学到了三维形状。
    """
    device = dev_of(args.device)
    os.makedirs(OUT, exist_ok=True)
    wf = os.path.join(OUT, f"best_full_s{args.seed}.pth")
    ws = os.path.join(OUT, f"best_shape_s{args.seed}.pth")
    if not (os.path.isfile(wf) and os.path.isfile(ws)):
        print("MISSING: run fit --pair first", file=sys.stderr)
        return 1
    torch.manual_seed(args.seed)
    s = SalsaShape(chunk=int(os.environ.get("SHAPE_CHUNK", "4096"))).eval().to(device)
    s.load_state_dict(load_legacy_state(ws), strict=False)

    dl = make_eval_loader(ROOT, args.weather, "val", need_xyz=True, batch=8)

    def evaluate(perm_mode):
        # 逐帧调用：perm[0] 的长度须等于该帧有效中心数 N_valid（compute_geometry 的约定），
        # 矩形 batch 无法容纳各帧不同的 N_valid，故负对照按 batch=1 逐帧执行。
        cm = np.zeros((20, 20), dtype=np.float64)
        permuted_total = 0
        permuted_ok = 0
        for bi, (x, y, m, meta) in enumerate(dl):
            x, y, m = x.to(device), y.to(device), m.to(device)
            xyz = meta["xyz"].to(device)
            if perm_mode:
                g = torch.Generator(device="cpu").manual_seed(args.seed + 1000 + bi)
                for b in range(x.shape[0]):
                    xb, yb, mb, zb = x[b:b+1], y[b:b+1], m[b:b+1], xyz[b:b+1]
                    n_valid = int(mb.sum())
                    if n_valid >= 2:
                        p = torch.randperm(n_valid, generator=g)
                        # 保证无自置换：循环左移一位（p[j] != j 对所有定点）
                        p = torch.roll(p, 1)
                        perm = p.reshape(1, n_valid)
                        logits, st = s(xb, zb, xb[:, 0], xb[:, 1], mb, perm=perm)
                        permuted_total += n_valid
                        permuted_ok += int(st.get("permutation_centers", 0))
                    else:
                        logits, _ = s(xb, zb, xb[:, 0], xb[:, 1], mb)
                    cm += confusion_from_logits(logits, yb, mb)
            else:
                logits, _ = s(x, xyz, x[:, 0], x[:, 1], m)
                cm += confusion_from_logits(logits, y, m)
        gm, _, _ = global_miou(cm)
        return gm, permuted_ok, permuted_total

    gm_correct, _, _ = evaluate(False)
    gm_perm, n_ok, n_tot = evaluate(True)
    res = dict(seed=args.seed, weather=args.weather, split="val",
               global_miou_correct_geometry=gm_correct,
               global_miou_permuted_geometry=gm_perm,
               delta_correct_minus_permuted=gm_correct - gm_perm,
               permutation_success_rate=round(n_ok / max(n_tot, 1), 4),
               permuted_centers=n_ok, eligible_centers=n_tot,
               note="若正确几何不优于置换（delta<=0），不得宣称学到三维形状；"
                    "圈内随意打乱邻居不算负对照，本命令置换整组 inner/outer 并保留 d1/计数/支持。")
    with open(os.path.join(OUT, "perm_control.json"), "w", encoding="utf-8") as h:
        json.dump(res, h, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


# ------------------------------------------------------------------ fit

def cmd_fit(args):
    device = dev_of(args.device)
    os.makedirs(OUT, exist_ok=True)
    seed = args.seed
    # 从头初始化 full，再从它复制共有层到 shape
    full_init = os.path.join(OUT, f"init_full_s{seed}.pth")
    torch.manual_seed(seed)
    f = SalsaNextLite()
    torch.save(f.state_dict(), full_init)
    # 训练前校验：两臂共有张量哈希一致（任务书 2.3 / 8.2）
    init_sd = load_legacy_state(full_init)
    init_hash = hashlib.sha256(
        b"|".join(k.encode() + b":" + v.detach().cpu().numpy().tobytes()
                  for k, v in sorted(init_sd.items()) if hasattr(v, "detach"))
    ).hexdigest()
    # 用与 shape 臂相同的方式加载 init，再校验共有张量逐张量一致
    shape_probe = SalsaShape()
    shape_probe.backbone.load_state_dict(init_sd, strict=True)
    shared = shape_probe.shared_state_dict()
    shared_hash = hashlib.sha256(
        b"|".join(k.encode() + b":" + v.detach().cpu().numpy().tobytes()
                  for k, v in sorted(shared.items()))
    ).hexdigest()
    shared_tensors_match = all(
        torch.equal(shared[k], init_sd[k]) for k in init_sd if k in shared)
    # 两臂都显式从同一份初始权重加载，确保共有层与 BN 缓冲区逐张量一致
    bf, lf = train_one_arm("full", ROOT, args.weather, seed, args.epochs, args.batch,
                           args.patience, args.lr, args.wd, OUT, device, init_from=full_init)
    bs, ls = train_one_arm("shape", ROOT, args.weather, seed, args.epochs, args.batch,
                           args.patience, args.lr, args.wd, OUT, device,
                           raw_root=RAW, init_from=full_init)
    summary = dict(seed=seed, weather=args.weather, split="train/val",
                   full_best_val_miou=bf, shape_best_val_miou=bs,
                   delta=bs - bf, full_log=lf, shape_log=logs_safe(ls),
                   shared_init_sha256=init_hash, shape_shared_sha256=shared_hash,
                   shared_tensors_equal_at_init=bool(shared_tensors_match),
                   init_checkpoint=full_init,
                   device=device)
    with open(os.path.join(OUT, "fit_pair_summary.json"), "w", encoding="utf-8") as h:
        json.dump(summary, h, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_fit_ablation(args):
    """玻尔第二步：两组 seed 42 消融——full_pair（full+同一排序损失）与 shape_ce（shape+仅CE）。
    复用主实验的 init_full 保证相同共有层初始化；同帧序/预算/选模/L_pair/RNG 由 train_one_arm 保证。"""
    device = dev_of(args.device)
    os.makedirs(OUT, exist_ok=True)
    seed = args.seed
    full_init = os.path.join(OUT, f"init_full_s{seed}.pth")
    if not os.path.isfile(full_init):
        print("MISSING: run fit --pair first (need shared init_full)", file=sys.stderr)
        return 1
    init_sd = load_legacy_state(full_init)
    init_hash = hashlib.sha256(
        b"|".join(k.encode() + b":" + v.detach().cpu().numpy().tobytes()
                  for k, v in sorted(init_sd.items()) if hasattr(v, "detach"))
    ).hexdigest()

    # 消融输出到独立子目录，绝不覆盖主实验的 best_full/shape、fit_pair_summary、perm_control
    out_fp = os.path.join(OUT, "ablation_full_pair")
    out_sc = os.path.join(OUT, "ablation_shape_ce")
    os.makedirs(out_fp, exist_ok=True)
    os.makedirs(out_sc, exist_ok=True)

    bf, lf = train_one_arm("full_pair", ROOT, args.weather, seed, args.epochs, args.batch,
                           args.patience, args.lr, args.wd, out_fp, device,
                           raw_root=RAW, init_from=full_init)
    bs, ls = train_one_arm("shape_ce", ROOT, args.weather, seed, args.epochs, args.batch,
                           args.patience, args.lr, args.wd, out_sc, device,
                           raw_root=RAW, init_from=full_init)
    # 为两个消融权重生成全局混淆矩阵报告（逐类 IoU / TP-FP-FN / 三对混淆），
    # 存各自子目录；evaluate_cm 的逐帧 CM 也写子目录，不进 outputs 根。
    def ablation_report(tag, out_dir, need_xyz):
        wpath = os.path.join(out_dir, f"best_{tag}_s{seed}.pth")
        if not os.path.isfile(wpath):
            return None
        if need_xyz:
            m = SalsaShape(chunk=int(os.environ.get("SHAPE_CHUNK", "4096"))).eval().to(device)
            m.load_state_dict(load_legacy_state(wpath), strict=False)
        else:
            m = SalsaNextLite().eval().to(device)
            m.load_state_dict(load_legacy_state(wpath), strict=True)
        rep = evaluate_cm(m, ROOT, args.weather, device, need_xyz=need_xyz,
                          save_tag=f"{tag}_s{seed}", out_dir=out_dir)
        with open(os.path.join(out_dir, f"val_report_{tag}_s{seed}.json"), "w", encoding="utf-8") as h:
            json.dump(rep, h, ensure_ascii=False, indent=2)
        return dict(global_miou=rep["global_miou"], per_class_iou=rep["per_class_iou"],
                    tp_fp_fn=rep["tp_fp_fn"], pairs=rep["pairs"],
                    frame_miou=rep["frame_miou"])

    rep_fp = ablation_report("full_pair", out_fp, need_xyz=False)
    rep_sc = ablation_report("shape_ce", out_sc, need_xyz=True)

    # 校验两臂确实从同一份 init 加载（逐张量比对，与 cmd_fit 的口径一致）
    shape_probe = SalsaShape()
    shape_probe.backbone.load_state_dict(init_sd, strict=True)
    shared = shape_probe.shared_state_dict()
    shared_tensors_match = all(torch.equal(shared[k], init_sd[k]) for k in init_sd if k in shared)
    summary = dict(seed=seed, weather=args.weather, split="train/val",
                   full_pair_best_val_miou=bf, shape_ce_best_val_miou=bs,
                   full_pair_log=lf, shape_ce_log=ls,
                   full_pair_out=out_fp, shape_ce_out=out_sc,
                   full_pair_val_report=rep_fp, shape_ce_val_report=rep_sc,
                   shared_init_sha256=init_hash, init_checkpoint=full_init,
                   shared_tensors_equal_at_init=bool(shared_tensors_match),
                   protocol=dict(same_init=True, same_frame_order=True, same_budget=True,
                                 same_support=True, same_selection=True, same_pair_loss=True,
                                 epochs=args.epochs, batch=args.batch, seed=seed),
                   device=device)
    with open(os.path.join(OUT, "ablation_summary.json"), "w", encoding="utf-8") as h:
        json.dump(summary, h, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_fit_s123(args):
    """方向十九 Part 3：冻结配置下 Seed 123 的 full vs full_pair 成对训练。

    严格复用 salsa_shape_v1 的 train_one_arm（与 Seed 42 同程序同逻辑）；
    两臂共享同一份 init_full_s123，逐张量哈希校验；输出到独立 seed123 子目录，
    绝不覆盖 Seed 42 产物。启动前核查旧 04_runs/SALSA_s123 是否满足复用条件（默认不复用）。
    """
    device = dev_of(args.device)
    os.makedirs(OUT, exist_ok=True)
    seed = args.seed
    out_sd = os.path.join(OUT, f"seed{seed}")
    os.makedirs(out_sd, exist_ok=True)

    # 3.1 旧基线核查：几乎确定不可复用（初始化/序列/RNG 无法逐字节对齐）→ 记录并默认双臂同跑
    legacy = os.path.join(ROOT, "04_runs", f"SALSA_s{seed}")
    legacy_info = dict(path=legacy, exists=os.path.isdir(legacy),
                       reuse="DEFAULT_NO: 无法逐字节复现 salsa_shape_v1 的共享初始化与 403 帧批次顺序",
                       decision="pair_train_fresh")
    # 冻结初始化
    full_init = os.path.join(out_sd, f"init_full_s{seed}.pth")
    torch.manual_seed(seed)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    f0 = SalsaNextLite()
    torch.save(f0.state_dict(), full_init)
    init_sd = load_legacy_state(full_init)
    init_hash = hashlib.sha256(
        b"|".join(k.encode() + b":" + v.detach().cpu().numpy().tobytes()
                  for k, v in sorted(init_sd.items()) if hasattr(v, "detach"))
    ).hexdigest()
    # 两臂同一 init：逐张量校验
    probe = SalsaNextLite()
    probe.load_state_dict(init_sd, strict=True)
    shared_equal = all(torch.equal(probe.state_dict()[k], init_sd[k]) for k in init_sd)

    bf, lf = train_one_arm("full", ROOT, args.weather, seed, args.epochs, args.batch,
                           args.patience, args.lr, args.wd, out_sd, device, init_from=full_init)
    bp, lp = train_one_arm("full_pair", ROOT, args.weather, seed, args.epochs, args.batch,
                           args.patience, args.lr, args.wd, out_sd, device,
                           raw_root=RAW, init_from=full_init)
    summary = dict(seed=seed, weather=args.weather, split="train/val",
                   full_best_val_miou=bf, full_pair_best_val_miou=bp,
                   delta_pair_minus_full=bp - bf,
                   full_log=lf, full_pair_log=lp,
                   init_checkpoint=full_init, shared_init_sha256=init_hash,
                   shared_tensors_equal_at_init=bool(shared_equal),
                   legacy_baseline=legacy_info,
                   frozen_protocol=dict(
                       model="SalsaNextLite 475060 params, no shape_head, bilinear upsample",
                       input="[range, intensity] 2ch",
                       ce="masked CE label20->0 ignore, label 1-19, pred0 penalized",
                       pair="3 pairs bidirectional, FP32 softplus(0.5+logitB-logitA), max256/dir",
                       lam="0->0.10 linear ramp first 5 epochs then fixed",
                       optim="AdamW lr=1e-3 wd=1e-4", sched="CosineAnnealingLR T_max=50",
                       epochs=args.epochs, patience=args.patience, batch=args.batch,
                       amp="GradScaler(cuda)", selection="dense_fog val 78 frames only",
                       test_access="forbidden"),
                   device=device)
    sp = os.path.join(out_sd, f"fit_pair_summary_s{seed}.json")
    with open(sp, "w", encoding="utf-8") as h:
        json.dump(summary, h, ensure_ascii=False, indent=2)
    print(json.dumps(dict(seed=seed, full=bf, full_pair=bp,
                          delta=bp - bf, shared_equal=bool(shared_equal),
                          legacy=legacy_info["decision"], output=sp),
                     ensure_ascii=False, indent=2))
    return 0


def logs_safe(p):
    return p


# ------------------------------------------------------------------ val-report

def cmd_val_report(args):
    device = dev_of(args.device)
    os.makedirs(OUT, exist_ok=True)
    wf = os.path.join(OUT, f"best_full_s{args.seed}.pth")
    ws = os.path.join(OUT, f"best_shape_s{args.seed}.pth")
    if not (os.path.isfile(wf) and os.path.isfile(ws)):
        print("MISSING: run fit --pair first", file=sys.stderr)
        return 1
    f = SalsaNextLite().eval().to(device)
    f.load_state_dict(load_legacy_state(wf), strict=True)
    s = SalsaShape(chunk=int(os.environ.get("SHAPE_CHUNK", "4096"))).eval().to(device)
    s.backbone.load_state_dict(load_legacy_state(wf), strict=True)
    s.load_state_dict(load_legacy_state(ws), strict=False)
    rf = evaluate_cm(f, ROOT, args.weather, device, need_xyz=False, save_tag=f"full_s{args.seed}")
    rs = evaluate_cm(s, ROOT, args.weather, device, need_xyz=True, save_tag=f"shape_s{args.seed}")
    res = dict(seed=args.seed, weather=args.weather, split="val",
               full=rf, shape=rs,
               delta_global_miou=rs["global_miou"] - rf["global_miou"],
               delta_frame_miou=rs["frame_miou"] - rf["frame_miou"],
               note="支持/无支持与近中远分段需按逐帧混淆矩阵二次汇总；本命令先给全局双口径与三对双向混淆。")
    with open(os.path.join(OUT, f"val_report_s{args.seed}.json"), "w", encoding="utf-8") as h:
        json.dump(res, h, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "full" and k != "shape"}, ensure_ascii=False, indent=2))
    print("full:", json.dumps({k: rf[k] for k in ("global_miou", "frame_miou")}, ensure_ascii=False))
    print("shape:", json.dumps({k: rs[k] for k in ("global_miou", "frame_miou")}, ensure_ascii=False))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("manifest"); p.set_defaults(fn=cmd_manifest)
    p = sub.add_parser("smoke"); p.add_argument("--device", default="cuda"); p.set_defaults(fn=cmd_smoke)
    p = sub.add_parser("parity"); p.add_argument("--legacy-code", default="")
    p.add_argument("--seed", type=int, default=42); p.add_argument("--weather", default="dense_fog")
    p.add_argument("--device", default="cuda"); p.set_defaults(fn=cmd_parity)
    p = sub.add_parser("audit"); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--weather", default="dense_fog"); p.add_argument("--device", default="cuda")
    p.set_defaults(fn=cmd_audit)
    p = sub.add_parser("bench-1epoch"); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--weather", default="dense_fog"); p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="cuda"); p.set_defaults(fn=cmd_bench_1epoch)
    p = sub.add_parser("fit"); p.add_argument("--pair", action="store_true", required=True)
    p.add_argument("--seed", type=int, default=42); p.add_argument("--weather", default="dense_fog")
    p.add_argument("--batch", type=int, default=8); p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=10); p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4); p.add_argument("--device", default="cuda")
    p.set_defaults(fn=cmd_fit)
    p = sub.add_parser("val-report"); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--weather", default="dense_fog"); p.add_argument("--device", default="cuda")
    p.set_defaults(fn=cmd_val_report)
    p = sub.add_parser("perm-control"); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--weather", default="dense_fog"); p.add_argument("--device", default="cuda")
    p.set_defaults(fn=cmd_perm_control)
    p = sub.add_parser("export-val-logits"); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--weather", default="dense_fog"); p.add_argument("--device", default="cuda")
    p.set_defaults(fn=cmd_export_val_logits)
    p = sub.add_parser("bias-check"); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--weather", default="dense_fog"); p.add_argument("--device", default="cuda")
    p.set_defaults(fn=cmd_bias_check)
    p = sub.add_parser("fit-ablation"); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--weather", default="dense_fog"); p.add_argument("--batch", type=int, default=8)
    p.add_argument("--epochs", type=int, default=50); p.add_argument("--patience", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--device", default="cuda"); p.set_defaults(fn=cmd_fit_ablation)
    p = sub.add_parser("fit-s123"); p.add_argument("--seed", type=int, default=123)
    p.add_argument("--weather", default="dense_fog"); p.add_argument("--batch", type=int, default=8)
    p.add_argument("--epochs", type=int, default=50); p.add_argument("--patience", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--device", default="cuda"); p.set_defaults(fn=cmd_fit_s123)
    p = sub.add_parser("signal-summary"); p.set_defaults(fn=cmd_signal_summary)
    args = ap.parse_args()
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
