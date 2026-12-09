# -*- coding: utf-8 -*-
"""V4 跨束证据验证主入口：smoke/parity/extract/probe/fit-verifier/val-report/pack。

红线：v1 只 dense_fog train/val；任何 test 路径在读取任何帧前被拒。
"""
import os
import sys
import json
import csv
import time
import argparse
import hashlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import adapter as A
import metrics as M
import regions as R
import intervene as I
import verifier as V

H, W, NC = 64, 2048, 20


def out_root(args):
    cfg = A.load_config(getattr(args, "config", None))
    env = os.environ.get("V4_OUT")
    base = os.path.abspath(env) if env else os.path.join(HERE, "outputs")
    ch = hashlib.sha256(json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
    d = os.path.join(base, "v4_beam", ch, "s42")
    os.makedirs(d, exist_ok=True)
    return d, cfg, ch


def jdump(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if os.path.exists(path):
        os.remove(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def jload(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_device(args):
    import torch
    d = getattr(args, "device", "cpu")
    if d == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("cuda requested but unavailable")
    return d


def check_split_only(splits):
    for s in splits:
        if s not in ("train", "val"):
            raise ValueError(f"V4 v1 forbids split={s!r}; only train/val allowed")


# ---------------------------------------------------------------- smoke
def cmd_smoke(args):
    dev = get_device(args)
    d, cfg, ch = out_root(args)
    root = A.exp_root(getattr(args, "exp_root", None))
    tr = A.frame_ids(root, "dense_fog", "train", cfg["split"]["sha256"])
    va = A.frame_ids(root, "dense_fog", "val", cfg["split"]["sha256"])
    res = {
        "part": "V4 smoke", "config_hash": ch, "device": dev,
        "n_train": len(tr), "n_val": len(va),
        "frame_overlap_train_val": sorted(set(tr) & set(va)),
        "seq_overlap_train_val": sorted({A.seq_of(x) for x in tr} & {A.seq_of(x) for x in va}),
        "clean_val_frames": sorted(set(va) - set(tr)),
        "test_access": "forbidden",
    }
    jdump(os.path.join(d, "smoke.json"), res)
    print(json.dumps({"smoke": "OK", "n_train": len(tr), "n_val": len(va),
                      "seq_overlap": len(res["seq_overlap_train_val"])}, ensure_ascii=False))
    return res


# ---------------------------------------------------------------- parity
def cmd_parity(args):
    check_split_only([args.split])
    dev = get_device(args)
    d, cfg, ch = out_root(args)
    root = A.exp_root(getattr(args, "exp_root", None))
    ids = A.frame_ids(root, "dense_fog", args.split, cfg["split"]["sha256"])
    ids = ids[:getattr(args, "limit", len(ids))]
    model, wsha = A.load_model(root, cfg, dev)
    cms = []
    for fid in ids:
        x, y, m, ring = A.read_frame(root, "dense_fog", fid)
        lg = A.forward_logits(model, x, dev)
        pred = lg.argmax(0).astype(np.int64)
        cms.append(A.valid_cm(A.raw_cm(pred, y, m)))
    cms = np.stack(cms)
    f2 = M.f2_frame(cms).mean()
    gm = M.global_miou(cms.sum(0))
    bl = M.blank_fp_from_cm_stack(cms, 19)
    is_full_val = args.split == "val" and len(ids) == 78
    rec = {"part": "V4 parity", "split": args.split, "n_frames": len(ids),
           "seed": cfg["seed"], "weight_sha256": wsha,
           "F2": float(f2), "global": gm, "blank_sign_fp": bl,
           "expected_F2": cfg["parity"]["f2_seed42"] if is_full_val else None,
           "expected_global": cfg["parity"]["global_seed42"] if is_full_val else None,
           "expected_blank_sign_fp": cfg["parity"]["blank_sign_fp_32_frames"] if is_full_val else None,
           "tol": cfg["parity"]["tol"], "test_access": "forbidden"}
    if is_full_val:
        rec["parity_ok"] = bool(
            abs(f2 - rec["expected_F2"]) <= cfg["parity"]["tol"] and
            abs(gm - rec["expected_global"]) <= cfg["parity"]["tol"] and
            bl["fp_pixels"] == rec["expected_blank_sign_fp"]
        )
    else:
        rec["parity_ok"] = None
    jdump(os.path.join(d, "parity.json"), rec)
    print(json.dumps({k: rec[k] for k in ("n_frames", "F2", "global", "parity_ok") if k in rec}, ensure_ascii=False))
    if rec["parity_ok"] is False:
        raise RuntimeError("V4 Gate0 parity failed; refusing to continue")
    return rec


def _v2b_out():
    return os.path.join(HERE, os.pardir, "salsa_v2", "outputs")


# ---------------------------------------------------------------- extract
def cmd_extract(args):
    check_split_only(args.splits)
    dev = get_device(args)
    d, cfg, ch = out_root(args)
    root = A.exp_root(getattr(args, "exp_root", None))
    model, wsha = A.load_model(root, cfg, dev)
    records = []
    for split in args.splits:
        ids = A.frame_ids(root, "dense_fog", split, cfg["split"]["sha256"])
        ids = ids[:getattr(args, "limit", len(ids))]
        for fid in ids:
            x, y, m, ring = A.read_frame(root, "dense_fog", fid)
            lg = A.forward_logits(model, x, dev)
            pred = lg.argmax(0).astype(np.int64)
            recs = R.extract_candidates(fid, pred, y, m, ring, cfg)
            for r in recs:
                r["split"] = split
                win = r.pop("window")   # 存线性索引，避免 probe 重算错位
                r["window_lin"] = np.flatnonzero(win.ravel()).tolist()
                # verifier.FEATURES 使用 dist_median；旧名 range_median 会使该特征恒为 0。
                r["dist_median"] = float(np.median(x[0][win])) if win.any() else 0.0
                wr, wc = np.nonzero(win)
                r["row_span"] = int(np.ptp(wr)) if len(wr) else 0
                r["col_span"] = int(np.ptp(wc)) if len(wc) else 0
                r["log_area"] = float(np.log1p(r["n_echo"]))
            records.extend(recs)
    cov = {}
    for split in args.splits:
        sub = [r for r in records if r["split"] == split]
        cov[split] = {
            "n_regions": len(sub),
            "n_pixels": sum(r["n_pixels"] for r in sub),
            "tp_sign": sum(r["tp_sign"] for r in sub),
            "fp_sign": sum(r["fp_sign"] for r in sub),
            "n_supported": sum(1 for r in sub if r["both_sides_supported"]),
        }
    jdump(os.path.join(d, "coverage.json"), {"part": "V4 coverage", "config_hash": ch,
          "weight_sha256": wsha, "by_split": cov, "test_access": "forbidden"})
    slim = [{k: v for k, v in r.items() if k != "window"} for r in records]
    jdump(os.path.join(d, "regions.json"), {"n": len(slim), "records": slim})
    # oracle：无支持 FP 地板（只读汇总，不做逐点理想回退的过度外推）
    oracle = {"part": "V4 oracle upper bound (pessimistic floor)",
              "unsupported_fp_total": sum(r["fp_sign"] for r in records if not r["both_sides_supported"]),
              "note": "理想逐点选择过于乐观；本项只记无双侧支持的 sign FP 地板"}
    jdump(os.path.join(d, "oracle.json"), oracle)
    print(json.dumps({"regions": len(records), "coverage": cov}, ensure_ascii=False))
    return records


def _load_regions(d):
    return jload(os.path.join(d, "regions.json"))["records"]


# ---------------------------------------------------------------- probe
def cmd_probe(args):
    dev = get_device(args)
    d, cfg, ch = out_root(args)
    root = A.exp_root(getattr(args, "exp_root", None))
    model, wsha = A.load_model(root, cfg, dev)
    regions = _load_regions(d)
    if args.phase == "coverage":
        jdump(os.path.join(d, "probe_coverage.json"), {
            "part": "V4 probe coverage", "n_regions": len(regions),
            "supported": sum(1 for r in regions if r["both_sides_supported"]),
            "note": "Gate0 须先完成 parity；本命令只汇总，不做昂贵前向"})
        print(json.dumps({"phase": "coverage", "n": len(regions)}, ensure_ascii=False))
        return
    if args.phase != "interventions":
        raise ValueError(f"unknown phase {args.phase}")
    check_split_only(args.splits)
    bins = cfg["intervention"]["distance_bins"]
    salt = cfg["intervention"]["random_seed_salt"]
    out = []
    frame_cache = {}   # 同一帧的 x/y/m/ring/logits 只读一次、只前向一次
    t0 = time.time()
    n_skipped = 0
    lim = getattr(args, "limit", None)
    n_done = 0
    for idx, r in enumerate(regions):
        if lim is not None and n_done >= int(lim):
            break
        if r["split"] not in args.splits:
            continue
        # 无双侧支持的区域回退原预测、不产生机制证据；跳过昂贵前向并如实计数
        if not r.get("both_sides_supported", False):
            n_skipped += 1
            continue
        n_done += 1
        fid = r["frame_id"]
        if fid not in frame_cache:
            fx, fy, fm, fring = A.read_frame(root, "dense_fog", fid)
            flg = A.forward_logits(model, fx, dev)
            frame_cache[fid] = (fx, fy, fm, fring, flg)
        x, y, m, ring, lg0 = frame_cache[fid]
        # 直接用 extract 落盘的线性索引还原，避免重算连通域导致候选错位
        reg_mask = np.zeros((H, W), dtype=bool)
        reg_mask.ravel()[np.asarray(r["region_lin"], dtype=np.int64)] = True
        win = np.zeros((H, W), dtype=bool)
        win.ravel()[np.asarray(r["window_lin"], dtype=np.int64)] = True
        views = I.make_views(x, m, ring, win, reg_mask)
        if views is None:
            out.append({"region_id": r["region_id"], "status": "unsupported",
                        "frame_id": fid, "seq": A.seq_of(fid)})
            continue
        buckets = I.distance_buckets(x[0], bins)
        row = {"region_id": r["region_id"], "frame_id": fid, "seq": A.seq_of(fid),
               "status": "ok", "split": r["split"], "supported": True}
        for direction, key in (("odd_deleted", "a"), ("even_deleted", "b")):
            vx, vm = views[f"view_{key}"]
            lgv = A.forward_logits(model, vx, dev)
            q = views[f"Q_{key}"]
            row[f"{direction}_orig_margin"] = I.margin_stats(lg0, q, 19)
            row[f"{direction}_interv_margin"] = I.margin_stats(lgv, q, 19)
            row[f"{direction}_n_delete"] = int(views[f"del_{key}"].sum())
            n_rep = int(cfg["intervention"]["n_random_repeats"])
            rep_margins, rep_ov, rep_deg, rep_n = [], [], [], []
            for rep in range(n_rep):
                rnd_d, ov, deg = I.matched_random_delete(
                    x[0], m, q, views[f"del_{key}"], buckets,
                    I.stable_seed(fid, r["region_id"], direction, rep, salt), win)
                vxr = np.asarray(x, dtype=np.float32).copy()
                vxr[:, rnd_d] = 0.0
                # 随机对照读出同一 Q：Q 未被删；W 外不变
                lgr = A.forward_logits(model, vxr, dev)
                sm = I.margin_stats(lgr, q, 19)
                rep_margins.append(sm["mean"] if sm else 0.0)
                rep_ov.append(ov); rep_deg.append(deg); rep_n.append(int(rnd_d.sum()))
            # 重复均值；不可挑最差的一次
            row[f"{direction}_random_margin"] = {"mean": float(np.mean(rep_margins)),
                                                  "win_frac": None, "n": int(q.sum())}
            row[f"{direction}_random_overlap"] = float(np.mean(rep_ov))
            row[f"{direction}_random_degenerate"] = any(rep_deg)
            row[f"{direction}_n_random_delete"] = float(np.mean(rep_n))
            row[f"{direction}_n_random_repeats"] = n_rep
        out.append(row)
    jdump(os.path.join(d, "interventions.json"), {"part": "V4 interventions",
          "n": len(out), "n_skipped_unsupported": n_skipped,
          "seconds": float(time.time() - t0), "weight_sha256": wsha,
          "rows": out})
    print(json.dumps({"interventions": len(out), "skipped_unsupported": n_skipped,
                      "seconds": round(time.time() - t0, 2)}, ensure_ascii=False))
    return out


# ---------------------------------------------------------------- fit-verifier
def cmd_fit_verifier(args):
    d, cfg, ch = out_root(args)
    regions = [r for r in _load_regions(d) if r["split"] == "train"]
    inter = jload(os.path.join(d, "interventions.json"))["rows"] if os.path.isfile(os.path.join(d, "interventions.json")) else []
    imap = {r["region_id"]: r for r in inter if r.get("status") == "ok"}
    for r in regions:
        it = imap.get(r["region_id"], {})
        om = it.get("odd_deleted_orig_margin") or {}
        im = it.get("odd_deleted_interv_margin") or {}
        rm = it.get("odd_deleted_random_margin") or {}
        # 奇偶对称合并：均值、较小值、两者绝对差（避免奇偶编号成捷径）
        oa = it.get("odd_deleted_interv_margin") or {}
        ea = it.get("even_deleted_interv_margin") or {}
        oo = it.get("odd_deleted_orig_margin") or {}
        eo = it.get("even_deleted_orig_margin") or {}
        ro = it.get("odd_deleted_random_margin") or {}
        re_ = it.get("even_deleted_random_margin") or {}
        d_odd = (oa.get("mean", 0.0) - oo.get("mean", 0.0))
        d_even = (ea.get("mean", 0.0) - eo.get("mean", 0.0))
        beam_mean = (d_odd + d_even) / 2.0
        rnd_odd = ro.get("mean", 0.0) - oo.get("mean", 0.0)
        rnd_even = re_.get("mean", 0.0) - eo.get("mean", 0.0)
        rnd_mean = (rnd_odd + rnd_even) / 2.0
        r["margin_mean"] = (oo.get("mean", 0.0) + eo.get("mean", 0.0)) / 2.0
        r["margin_max"] = max(oo.get("mean", 0.0), eo.get("mean", 0.0))
        r["beam_delta_mean"] = beam_mean
        r["beam_delta_min"] = min(d_odd, d_even)
        r["beam_absdiff"] = abs(d_odd - d_even)
        r["rnd_delta_mean"] = rnd_mean
        r["rnd_delta_min"] = min(rnd_odd, rnd_even)
        r["rnd_absdiff"] = abs(rnd_odd - rnd_even)
        r["seq"] = A.seq_of(r["frame_id"])
        npos, nneg = int(r["tp_sign"]), int(r["n_valid_sup"] - r["tp_sign"])
        r["weight"] = float(max(npos, 0) + max(nneg, 0))
    fit_rows = [r for r in regions if r["n_valid_sup"] > 0]
    oof = {}
    for name in V.FEATURES:
        oof[name] = V.group_oof(fit_rows, name)
    # 原模型 sign 召回必须由归档 V2b val CM 真实计算，禁止占位常数。
    acm = np.load(os.path.join(_v2b_out(), "v2b_seed42", "val_cm_full_lovasz_v2b_s42.npz"))
    vcm = A.valid_cm(acm["cm"])
    base_recall = M.sign_recall_from_cm_stack(vcm, 19)["recall"]
    if base_recall is None:
        raise RuntimeError("no V2b sign GT in archived val CM")
    sign_px = [float(r.get("tp_sign", 0)) for r in fit_rows]
    thr = {}
    for name in V.FEATURES:
        thr[name] = V.threshold_for_recall(oof[name], sign_px,
                                           cfg["gates"]["sign_recall_floor_ratio"])
    jdump(os.path.join(d, "calibration.json"), {"part": "V4 calibration",
          "n_fit_rows": len(fit_rows), "features": V.FEATURES,
          "thresholds": thr, "base_recall_from_archived_cm": base_recall,
          "note": "验证器层折外，骨干训练内；阈值只用 train OOF，按候选内 sign TP 像素保留≥95%选取；部署只回退原 sign 点、不新增 TP，故等价于保住 V2b sign 召回的95%",
          "test_access": "forbidden"})
    print(json.dumps({"fit_rows": len(fit_rows), "thresholds": thr}, ensure_ascii=False))


# ---------------------------------------------------------------- val-report
def cmd_val_report(args):
    d, cfg, ch = out_root(args)
    root = A.exp_root(getattr(args, "exp_root", None))
    dev = get_device(args)
    # val 全帧 CM（V2b 基线，冻结前向一次）
    ids = A.frame_ids(root, "dense_fog", "val", cfg["split"]["sha256"])
    model, wsha = A.load_model(root, cfg, dev)
    cms = []
    for fid in ids:
        x, y, m, ring = A.read_frame(root, "dense_fog", fid)
        pred = A.forward_logits(model, x, dev).argmax(0).astype(np.int64)
        cms.append(A.valid_cm(A.raw_cm(pred, y, m)))
    cms = np.stack(cms)
    # Windows 下该 npz 可能被外部索引器短暂占用；先写临时文件再原子替换。
    cm_target = os.path.join(d, "val_cm.npz")
    cm_tmp = os.path.join(d, "val_cm.tmp.npz")  # numpy 会保证 .npz 后缀
    np.savez_compressed(cm_tmp, cm=cms, ids=np.asarray(ids),
                        seq=np.asarray([A.seq_of(i) for i in ids]))
    os.replace(cm_tmp, cm_target)
    base = {"F2": float(M.f2_frame(cms).mean()), "global": M.global_miou(cms.sum(0)),
            "blank_sign_fp": M.blank_fp_from_cm_stack(cms, 19),
            "sign_recall": M.sign_recall_from_cm_stack(cms, 19),
            "truck_iou": M.per_class_iou(cms.sum(0))[16]}
    # 首批只做冻结先导：这里只出基线，不执行部署回退工作点（阶段二设计预留）。
    cal = jload(os.path.join(d, "calibration.json")) if os.path.isfile(os.path.join(d, "calibration.json")) else {"thresholds": {}}
    report = {"part": "V4 val report", "baseline": base, "weight_sha256": wsha,
              "thresholds": cal.get("thresholds", {}),
              "operating_points": [],
              "note": "首批只产基线；三臂部署操作点为阶段二预留，未执行。若执行，回退只影响原 sign 点并精确整数重算所有类",
              "test_access": "forbidden"}
    jdump(os.path.join(d, "val_report.json"), report)
    print(json.dumps({"F2": round(base["F2"], 6), "global": round(base["global"], 6),
                      "blank_fp": base["blank_sign_fp"]["fp_pixels"]}, ensure_ascii=False))
    return report


# ---------------------------------------------------------------- pack
def cmd_pack(args):
    d, cfg, ch = out_root(args)
    root = A.exp_root(getattr(args, "exp_root", None))
    model, wsha = A.load_model(root, cfg, "cpu")
    code_files = ["main.py", "adapter.py", "regions.py", "intervene.py",
                  "verifier.py", "metrics.py", "config.json",
                  "seal_directions21_22.py", "tests/test_v4.py", "run_v4_all.ps1"]
    code_sha = {f: A.sha256(os.path.join(HERE, f)) for f in code_files}
    mf = {"part": "V4 manifest", "config_hash": ch, "config": cfg,
          "weight_sha256": wsha, "exp_root": root,
          "code_sha256": code_sha,
          "dependencies": {"python": sys.version.split()[0]},
          "test_access": "forbidden",
          "files": sorted(os.listdir(d))}
    jdump(os.path.join(d, "manifest.json"), mf)
    decision = {"part": "V4 decision", "status": "INCONCLUSIVE",
                "reason": "首批仅自建代码+冻结先导；未取得足以判定真实束有效的完整证据",
                "note": "阶段二只写设计预留，不由此 runner 自动执行",
                "test_access": "forbidden"}
    jdump(os.path.join(d, "decision.md"), decision)
    print(json.dumps({"packed": d, "status": decision["status"]}, ensure_ascii=False))


COMMANDS = {
    "smoke": cmd_smoke, "parity": cmd_parity, "extract": cmd_extract,
    "probe": cmd_probe, "fit-verifier": cmd_fit_verifier,
    "val-report": cmd_val_report, "pack": cmd_pack,
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=sorted(COMMANDS))
    ap.add_argument("--config", default=None)
    ap.add_argument("--exp-root", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--split", default="val")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--phase", default="coverage")
    args = ap.parse_args(argv)
    if args.seed != 42:
        raise ValueError("V4 v1 only seed 42")
    COMMANDS[args.command](args)


if __name__ == "__main__":
    main()
