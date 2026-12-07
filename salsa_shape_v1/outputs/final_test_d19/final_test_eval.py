# -*- coding: utf-8 -*-
"""方向十九终考：冻结 full_pair 一次性四天气 test 确认（仅推理，严禁重训/调参）。

子命令：
  manifest  生成冻结清单（权重/划分/脚本 SHA256 + 帧数 + 常量）
  valcheck  仅在 val 上对拍口径（F2 vs three_seed_val ≤1e-6；F2_s08 vs s08_eval ≤1e-10）
  infer     24 组一次性 test 推理，保存逐帧 raw_cm 到 npz；带防重跑锁
  summarize （见 final_test_summary.py）本脚本不含统计逻辑

红线：
- 只读 01_data / 02_processed / 04_runs / 05_results/final / 6 份权重 / full_pair_audit_2024_v2
- 唯一写入 outputs/final_test_d19/
- split 只允许 val/test 的"文件名列表"读取；infer 之前绝不打开 test 帧内容
- 推理设置：FP32、AMP 关、TF32 关、batch=1、eval()、no_grad()
"""
import os
import sys
import json
import hashlib
import argparse
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))  # salsa_shape_v1
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(SRC)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(SRC, "outputs"))
AUD = os.path.join(OUT, "final_test_d19")
LOCK = os.path.join(AUD, "test_inference_done.json")
WEATHERS = ("dense_fog", "light_fog", "rain", "snow")
SEEDS = (42, 123, 2024)
MODELS = ("full", "full_pair")
NC = 20
BOOT_SEED = 20261207
N_BOOT = 10000
CLASS_NAMES = {
    1: "car", 2: "bicycle", 3: "motorcycle", 4: "truck", 5: "other-vehicle",
    6: "person", 7: "bicyclist", 8: "motorcyclist", 9: "road", 10: "parking",
    11: "sidewalk", 12: "other-ground", 13: "building", 14: "fence",
    15: "vegetation", 16: "trunk", 17: "terrain", 18: "pole", 19: "traffic-sign",
}

if SRC not in sys.path:
    sys.path.insert(0, SRC)

WEIGHTS = {
    (42, "full"): "best_full_s42.pth",
    (42, "full_pair"): "ablation_full_pair/best_full_pair_s42.pth",
    (123, "full"): "seed123/best_full_s123.pth",
    (123, "full_pair"): "seed123/best_full_pair_s123.pth",
    (2024, "full"): "seed2024/best_full_s2024.pth",
    (2024, "full_pair"): "seed2024/best_full_pair_s2024.pth",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wpath(seed, model):
    return os.path.join(OUT, WEIGHTS[(seed, model)])


def split_path(weather):
    return os.path.join(ROOT, "02_processed", "splits", f"{weather}_split.json")


def frame_ids(weather, split):
    """只读 split JSON 的文件名列表；不打开任何 test 帧内容。"""
    with open(split_path(weather), encoding="utf-8") as f:
        d = json.load(f)
    return sorted(set(d[split]))


def rig_precision():
    torch.backends.cudnn.benchmark = False
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    except Exception:
        pass


def load_model(seed, model, dev):
    from models.salsa_full import SalsaNextLite
    sd = torch.load(wpath(seed, model), map_location="cpu", weights_only=True)
    if isinstance(sd, dict):
        for k in ("model", "state_dict", "model_state_dict"):
            if k in sd and isinstance(sd[k], dict):
                sd = sd[k]
                break
    m = SalsaNextLite()
    m.load_state_dict(sd, strict=True)
    has_head = any(k.startswith("shape_head") for k in sd)
    if has_head:
        raise ValueError(f"unexpected shape_head in {WEIGHTS[(seed, model)]}")
    if len(sd) != 140:
        raise ValueError(f"unexpected key count {len(sd)} != 140")
    return m.eval().to(dev), hashlib.sha256(open(wpath(seed, model), "rb").read()).hexdigest()


def raw_cm_of(pred, y, mask):
    """raw_cm[i,j]=count(pred=i, true=j)，在 raw_mask 全有效回波上（保留 y==0 到第 0 列）。"""
    p = np.asarray(pred).reshape(-1).astype(np.int64)
    t = np.asarray(y).reshape(-1).astype(np.int64)
    m = np.asarray(mask).reshape(-1).astype(bool)
    return np.bincount(p[m] * NC + t[m], minlength=NC * NC).reshape(NC, NC).astype(np.int64)


def f2_from_cm(cm):
    """逐帧 F2 = 帧内 union>0 类的 TP/(pred+gt-TP) 平均；输入 (N,20,20) 或 (20,20)。"""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    union = cm.sum(-1) + cm.sum(-2) - tp
    hit, denom = tp[..., 1:], union[..., 1:]
    present = denom > 0
    out = np.divide(hit, denom, out=np.zeros_like(hit, dtype=np.float64), where=present)
    per = out.sum(-1) / np.maximum(present.sum(-1), 1)
    per = np.where(present.sum(-1) > 0, per, np.nan)
    return per


def f2_s08_direct(pred, y, mask):
    """严格照抄 s08_eval.py::frame_ious 的逐样本逻辑（用户确认的 y>0 口径），用于 ≤1e-10 对拍。"""
    mb = np.asarray(mask, dtype=bool) & (np.asarray(y) > 0)
    pb = np.asarray(pred)
    ious = []
    for c in range(1, NC):
        p = (pb == c) & mb
        t = (np.asarray(y) == c) & mb
        u = int((p | t).sum())
        if u:
            ious.append(float((p & t).sum()) / u)
    return float(np.mean(ious)) if ious else float("nan")


def global_miou_from_cm(cm_sum):
    cm = np.asarray(cm_sum, dtype=np.float64)
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    ok = union > 0
    ok[0] = False
    if not ok.any():
        return float("nan")
    return float(np.mean(tp[ok] / union[ok]))


def valid_of(raw_cm):
    v = raw_cm.copy().astype(np.float64)
    v[:, 0] = 0.0  # 剔除 y==0（unlabeled / invalid）→ 与 s08 的 mb=m&(y>0) 同口径
    return v


def infer_frame(model, weather, frame_id, dev):
    p = os.path.join(ROOT, "02_processed", "rangeview", weather, frame_id + ".npz")
    with np.load(p) as z:
        r = np.asarray(z["range"], dtype=np.float32)
        it = np.asarray(z["intensity"], dtype=np.float32)
        y = np.asarray(z["label"], dtype=np.int64).copy()
        m = np.asarray(z["mask"], dtype=bool)
    y[y == 20] = 0
    y = np.clip(y, 0, NC - 1)
    x = np.stack([r, it]).astype(np.float32)[None, ...]
    xt = torch.from_numpy(x).to(dev)
    with torch.no_grad():
        logits, _ = model(xt)
        pred = logits.argmax(1).cpu().numpy()[0]
    return pred, y, m


def cmd_manifest(args):
    os.makedirs(AUD, exist_ok=True)
    mf = dict(
        part="方向十九终考冻结清单",
        note="只读生成；test 帧内容未访问；val 对拍通过后追加 validation 字段",
        frozen_weights={}, legacy_reference={}, splits={},
        code=dict(eval_script_sha256=sha256(os.path.abspath(__file__)),
                  summary_script_sha256=None),
        constants=dict(bootstrap_seed=BOOT_SEED, n_bootstrap=N_BOOT,
                       class_names=CLASS_NAMES, n_classes=NC,
                       f2_definition="frame mIoU over union>0 classes in 1..19; y==20->0; mask&(y>0)",
                       cm_axes="raw_cm[pred, truth] on raw_mask; column 0 = predictions on y==0",
                       inference="FP32, AMP off, TF32 off, batch=1, eval(), no_grad()"),
    )
    for (seed, model), rel in WEIGHTS.items():
        p = wpath(seed, model)
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
        mf["frozen_weights"][f"s{seed}_{model}"] = dict(path=rel, sha256=sha256(p), bytes=os.path.getsize(p))
    for seed in SEEDS:
        p = os.path.join(ROOT, "04_runs", f"SALSA_s{seed}", "best.pth")
        mf["legacy_reference"][f"s{seed}"] = dict(
            path=os.path.relpath(p, ROOT), exists=os.path.isfile(p),
            sha256=(sha256(p) if os.path.isfile(p) else None), reuse="NO (read-only reference)")
    for w in WEATHERS:
        d = json.load(open(split_path(w), encoding="utf-8"))
        mf["splits"][w] = dict(sha256=sha256(split_path(w)),
                               n_train=len(set(d["train"])), n_val=len(set(d["val"])),
                               n_test=len(set(d["test"])))
    # 与 f2_s*.npz 内记录的哈希逐字节比对
    ref_dir = os.path.join(OUT, "full_pair_audit_2024_v2")
    match = {}
    for seed in SEEDS:
        npz = os.path.join(ref_dir, f"f2_s{seed}.npz")
        if not os.path.isfile(npz):
            match[f"s{seed}"] = "MISSING npz"
            continue
        with np.load(npz) as z:
            fh, ph = str(z["full_hash"]), str(z["pair_hash"])
        mf_ok = (fh == mf["frozen_weights"][f"s{seed}_full"]["sha256"])
        pf_ok = (ph == mf["frozen_weights"][f"s{seed}_full_pair"]["sha256"])
        match[f"s{seed}"] = dict(full_hash_match=mf_ok, pair_hash_match=pf_ok)
        if not (mf_ok and pf_ok):
            raise ValueError(f"weight hash mismatch for seed {seed}: {match[f's{seed}']}")
    mf["weight_hash_vs_f2_npz"] = match
    sp = os.path.join(AUD, "final_test_manifest.json")
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(mf, f, ensure_ascii=False, indent=2)
    print(json.dumps(dict(manifest=sp, weights=len(mf["frozen_weights"]),
                          splits={w: mf["splits"][w]["n_test"] for w in WEATHERS},
                          hash_match=match), ensure_ascii=False, indent=2))
    return 0


def cmd_valcheck(args):
    os.makedirs(AUD, exist_ok=True)
    rig_precision()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ref_dir = os.path.join(OUT, "full_pair_audit_2024_v2")
    three = json.load(open(os.path.join(ref_dir, "three_seed_val.json"), encoding="utf-8"))
    ref_by_seed = {r["seed"]: r for r in three["per_seed"]}
    p42 = json.load(open(os.path.join(ref_dir, "part2_recheck.json"), encoding="utf-8"))
    ref_f2_full = p42["check_2_3"]["F2_union_present"]["full_mean"]
    ref_f2_pair = p42["check_2_3"]["F2_union_present"]["pair_mean"]
    ids = frame_ids("dense_fog", "val")
    if len(ids) != 78:
        raise ValueError(f"expected 78 val frames, got {len(ids)}")
    checks = {}
    for seed in SEEDS:
        for model in MODELS:
            m, wsha = load_model(seed, model, dev)
            cms, f2_direct = [], []
            for fid in ids:
                pred, y, mask = infer_frame(m, "dense_fog", fid, dev)
                cm = raw_cm_of(pred, y, mask)
                cms.append(valid_of(cm))
                f2_direct.append(f2_s08_direct(pred, y, mask))
            f2_cm = f2_from_cm(np.stack(cms))
            f2_direct = np.asarray(f2_direct, dtype=np.float64)
            d_f2 = float(np.nanmax(np.abs(f2_cm - f2_direct)))
            gm = global_miou_from_cm(np.stack(cms).sum(0))
            key = f"s{seed}_{model}"
            checks[key] = dict(f2=float(np.nanmean(f2_cm)), global_miou=gm,
                               max_abs_diff_f2_cm_vs_s08_direct=d_f2,
                               passed_direct=d_f2 <= 1e-10,
                               sha256=wsha)
            del m
            if dev == "cuda":
                torch.cuda.empty_cache()
    # 与 three_seed_val.json / seed42 参考对拍
    tol_f2, tol_direct = 1e-6, 1e-10
    paired = {}
    for seed in SEEDS:
        df2 = checks[f"s{seed}_full_pair"]["f2"] - checks[f"s{seed}_full"]["f2"]
        dgm = checks[f"s{seed}_full_pair"]["global_miou"] - checks[f"s{seed}_full"]["global_miou"]
        r = ref_by_seed[seed]
        paired[f"s{seed}"] = dict(
            f2=df2, ref_f2=r["delta_F2"], diff_f2=abs(df2 - r["delta_F2"]),
            global_miou=dgm, ref_global=r["delta_global"], diff_global=abs(dgm - r["delta_global"]),
            passed=(abs(df2 - r["delta_F2"]) <= tol_f2 and abs(dgm - r["delta_global"]) <= tol_f2))
    s42_full_ok = abs(checks["s42_full"]["f2"] - ref_f2_full) <= tol_f2
    s42_pair_ok = abs(checks["s42_full_pair"]["f2"] - ref_f2_pair) <= tol_f2
    # 其他三天气 val 数据可读（不读 test）
    val_read = {}
    for w in WEATHERS:
        if w == "dense_fog":
            val_read[w] = dict(n_val=78, status="OK")
            continue
        ids_w = frame_ids(w, "val")
        bad = []
        for fid in ids_w:
            p = os.path.join(ROOT, "02_processed", "rangeview", w, fid + ".npz")
            try:
                with np.load(p) as z:
                    r = z["range"]; it = z["intensity"]; y = z["label"]; m = z["mask"]
                    assert r.shape == (64, 2048) and it.shape == r.shape
                    assert y.shape == r.shape and m.shape == r.shape and m.dtype == np.bool_
                    assert int(y.max()) <= 20
            except Exception as e:
                bad.append(dict(frame=fid, error=str(e)))
        val_read[w] = dict(n_val=len(ids_w), bad=bad, status=("OK" if not bad else "FAIL"))
    all_ok = (all(v["passed_direct"] for v in checks.values())
              and all(v["passed"] for v in paired.values())
              and s42_full_ok and s42_pair_ok
              and all(v["status"] == "OK" for v in val_read.values()))
    res = dict(part="开测前 val 对拍", tol_f2=tol_f2, tol_direct=tol_direct,
               checks=checks, paired_vs_three_seed=paired,
               seed42_abs_f2=dict(full_ref=ref_f2_full, full_got=checks["s42_full"]["f2"],
                                  full_ok=s42_full_ok, pair_ref=ref_f2_pair,
                                  pair_got=checks["s42_full_pair"]["f2"], pair_ok=s42_pair_ok),
               other_weather_val_read=val_read,
               unlock_test=bool(all_ok),
               decision=("UNLOCK_TEST" if all_ok else "STOP_NO_TEST"))
    sp = os.path.join(AUD, "valcheck.json")
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(dict(unlock_test=res["unlock_test"], decision=res["decision"],
                          max_direct_diff=max(v["max_abs_diff_f2_cm_vs_s08_direct"] for v in checks.values()),
                          out=sp), ensure_ascii=False, indent=2))
    return 0 if all_ok else 2


def cmd_infer(args):
    if os.path.exists(LOCK):
        raise RuntimeError(f"refusing to re-run test inference; lock exists: {LOCK}")
    vc = os.path.join(AUD, "valcheck.json")
    if not os.path.isfile(vc) or not json.load(open(vc, encoding="utf-8")).get("unlock_test"):
        raise RuntimeError("valcheck not passed; test is still locked")
    os.makedirs(AUD, exist_ok=True)
    rig_precision()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    done = []
    t_start = time.time()
    for weather in WEATHERS:
        ids = frame_ids(weather, "test")
        for seed in SEEDS:
            for model in MODELS:
                tag = f"{model}_s{seed}_{weather}"
                outp = os.path.join(AUD, f"test_cm_{tag}.npz")
                if os.path.isfile(outp):
                    raise RuntimeError(f"partial output exists: {outp}; inspect before restart")
                m, wsha = load_model(seed, model, dev)
                cms, seqs = [], []
                t0 = time.time()
                for fid in ids:
                    pred, y, mask = infer_frame(m, weather, fid, dev)
                    cms.append(raw_cm_of(pred, y, mask))
                    seqs.append(fid.rsplit("_", 1)[0])
                dt = time.time() - t0
                if len(set(ids)) != len(ids):
                    raise ValueError("duplicate frame ids")
                np.savez_compressed(outp, ids=np.array(ids), seq=np.array(seqs),
                                    cm=np.stack(cms).astype(np.int64),
                                    weight_sha256=np.array(wsha),
                                    weather=np.array(weather), seed=seed, model=model)
                done.append(dict(tag=tag, n_frames=len(ids), seconds=round(dt, 2),
                                 weight_sha256=wsha, path=os.path.basename(outp)))
                print(f"[{tag}] frames={len(ids)} seconds={dt:.1f}")
                del m
                if dev == "cuda":
                    torch.cuda.empty_cache()
    with open(LOCK, "w", encoding="utf-8") as f:
        json.dump(dict(status="DONE", note="test inference executed exactly once; no further forward allowed",
                       groups=done, total_seconds=round(time.time() - t_start, 2),
                       iso_time=time.strftime("%Y-%m-%d %H:%M:%S")), f, ensure_ascii=False, indent=2)
    print(json.dumps(dict(groups=len(done), total_seconds=round(time.time() - t_start, 2),
                          lock=LOCK), ensure_ascii=False, indent=2))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("manifest").set_defaults(fn=cmd_manifest)
    sub.add_parser("valcheck").set_defaults(fn=cmd_valcheck)
    sub.add_parser("infer").set_defaults(fn=cmd_infer)
    args = ap.parse_args()
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
