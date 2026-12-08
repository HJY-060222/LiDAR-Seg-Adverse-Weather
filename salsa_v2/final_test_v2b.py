# -*- coding: utf-8 -*-
"""V2b 冻结后一次性四天气 test 最终确认（仅推理；严禁重训/调参/二次重跑）。

子命令：
  manifest  生成冻结清单（6 权重 / 4 split / 脚本哈希 / 序列重叠 / 常量；不读 test 帧内容）
  valcheck  用同一推理评估函数在 val 上对拍（F2 / global_miou ≤1e-6），解锁 test
  infer     24 次前向（2 arms × 3 seeds × 4 weathers），保存逐帧 raw_cm；带防重复推理锁

红线（GPT《V2b冻结后一次性四天气test确认》）：
- 只写 outputs/v2b_final_test/；不改 data.py 的 split 硬保护；
- test 帧读取只在本脚本内按冻结 split["test"] 直接读，infer 前绝不打开 test 内容；
- FP32 / AMP off / TF32 off / batch=1 / eval() / no_grad()，无 TTA/阈值/后处理；
- 一旦 test_cm_*.npz 或锁存在，infer 直接拒绝覆盖。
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
ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
AUD = os.path.join(OUT, "v2b_final_test")
LOCK = os.path.join(AUD, "test_inference_done.json")
WEATHERS = ("dense_fog", "light_fog", "rain", "snow")
SEEDS = (42, 123, 2024)
ARMS = ("full_v2", "full_lovasz_v2b")
NC = 20
BOOT_SEED = 20261207
N_BOOT = 10000
CLASS_NAMES = {
    1: "car", 2: "bicycle", 3: "motorcycle", 4: "truck", 5: "other-vehicle",
    6: "person", 7: "bicyclist", 8: "motorcyclist", 9: "road", 10: "parking",
    11: "sidewalk", 12: "other-ground", 13: "building", 14: "fence",
    15: "vegetation", 16: "trunk", 17: "terrain", 18: "pole", 19: "traffic-sign",
}

if HERE not in sys.path:
    sys.path.insert(0, HERE)

# 6 份冻结权重：相对 salsa_v2/ 的路径 + 锁定 SHA-256（GPT 1.1）
WEIGHTS = {
    ("full_v2", 42): ("outputs/seed42_v2/best_full_v2_s42.pth",
                      "6f4e8a5227320f90559bb47f04468e767e846de9fd4635be2019bdd54fc21cc8"),
    ("full_v2", 123): ("outputs/seed123_v2/best_full_v2_s123.pth",
                       "44af79bddb0816b1dc867069b99b16ea27873e53e9ad70334cb199d398b3b6ce"),
    ("full_v2", 2024): ("outputs/seed2024_v2/best_full_v2_s2024.pth",
                        "ffd260681b841319dcf07f52e1d4156e05c936df936be9f7fa99cc4014ad000f"),
    ("full_lovasz_v2b", 42): ("outputs/v2b_seed42/best_full_lovasz_v2b_s42.pth",
                              "07d1c9bf5d57c5f0654a529568e734dad9c392c622ff0c421a36be7689b8ce65"),
    ("full_lovasz_v2b", 123): ("outputs/v2b_seed123/best_full_lovasz_v2b_s123.pth",
                               "0dd98e6d074b7beed9c4f09032a5238cd96bbf5bb17a0b8ba9268ea7942de3c6"),
    ("full_lovasz_v2b", 2024): ("outputs/v2b_seed2024/best_full_lovasz_v2b_s2024.pth",
                                "86bb9fea9c153009a29d619f0f7333d7015430758e8181800f4fa9aa5a1cfc4e"),
}

# 4 份冻结划分：锁定 SHA-256（磁盘实测 + 上一轮 final_test_manifest.json 双重一致）。
# GPT 文档中 rain 哈希写为 ...c6524cd...（少一位笔误），实际为 ...c524cd...，见 note。
SPLITS = {
    "dense_fog": ("7f066d0919e2fb78f41a0b4b019be9af878292a882857e4e3ff0d32f8607d72e", 403, 78, 156),
    "light_fog": ("e2714739956cde3c1d7df68ed64a2c62d568c3a7ad655289aa5b18350c53d4fb", 397, 78, 156),
    "rain": ("e2879690ee2b9c6901b020c424d65c75f8d23363c524cd585cec6268486b4104", 66, 16, 32),
    "snow": ("5d329ccaf6e04be350d6f50a643c631c75add8fbdcce1e80215ed995db5b057f", 460, 78, 156),
}
GPT_RAIN_SHA_IN_DOC = "e2879690ee2b9c6901b020c424d65c75f8d23363c6524cd585cec6268486b4104"
HIST = dict(dense_fog=(0.21087, 0.00594), light_fog=(0.19104, 0.00408),
            rain=(0.22165, 0.00280), snow=(0.19184, 0.00157))
HIST_MEAN_4W = 0.20385


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wpath(arm, seed):
    return os.path.join(ROOT, "03_code（2）", "salsa_v2", WEIGHTS[(arm, seed)][0])


def split_path(weather):
    return os.path.join(ROOT, "02_processed", "splits", f"{weather}_split.json")


def frame_ids(weather, split, expect_sha=None):
    """只读 split JSON 的文件名列表；不打开任何 test 帧内容。"""
    if expect_sha is not None and sha256(split_path(weather)) != expect_sha:
        raise ValueError(f"split sha mismatch for {weather}")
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


def load_model(arm, seed, dev):
    from models.salsa_full import SalsaNextLite
    p = wpath(arm, seed)
    expect = WEIGHTS[(arm, seed)][1]
    got = sha256(p)
    if got != expect:
        raise ValueError(f"weight sha mismatch {p}: {got} != {expect}")
    sd = torch.load(p, map_location="cpu", weights_only=True)
    if isinstance(sd, dict):
        for k in ("model", "state_dict", "model_state_dict"):
            if k in sd and isinstance(sd[k], dict):
                sd = sd[k]
                break
    if any(k.startswith("shape_head") for k in sd):
        raise ValueError(f"unexpected shape_head in {p}")
    if len(sd) != 140:
        raise ValueError(f"unexpected key count {len(sd)} != 140 in {p}")
    m = SalsaNextLite()
    m.load_state_dict(sd, strict=True)
    # GPT 的 475,060 是 model.parameters() 口径（不含 BN running_* buffers）；
    # state_dict 全张量 numel=476,963，二者不可混用。
    n_params = sum(int(x.numel()) for x in m.parameters())
    if n_params != 475060:
        raise ValueError(f"unexpected params {n_params} != 475060 in {p}")
    return m.eval().to(dev), got


def raw_cm_of(pred, y, mask):
    """raw_cm[i,j] = count(pred=i, true=j)，在 raw_mask 全有效回波上（y==0 保留第 0 列）。"""
    p = np.asarray(pred).reshape(-1).astype(np.int64)
    t = np.asarray(y).reshape(-1).astype(np.int64)
    m = np.asarray(mask).reshape(-1).astype(bool)
    return np.bincount(p[m] * NC + t[m], minlength=NC * NC).reshape(NC, NC).astype(np.int64)


def valid_cm(raw_cm):
    """清零第 0 列 → 严格等价于 mask & (y>0) & (y<20) 的评分口径。支持 (20,20) 或 (N,20,20)。"""
    v = np.asarray(raw_cm, dtype=np.float64).copy()
    if v.shape[-2:] != (NC, NC):
        raise ValueError(f"bad cm shape: {v.shape}")
    v[..., 0] = 0.0
    return v


def f2_from_cm(cm):
    """逐帧 F2 = 帧内 union>0 类的 TP/(pred+gt-TP) 平均；输入 (N,20,20) 或 (20,20)。"""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    union = cm.sum(-1) + cm.sum(-2) - tp
    hit, denom = tp[..., 1:], union[..., 1:]
    present = denom > 0
    out = np.divide(hit, denom, out=np.zeros_like(hit, dtype=np.float64), where=present)
    per = out.sum(-1) / np.maximum(present.sum(-1), 1)
    return np.where(present.sum(-1) > 0, per, np.nan)


def global_miou_from_cm(cm_sum):
    cm = np.asarray(cm_sum, dtype=np.float64)
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    ok = union > 0
    ok[0] = False
    return float(np.mean(tp[ok] / union[ok])) if ok.any() else float("nan")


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
        part="V2b 冻结后一次性四天气 test 冻结清单",
        note=("6 权重 / 4 split 均为磁盘实测并与历史记录一致；rain split 的 GPT 文档 SHA 少一位笔误"
              "（...c6524cd...），实际与上一轮 final_test_manifest.json 一致为 ...c524cd...；"
              "test 帧内容在 manifest 阶段未访问。"),
        frozen_weights={}, splits={}, overlap={}, code={}, constants={}, val_parity={},
    )
    for (arm, seed), (rel, exp) in WEIGHTS.items():
        p = os.path.join(ROOT, "03_code（2）", "salsa_v2", rel)
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
        got = sha256(p)
        if got != exp:
            raise ValueError(f"weight sha mismatch {p}: {got} != {exp}")
        sd = torch.load(p, map_location="cpu", weights_only=True)
        if isinstance(sd, dict):
            for k in ("model", "state_dict", "model_state_dict"):
                if k in sd and isinstance(sd[k], dict):
                    sd = sd[k]
                    break
        has_head = any(k.startswith("shape_head") for k in sd)
        from models.salsa_full import SalsaNextLite
        _m = SalsaNextLite()
        _m.load_state_dict(sd, strict=True)
        n_params = sum(int(x.numel()) for x in _m.parameters())  # parameters 口径，不含 BN buffers
        if has_head or len(sd) != 140 or n_params != 475060:
            raise ValueError(f"frozen asset contract broken: {rel} head={has_head} keys={len(sd)} params={n_params}")
        mf["frozen_weights"][f"{arm}_s{seed}"] = dict(
            path=rel, sha256=got, bytes=os.path.getsize(p), keys=len(sd),
            params=n_params, state_dict_numel=sum(int(v.numel()) for v in sd.values()),
            shape_head=has_head, sha_match=True)
    for w in WEATHERS:
        exp, nt, nv, nets = SPLITS[w]
        p = split_path(w)
        got = sha256(p)
        if got != exp:
            raise ValueError(f"split sha mismatch {w}: {got} != {exp}")
        with open(p, encoding="utf-8") as _f:
            d = json.load(_f)
        tr, va, te = (sorted(set(d[k])) for k in ("train", "val", "test"))
        cnt = (len(tr), len(va), len(te))
        if cnt != (nt, nv, nets):
            raise ValueError(f"split count mismatch {w}: {cnt} != {(nt, nv, nets)}")
        tr_seq = set(x.rsplit("_", 1)[0] for x in tr)
        va_seq = set(x.rsplit("_", 1)[0] for x in va)
        te_seq = set(x.rsplit("_", 1)[0] for x in te)
        mf["splits"][w] = dict(sha256=got, n_train=nt, n_val=nv, n_test=nets,
                               sha_match=True, count_match=True,
                               test_ids=te)
        mf["overlap"][w] = dict(
            train_test_seq=sorted(tr_seq & te_seq), val_test_seq=sorted(va_seq & te_seq))
    mf["code"] = dict(eval_script_sha256=sha256(os.path.abspath(__file__)),
                      summary_script_sha256=(sha256(os.path.join(HERE, "final_test_v2b_summary.py"))
                                             if os.path.isfile(os.path.join(HERE, "final_test_v2b_summary.py")) else None))
    mf["constants"] = dict(
        bootstrap_seed=BOOT_SEED, n_bootstrap=N_BOOT, class_names=CLASS_NAMES, n_classes=NC,
        score_mask="valid = mask & (y>0) & (y<20); y==20->0",
        cm_axes="raw_cm[pred, truth] on raw_mask; column 0 kept for y==0; clear col0 for F2",
        inference="FP32, AMP off, TF32 off, batch=1, eval(), no_grad(), no TTA/threshold/postprocess",
        historical_salsa=dict(dense_fog=[0.21087, 0.00594], light_fog=[0.19104, 0.00408],
                              rain=[0.22165, 0.00280], snow=[0.19184, 0.00157], mean_4w=HIST_MEAN_4W),
        rain_split_sha_in_gpt_doc=GPT_RAIN_SHA_IN_DOC,
        rain_split_sha_locked=SPLITS["rain"][0])
    sp = os.path.join(AUD, "v2b_final_test_manifest.json")
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(mf, f, ensure_ascii=False, indent=2)
    print(json.dumps(dict(manifest=sp, weights=len(mf["frozen_weights"]),
                          splits={w: mf["splits"][w]["n_test"] for w in WEATHERS},
                          overlap={w: len(v["train_test_seq"]) for w, v in mf["overlap"].items()}),
                     ensure_ascii=False, indent=2))
    return 0


def compute_parity(checks, per_seed, tol=1e-6):
    """val 对拍：逐臂绝对值 + 两臂差值双重校验。

    GPT 2.3 要求 F2 / global_miou 与参考逐项完全一致；仅比对差值会在
    "两臂各自偏移相同量"时误判通过，故必须逐臂核对绝对值。
    """
    parity = {}
    for seed in SEEDS:
        r = per_seed[seed]
        absolute = {}
        for arm, fkey, gkey in (("full_v2", "F2_full", "gm_full"),
                                ("full_lovasz_v2b", "F2_v2b", "gm_v2b")):
            c = checks[f"s{seed}_{arm}"]
            absolute[arm] = dict(
                F2=c["f2"], ref_F2=r[fkey], diff_F2=abs(c["f2"] - r[fkey]),
                global_miou=c["global_miou"], ref_global=r[gkey],
                diff_global=abs(c["global_miou"] - r[gkey]))
        got_f2 = checks[f"s{seed}_full_lovasz_v2b"]["f2"] - checks[f"s{seed}_full_v2"]["f2"]
        got_gm = checks[f"s{seed}_full_lovasz_v2b"]["global_miou"] - checks[f"s{seed}_full_v2"]["global_miou"]
        ref_f2 = r["F2_v2b"] - r["F2_full"]
        ref_gm = r["gm_v2b"] - r["gm_full"]
        abs_ok = all(v["diff_F2"] <= tol and v["diff_global"] <= tol for v in absolute.values())
        delta_ok = abs(got_f2 - ref_f2) <= tol and abs(got_gm - ref_gm) <= tol
        parity[f"s{seed}"] = dict(
            absolute=absolute,
            delta_F2=got_f2, ref_delta_F2=ref_f2, diff_F2=abs(got_f2 - ref_f2),
            delta_global=got_gm, ref_delta_global=ref_gm, diff_global=abs(got_gm - ref_gm),
            abs_max_diff=max(max(v["diff_F2"], v["diff_global"]) for v in absolute.values()),
            passed=bool(abs_ok and delta_ok))
    return parity


def cmd_valcheck(args):
    os.makedirs(AUD, exist_ok=True)
    rig_precision()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mpath = os.path.join(AUD, "v2b_final_test_manifest.json")
    if not os.path.isfile(mpath):
        raise RuntimeError("manifest missing; run manifest first")
    with open(mpath, encoding="utf-8") as _f:
        mf = json.load(_f)
    if not mf["constants"]:
        raise RuntimeError("manifest incomplete")
    # 参考：three_seed_val_v2b.json 的逐种子 F2 / global
    with open(os.path.join(OUT, "v2b_summary", "three_seed_val_v2b.json"), encoding="utf-8") as _f:
        ref = json.load(_f)
    per_seed = {r["seed"]: r for r in ref["per_seed"]}
    ids = frame_ids("dense_fog", "val", SPLITS["dense_fog"][0])
    if len(ids) != 78:
        raise ValueError(f"expected 78 val frames, got {len(ids)}")
    checks = {}
    for seed in SEEDS:
        for arm in ARMS:
            m, wsha = load_model(arm, seed, dev)
            cms = []
            for fid in ids:
                pred, y, mask = infer_frame(m, "dense_fog", fid, dev)
                cms.append(valid_cm(raw_cm_of(pred, y, mask)))
            cms = np.stack(cms)
            checks[f"s{seed}_{arm}"] = dict(
                f2=float(np.nanmean(f2_from_cm(cms))),
                global_miou=global_miou_from_cm(cms.sum(0)),
                sha256=wsha)
            del m
            if dev == "cuda":
                torch.cuda.empty_cache()
    tol = 1e-6
    parity = compute_parity(checks, per_seed, tol)
    # 其他三天气 val：GPT 2.3 要求"读取与推理无异常、无 NaN/Inf"。
    val_read = {}
    probe_m, _ = load_model("full_v2", 42, dev)  # 复用一份冻结权重做前向健全性探测
    try:
        for w in WEATHERS:
            if w == "dense_fog":
                # 该天气 val 已被上面 6 份权重的完整对拍推理覆盖，无需重复探测
                val_read[w] = dict(n_val=SPLITS["dense_fog"][2], status="OK",
                                   note="covered by 6-weight dense_fog val parity above")
                continue
            ids_w = frame_ids(w, "val", SPLITS[w][0])
            bad = []
            for fid in ids_w:
                p = os.path.join(ROOT, "02_processed", "rangeview", w, fid + ".npz")
                try:
                    with np.load(p) as z:
                        rr = np.asarray(z["range"], dtype=np.float32)
                        it = np.asarray(z["intensity"], dtype=np.float32)
                        yy = z["label"]; mm = z["mask"]
                        assert rr.shape == (64, 2048) and it.shape == rr.shape
                        assert yy.shape == rr.shape and mm.shape == rr.shape and mm.dtype == np.bool_
                        assert int(yy.max()) <= 20
                        assert np.isfinite(rr).all() and np.isfinite(it).all()
                    # 真实前向：检查 logits 全有限且 argmax 在合法类域内
                    xt = torch.from_numpy(np.stack([rr, it]).astype(np.float32)[None, ...]).to(dev)
                    with torch.no_grad():
                        logits, _ = probe_m(xt)
                    if not bool(torch.isfinite(logits).all()):
                        raise ValueError("non-finite logits in val inference")
                    pred = logits.argmax(1).cpu().numpy()[0]  # (64,2048) 每像素预测
                    if int(pred.min()) < 0 or int(pred.max()) >= NC:
                        raise ValueError(f"pred out of range: [{pred.min()},{pred.max()}]")
                except Exception as e:
                    bad.append(dict(frame=fid, error=str(e)))
            val_read[w] = dict(n_val=len(ids_w), bad=bad, status=("OK" if not bad else "FAIL"),
                               inference_checked=True)
    finally:
        del probe_m
        if dev == "cuda":
            torch.cuda.empty_cache()
    all_ok = (all(v["passed"] for v in parity.values())
              and all(v["status"] == "OK" for v in val_read.values()))
    vp = dict(part="V2b val 对拍门控结果", tol=tol, checks=checks, parity=parity,
              other_weather_val_read=val_read, unlock_test=bool(all_ok))
    # 不覆写 manifest（冻结只读契约）；对拍结果单独落盘为新文件。
    vp_path = os.path.join(AUD, "val_parity.json")
    with open(vp_path, "w", encoding="utf-8") as f:
        json.dump(vp, f, ensure_ascii=False, indent=2)
    print(json.dumps(dict(unlock_test=bool(all_ok), decision=("UNLOCK_TEST" if all_ok else "STOP_NO_TEST"),
                          max_diff_F2=max(v["diff_F2"] for v in parity.values()),
                          max_diff_global=max(v["diff_global"] for v in parity.values())),
                     ensure_ascii=False, indent=2))
    return 0 if all_ok else 2


def cmd_infer(args):
    lock = os.path.join(AUD, "test_inference_done.json")  # 从 AUD 动态推导，便于隔离测试
    if os.path.exists(lock):
        raise RuntimeError(f"refusing to re-run test inference; lock exists: {lock}")
    mpath = os.path.join(AUD, "v2b_final_test_manifest.json")
    if not os.path.isfile(mpath):
        raise RuntimeError("manifest missing")
    vp_path = os.path.join(AUD, "val_parity.json")
    if not os.path.isfile(vp_path):
        raise RuntimeError("val_parity.json missing; run valcheck first")
    with open(vp_path, encoding="utf-8") as _f:
        vp = json.load(_f)
    if not vp.get("unlock_test"):
        raise RuntimeError("val parity not passed; test still locked")
    # 任何已有 test_cm_*.npz 都直接拒绝（防重复推理）
    existing = [f for f in os.listdir(AUD) if f.startswith("test_cm_") and f.endswith(".npz")] if os.path.isdir(AUD) else []
    if existing:
        raise RuntimeError(f"test CM already exist; refuse to re-run inference: {existing[:3]}")
    os.makedirs(AUD, exist_ok=True)
    rig_precision()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    done = []
    t_start = time.time()
    # 显式固定顺序：weather → arm → seed；每个 (arm,seed,weather) 仅一次前向
    for weather in WEATHERS:
        ids = frame_ids(weather, "test", SPLITS[weather][0])
        exp_n = SPLITS[weather][3]
        if len(ids) != exp_n:
            raise ValueError(f"{weather} test frames {len(ids)} != {exp_n}")
        for arm in ARMS:
            for seed in SEEDS:
                tag = f"{arm}_s{seed}_{weather}"
                outp = os.path.join(AUD, f"test_cm_{tag}.npz")
                if os.path.isfile(outp):
                    raise RuntimeError(f"partial output exists: {outp}")
                m, wsha = load_model(arm, seed, dev)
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
                                    weight_sha256=np.array(wsha), arm=np.array(arm),
                                    seed=np.array(seed), weather=np.array(weather))
                done.append(dict(tag=tag, n_frames=len(ids), seconds=round(dt, 2),
                                 weight_sha256=wsha, path=os.path.basename(outp)))
                print(f"[{tag}] frames={len(ids)} seconds={dt:.1f}", flush=True)
                del m
                if dev == "cuda":
                    torch.cuda.empty_cache()
    with open(lock, "w", encoding="utf-8") as f:
        json.dump(dict(status="DONE",
                       note="test inference executed exactly once; no further forward allowed",
                       groups=done, total_seconds=round(time.time() - t_start, 2),
                       iso_time=time.strftime("%Y-%m-%d %H:%M:%S")),
                  f, ensure_ascii=False, indent=2)
    print(json.dumps(dict(groups=len(done), total_seconds=round(time.time() - t_start, 2),
                          lock=lock), ensure_ascii=False, indent=2))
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
