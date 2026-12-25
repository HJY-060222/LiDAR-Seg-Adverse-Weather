# -*- coding: utf-8 -*-
"""S3-4 WADS 全新盲测一次性确认（T1 主模型，先冻结 lock 再只评一次）。

严格遵循 s3_1_protocol_freeze.py 生成的 wads_new_split_lock_s26.json（seed=20261224）：
  - --export：用 T1（new_Spre + 冻结 head，三 seed）与同一语义底图派生的
    msp/entropy/maxlogit/energy 及 range-view DSOR 前向 WADS 可用序列，导出
    wads_T1_points.npz（schema 与 u_00_export_wads.py 同构）。
  - --eval：读取上述缓存与锁文件，只在 calibration 半冻结 tau（FPR5% 工作点）与
    best 零训练基线，然后只对全新 confirmation 半评估一次；输出三档判定，
    阴性/CI 跨零如实报，绝不换种子重划或调阈值硬凑。

诚信纪律：
  - 前置断言：lock 文件存在且 sha256 自洽；confirmation 非空且有 active-snow 正例；
  - 只评估一次（结果写 s3_4_wads_confirm.json，已存在则拒绝重复评估除非 --force）；
  - 边界：WADS active-snow110 != STF invalid20，属外部标签映射压力测试。

用法：python s3_4_wads_blind_confirm.py --export
      python s3_4_wads_blind_confirm.py --eval
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import s26_common as X

sys.path.insert(0, os.path.join(X.CODE, "step22_l1_backbone"))
from l1_model import StrongSemanticOnly                              # noqa: E402
from l1_common import geometry_channels_fast, geo_of                # noqa: E402
from s3_2_t1_decoupled_train import load_frozen_backbone, RUNS_T1    # noqa: E402
from s3_3_t2t3_export import load_head, baselines_from_seg           # noqa: E402
import u_common as U                                                  # noqa: E402
from rv_experiment import geometry_channels                           # noqa: E402

LOCK_PATH = os.path.join(X.ARCHIVE, "wads_new_split_lock_s26.json")
CACHE_PATH = os.path.join(X.OUT, "wads_T1_points.npz")
ZT = ("msp", "entropy", "maxlogit", "energy", "dsor")


def dsor_rv(rv, mu_g, sd_g):
    """与 u_00_export_wads.dsor_rv 逐行同源（mu_g/sd_g 来自 snow val，不接触 WADS 标签）。"""
    m = rv["mask"].astype(bool)
    dens = F.avg_pool2d(torch.from_numpy(m[None, None].astype(np.float32)), 5, 1, 2)[0, 0].numpy()
    rng = np.asarray(rv["range"], float)
    mu_k = 1.0 / np.maximum(dens[m], 1e-6)
    theta = 1.0 * (mu_g + 1.0 * sd_g) * np.maximum(rng[m], 1e-3)
    return (mu_k / np.maximum(theta, 1e-9)).astype(np.float32)


def export_wads_t1():
    if not os.path.exists(LOCK_PATH):
        raise FileNotFoundError("缺 WADS 新盲测锁 %s；请先跑 s3_1_protocol_freeze.py" % LOCK_PATH)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    seeds = X.SEEDS
    backbones, heads = {}, {}
    for s in seeds:
        bb, _, _ = load_frozen_backbone(s, dev)
        backbones[s] = bb
        heads[s] = load_head(s, dev)
    mu_g, sd_g = U.dsor_stats()
    frames = U.wads_seq_frames()
    assert frames, "WADS rangeview 无可用序列"
    buf = {k: [] for k in (["q_s%d" % s for s in seeds]
                           + ["msp_s42", "entropy_s42", "maxlogit_s42", "energy_s42",
                              "dsor", "y_active", "y_accum", "seq", "frame"])}
    t0 = time.time()
    for si, (seq_id, sname, flist) in enumerate(frames):
        for fid in flist:
            z = np.load(os.path.join(U.WADS_RV, sname, fid + ".npz"), allow_pickle=False)
            m = z["mask"].astype(bool)
            if m.sum() == 0:
                continue
            raw = (np.asarray(z["label"]) & 0xFFFF)
            x5 = torch.from_numpy(geometry_channels(z))[None].to(dev)
            geo = geo_of(x5)
            x5c = x5.to(memory_format=torch.channels_last) if dev.type == "cuda" else x5
            with torch.no_grad():
                seg42 = backbones[42](x5c, None).float()
                msp, ent, mx, en = baselines_from_seg(seg42)
                for k, t in (("msp_s42", msp), ("entropy_s42", ent),
                             ("maxlogit_s42", mx), ("energy_s42", en)):
                    buf[k].append(t[0][m].cpu().numpy().astype(np.float32))
                for s in seeds:
                    seg = backbones[s](x5c, None).float()
                    dec = heads[s](seg, geo)
                    q = torch.softmax(dec.float(), 1)[0, 1]
                    buf["q_s%d" % s].append(q[m].cpu().numpy().astype(np.float32))
            buf["dsor"].append(dsor_rv(z, mu_g, sd_g))
            buf["y_active"].append((raw[m] == U.ACTIVE).astype(np.int8))
            buf["y_accum"].append((raw[m] == U.ACCUM).astype(np.int8))
            buf["seq"].append(np.full(int(m.sum()), seq_id, dtype=np.int16))
            buf["frame"].append(np.full(int(m.sum()), len(buf["seq"]) - 1, dtype=np.int32))
        if (si + 1) % 5 == 0:
            print("  WADS T1 forward %d/%d (%.0fs)" % (si + 1, len(frames), time.time() - t0), flush=True)
    out = {k: np.concatenate(v) for k, v in buf.items()}
    n = len(out["y_active"])
    for k, v in out.items():
        assert len(v) == n, "字段 %s 长度 %d != %d" % (k, len(v), n)
    out["n"] = np.array(n, dtype=np.int64)
    out["n_seq"] = np.array(len(frames), dtype=np.int16)
    out["seq_names"] = np.array([s for (_, s, _) in frames])
    os.makedirs(X.OUT, exist_ok=True)
    np.savez_compressed(CACHE_PATH, **out)
    X.jdump("s3_4_wads_export_meta.json", dict(n_points=n, n_seq=len(frames),
            active=int(out["y_active"].sum()), accum=int(out["y_accum"].sum()),
            source="T1(new_Spre + frozen head, 3 seeds)", lock=os.path.basename(LOCK_PATH)))
    print("S3-4 export 完成 -> %s | n=%d | active=%d | accum=%d"
          % (CACHE_PATH, n, int(out["y_active"].sum()), int(out["y_accum"].sum())))


def eval_blind_confirm():
    out_path = os.path.join(X.OUT, "s3_4_wads_confirm.json")
    if os.path.exists(out_path):
        raise SystemExit("confirmation 已评估过，拒绝重复评估（防 p-hacking）；如需重跑请先人工核实并删除 %s" % out_path)
    lock = json.load(open(LOCK_PATH, encoding="utf-8"))
    assert lock["sha256"] == X._sha({k: v for k, v in lock.items() if k != "sha256"}), "lock 哈希不自洽"
    d = dict(np.load(CACHE_PATH, allow_pickle=False))
    seq = d["seq"].astype(np.int64)
    y_act = d["y_active"].astype(bool)
    y_acc = d["y_accum"].astype(bool)
    cal = set(lock["calibration_seqs"]); conf = set(lock["confirmation_seqs"])
    if not conf:
        raise SystemExit("confirmation 序列为空：拒绝独立确认")
    mc, mt = np.isin(seq, list(cal)), np.isin(seq, list(conf))
    assert mc.any() and mt.any(), "calibration/confirmation 掩码为空"
    assert (y_act[mt]).sum() > 0, "confirmation 无 active-snow 正例，无法评 AUPRC"
    X.require_cache_keys(d, ["q_s%d" % s for s in X.SEEDS] + ["dsor", "y_active", "y_accum"], "S3-4")

    Q = X.qmean(d, "q")
    _, tau = U.recall_at_fpr(Q[mc], y_act[mc], 0.05)
    assert tau is not None, "calibration 负例不足，无法冻结 tau"
    def score_of(nm):
        return d["dsor"].astype(float) if nm == "dsor" else d[nm + "_s42"].astype(float)

    # calibration 预选 best 零训练基线：分数与标签都必须按 mc 切片，长度一致
    cal_ap = {nm: U.auprc_binary(y_act[mc], score_of(nm)[mc]) for nm in ZT}
    best = max(ZT, key=lambda k: cal_ap[k])
    score_best = score_of(best)

    ap_l = U.auprc_binary(y_act[mt], Q[mt])
    ap_b = U.auprc_binary(y_act[mt], score_best[mt])
    rec_l, thr_l = U.recall_at_fpr(Q[mt], y_act[mt], 0.05)
    prec_l, _ = U.precision_at_thr(Q[mt], y_act[mt], thr_l) if thr_l is not None else (None, None)
    rec_b, _ = U.recall_at_fpr(score_best[mt], y_act[mt], 0.05)
    acc_rec = float((Q[mt & y_acc] >= thr_l).mean()) if thr_l is not None else None
    ps_l = U.per_seq_auprc(y_act[mt], Q[mt], seq[mt])
    ps_b = U.per_seq_auprc(y_act[mt], score_best[mt], seq[mt])
    paired = U.seq_paired_ci(ps_l, ps_b)
    delta = ap_l - ap_b
    lo, hi = paired["ci95"]
    grade = "stat_and_engineering" if (lo > 0 and delta >= 0.05) else ("stat_only" if lo > 0 else "negative")
    obj = dict(experiment="s3_4_wads_blind_confirm", model="T1", lock_sha256=lock["sha256"],
               split_seed=X.NEW_WADS_SPLIT_SEED, n_cal=int(mc.sum()), n_conf=int(mt.sum()),
               n_conf_positive=int(y_act[mt].sum()), n_conf_seq=len(conf),
               tau_frozen_on_calibration=tau, best_zt_calibration=best, calibration_auprc=cal_ap,
               main_endpoint=dict(learned_auprc=ap_l, best_zt_auprc=ap_b, delta_auprc=delta,
                                  paired_seq=paired, recall_at_fpr005=rec_l,
                                  precision_at_fpr005=prec_l, best_zt_recall_at_fpr005=rec_b),
               accumulated_recall_separate=acc_rec,
               decision=dict(grade=grade, rule="CI下界>0且Δ>=0.05→统计+工程; CI下界>0→仅统计; 否则阴性(收窄,不追增益)"),
               boundary="WADS active-snow110 != STF invalid20; 外部标签映射压力测试; 无论结果正负如实报")
    X.jdump("s3_4_wads_confirm.json", obj)
    print("S3-4 evaluation 完成 -> grade=%s | ΔAUPRC=%+.4f CI=[%+.4f,%+.4f]"
          % (grade, delta, lo, hi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    X.arg_root()
    if not (a.export or a.eval):
        ap.error("需 --export 或 --eval")
    if a.export:
        export_wads_t1()
    if a.eval:
        eval_blind_confirm()


if __name__ == "__main__":
    main()
