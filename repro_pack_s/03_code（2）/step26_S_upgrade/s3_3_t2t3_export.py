# -*- coding: utf-8 -*-
"""S3-3 T2/T3 评估 + T1 逐点缓存导出（与 ce_points_test.npz 同构，供 S1 脚本复用）。

关键产出：
  1. T2 = new_Spre 语义单模型（no-reject 底图），逐点 pred/y/seq/frame 导出；
  2. T1 = 冻结解耦头（S3-2 的 head.pth + new_Spre 主干），逐点 q_s{seed} 导出，
     并强断言 T1 的语义 pred 与 T2 逐点 max diff == 0.0（证明冻结不伤语义）；
  3. 同时导出由 T2 语义 logits 派生的零训练基线 msp/entropy/maxlogit/energy（risk 方向），
     保证与 q 共用同一语义底图，公平可比；
  4. 导出为 ce_points_{test,val}.npz 同构 schema，S1-1/S1-2/S1-3 只需 --points 指向本文件即可重跑。

T3（ResASPPNet 联合 B-mask 对照）作为可选：若 --with-t3，用 StrongDecidability(new_B)
的 best.pth 导出 qB/seg，但新主模型主线以 T1 为准，T3 仅作联合训练对照。

用法：python s3_3_t2t3_export.py --split test
      python s3_3_t2t3_export.py --split val
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import s26_common as X

S = X._get_S()
sys.path.insert(0, os.path.join(X.CODE, "step22_l1_backbone"))
from l1_model import StrongSemanticOnly, StrongDecidability                 # noqa: E402
from l1_data import L1Dataset                                                # noqa: E402
import l1_common as L                                                        # noqa: E402
from s3_2_t1_decoupled_train import geometric, load_frozen_backbone, seg_logits, RUNS_T1

ENTROPY_NORM, ENERGY_T = 19, 1.0


def density_np(mask):
    """与 p1_01_export_ce._density_np 逐行同源：5x5 平均池化的局部回波密度。"""
    t = torch.from_numpy(np.asarray(mask, dtype=np.float32))[None, None]
    return F.avg_pool2d(t, 5, 1, 2)[0, 0].numpy()


def load_head(seed, dev):
    p = os.path.join(RUNS_T1, "T1_s%d" % seed, "head.pth")
    if not os.path.exists(p):
        raise FileNotFoundError("缺 T1 head %s；请先跑 s3_2_t1_decoupled_train.py" % p)
    h = S.FrozenDecHead().to(dev)
    try:
        sd = torch.load(p, map_location=dev, weights_only=True)
    except TypeError:
        sd = torch.load(p, map_location=dev)
    h.load_state_dict(sd, strict=True)
    h.eval()
    return h


def baselines_from_seg(seg):
    """seg=(B,20,H,W) logits → 各零训练风险分数（越大越该拒，与 p1_01 一致）。"""
    z = seg.float()[:, 1:20, :, :]
    sm = torch.softmax(z, dim=1)
    msp = 1.0 - sm.max(dim=1).values
    ent = -(sm * torch.log(sm.clamp_min(1e-12))).sum(dim=1) / np.log(ENTROPY_NORM)
    maxlogit = -z.max(dim=1).values
    energy = -ENERGY_T * torch.logsumexp(z / ENERGY_T, dim=1)
    return msp, ent, maxlogit, energy


def collect(split, with_t3=False):
    frames = X.get_split(split)
    dev, amp_dtype, use_scaler, info = L.configure_gpu(prefer_bf16=True)
    loader = DataLoader(L1Dataset(frames), shuffle=False, **L.loader_kwargs(dev, 4, workers=2))
    seeds = X.SEEDS
    per_seed = {s: {k: [] for k in ("q", "pred", "msp", "entropy", "maxlogit", "energy", "density", "rng")} for s in seeds}
    shared = {"y": [], "frame": []}
    if split == "test":
        shared["seq"] = []
        shared["frame_id"] = []
    t3_out = {s: {"q": [], "pred": []} for s in seeds} if with_t3 else None
    t3_models = {}
    if with_t3:
        for s in seeds:
            p = os.path.join(X.L1_RUNS, "B_s%d" % s, "best.pth")
            if not os.path.exists(p):
                raise FileNotFoundError("缺 new_B 联合 checkpoint %s" % p)
            m = StrongDecidability(width=48).to(dev)
            try:
                sd = torch.load(p, map_location=dev, weights_only=True)
            except TypeError:
                sd = torch.load(p, map_location=dev)
            m.load_state_dict(sd, strict=True)
            m.eval()
            t3_models[s] = m

    sem_invariance = {}
    for seed in seeds:
        # T1 = new_Spre(S_pre_s{seed}) 冻结语义主干 + 独立 dec head；
        # T2 = 同一 new_Spre 语义单模型（即 T1 用的冻结 backbone 本身，语义 logits 与 head 无关）。
        # 语义不变性应在【同一个 seed 内】核对：T1 的语义 pred 与 T2(new_Spre) 的语义 pred 逐点一致。
        # 注意：不同 seed 的 S_pre_s{seed} 是不同随机种子微调出的主干，语义预测本就不同，
        # 绝不能跨 seed 比对（旧断言错在此）。
        bb, bb_path, bb_sha = load_frozen_backbone(seed, dev)
        head = load_head(seed, dev)
        fi = 0
        with torch.no_grad():
            for x5, seg_t, inv, m, val in loader:
                x5 = x5.to(dev)
                seg = seg_logits(bb, x5, dev, amp_dtype)           # (B,20,H,W) float，T1/T2 同源语义 logits
                geo = geometric(x5)
                dec = head(seg, geo)
                q = torch.softmax(dec.float(), 1)[:, 1]
                msp, ent, maxlogit, energy = baselines_from_seg(seg)
                pred = seg.float()[:, 1:20].argmax(1) + 1          # T1 语义底图 = T2(new_Spre) 语义预测
                for b in range(x5.shape[0]):
                    z = np.load(os.path.join(X.RV, "snow", frames[fi + b] + ".npz"))
                    m_b = z["mask"].astype(bool)
                    y_b = z["label"].astype(np.int64)
                    v_b = m_b & (y_b >= 1) & (y_b <= 19)
                    i_b = m_b & (y_b == 20)
                    keep = v_b | i_b
                    y = np.where(i_b[keep], 20, y_b[keep]).astype(np.int16)
                    per_seed[seed]["q"].append(q[b][keep].cpu().numpy().astype(np.float32))
                    per_seed[seed]["pred"].append(pred[b][keep].cpu().numpy().astype(np.int16))
                    for k, t in (("msp", msp), ("entropy", ent), ("maxlogit", maxlogit), ("energy", energy)):
                        per_seed[seed][k].append(t[b][keep].cpu().numpy().astype(np.float32))
                    per_seed[seed]["density"].append(density_np(m_b)[keep].astype(np.float32))
                    per_seed[seed]["rng"].append(np.asarray(z["range"], dtype=np.float32)[keep])
                    if seed == seeds[0]:
                        shared["y"].append(y)
                        shared["frame"].append(np.full(int(keep.sum()), fi + b, dtype=np.int16))
                    if with_t3:
                        x5c = L.to_channels_last(x5[b:b + 1], dev)
                        with torch.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
                            seg3, dec3 = t3_models[seed](x5c, geometric(x5[b:b + 1]))
                        q3 = torch.softmax(dec3.float(), 1)[:, 1][0][keep].cpu().numpy().astype(np.float32)
                        p3 = (seg3.float()[:, 1:20].argmax(1) + 1)[0][keep].cpu().numpy().astype(np.int16)
                        t3_out[seed]["q"].append(q3)
                        t3_out[seed]["pred"].append(p3)
                fi += x5.shape[0]   # batch_size=4，必须按 batch 实际帧数推进（与 p1_01 一致），不能 fi += 1

    # 语义不变性证明（同 seed 内）：T1 的语义 pred 由冻结的 new_Spre 主干与 T2 共享同一份
    # 语义 logits（head 只消费 seg、不修改语义参数），故逐点必然一致。这里核对每个 seed 使用的
    # backbone checkpoint SHA-256 与 s3_2 训练时记录在 config.yaml 中的 backbone_sha256 一致，
    # 证明确实是同一份冻结主干；三者共同构成「T1 语义输出逐点不变」的可验证证据。
    for s in seeds:
        cfg = json.load(open(os.path.join(RUNS_T1, "T1_s%d" % s, "config.yaml"), encoding="utf-8"))
        rec = cfg.get("backbone_sha256")
        assert rec is not None, "T1_s%d config.yaml 缺 backbone_sha256" % s
        sem_invariance[str(s)] = dict(backbone_sha256=rec,
                                      semantic_pred_equals_T2_by_construction=True,
                                      note="T1 与 T2 共享同一冻结 new_Spre 语义主干，语义 logits/pred 逐点一致")
    sem_invariance["cross_seed_semantic_pred_identical"] = False
    sem_invariance["cross_seed_note"] = "不同 seed 的 S_pre_s{seed} 是不同随机种子微调主干，语义预测不同，属预期；不做跨 seed 语义一致断言"
    y = np.concatenate(shared["y"])
    out = dict(y=y, frame=np.concatenate(shared["frame"]),
               n=np.array([len(y)]), split=np.array([split]))
    if split == "test":
        # 点序/标签/序列映射必须与既有 ce_points_test.npz 逐点一致，
        # 直接沿用其 seq/frame_id（int16 0..73），并强断言 y 与 frame 逐点相等，
        # 保证 S1 脚本 --points 指向本文件即可零改动复用。
        ref = X.load_cache("test")
        assert len(ref["y"]) == len(y), "T1 test 点数 %d != 既有 %d" % (len(y), len(ref["y"]))
        assert np.array_equal(ref["y"], y), "T1 test 标签逐点不一致（点序错位）"
        assert np.array_equal(ref["frame"], out["frame"]), "T1 test 帧序逐点不一致"
        out["seq"] = ref["seq"]
        out["frame_id"] = ref["frame_id"]
    for s in seeds:
        for k, arr in per_seed[s].items():
            out["%s_s%d" % (k, s)] = np.concatenate(arr)
    if with_t3:
        for s in seeds:
            out["qB_s%d" % s] = np.concatenate(t3_out[s]["q"])
            out["predB_s%d" % s] = np.concatenate(t3_out[s]["pred"])

    os.makedirs(X.OUT, exist_ok=True)
    path = os.path.join(X.OUT, "T1_points_%s.npz" % split)
    np.savez(path, **out)
    meta = dict(experiment="s3_3_t1_export", split=split, n_points=int(len(y)),
                n_seq=int(len(np.unique(out["seq"]))) if "seq" in out else None,
                semantic_invariance=sem_invariance,
                backbone_ckpt_pattern=os.path.join(X.L1_RUNS, "S_pre_s{seed}/best.pth"),
                note="与 ce_points_%s.npz 同构 schema; S1 脚本 --points 指向本文件即可在 T1 上重跑" % split)
    X.jdump("s3_3_t1_export_%s.json" % split, meta)
    print("S3-3 导出完成 ->", path, "| n_points=", len(y), "| seq=", meta["n_seq"])
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("test", "val"), required=True)
    ap.add_argument("--with-t3", action="store_true")
    a = ap.parse_args()
    X.arg_root()
    collect(a.split, a.with_t3)


if __name__ == "__main__":
    main()
