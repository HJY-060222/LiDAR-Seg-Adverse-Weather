# -*- coding: utf-8 -*-
"""第1级-step3：snow test 评估 + 新旧主干配对比较（每配置只前向一次）。

配对设计（唯一变量=主干）：
  old_S  = P2 semantic-only(S) 臂 val-mIoU 选 epoch 的 checkpoint（LiteUNet）
  old_B  = step5 joint(B) 臂 val-AUPRC 选 epoch 的 checkpoint（LiteUNet+dec）
  new_S  = l1_02 S 臂 best（ResASPPNet，从零）
  new_Spre = l1_02 S_pre 臂 best（ResASPPNet + KITTI 预训练）
  new_B  = l1_02 B 臂 best（ResASPPNet+dec，从零）
  同一 snow test(156帧/74序列)，逐帧 valid semantic mIoU 按序列聚合后配对 bootstrap。

诚信纪律：
  - 预注册先 SHA-256 冻结；test 每配置只前向一次；val 选 epoch / 选阈值，不碰 test；
  - CI 跨零如实报「证据不足」；阴性如实报；不挑种子、不改口径；
  - 明确边界：5ch RV 信息量低于完整 3D 点云，不宣称达到 3D SOTA 的 45-55 mIoU。

用法：python l1_03_evaluate.py
"""
import os, json, time
import numpy as np
import torch
import l1_common as L
import l1_trainlib as T
import l1_model as M
from l1_data import L1Dataset, snow_splits
from torch.utils.data import DataLoader


def old_classes():
    from d3e_s1_semantic_only import SemanticOnly
    from s39_decidability_train import DecidabilityNet
    return SemanticOnly, DecidabilityNet


def pick_epoch(logp, key):
    """按 val 指标取最佳 epoch（与 P2.pick_epoch 一致）。"""
    rows = []
    with open(logp, encoding="utf-8") as f:
        head = f.readline().strip().split(",")
        for line in f:
            p = line.strip().split(",")
            if len(p) < len(head): continue
            d = dict(zip(head, p))
            rows.append((float(d[key]), int(float(d["epoch"]))))
    rows = [(v, e) for v, e in rows if np.isfinite(v)]
    if not rows:
        raise ValueError("选模指标全 nan: %s" % logp)
    return max(rows)[1]


def load_new(arm, seed, dev):
    name = "%s_s%d" % (arm, seed)
    p = os.path.join(L.RUNS, name, "best.pth")
    if not os.path.exists(p):
        raise FileNotFoundError("缺新主干 checkpoint %s" % p)
    model = (M.StrongDecidability(width=48) if arm == "B" else M.StrongSemanticOnly(width=48)).to(dev)
    try:
        sd = torch_load(p, dev)
    except Exception:
        sd = torch_load(p, dev)
    model.load_state_dict(sd, strict=True)
    model = model.to(memory_format=torch.channels_last) if dev.type == "cuda" else model
    model.eval()
    return model, p, name


def torch_load(p, dev):
    import torch
    try:
        return torch.load(p, map_location=dev, weights_only=True)
    except TypeError:
        return torch.load(p, map_location=dev)


def load_old(arm_kind, seed, dev):
    SemanticOnly, DecidabilityNet = old_classes()
    if arm_kind == "S":
        rd = os.path.join(L.ROOT, "04_runs", "semantic_only_dualmetric", "S_s%d" % seed)
        log = os.path.join(rd, "log.csv"); key = "val_semantic_miou"
        model = SemanticOnly()
    else:
        rd = os.path.join(L.ROOT, "04_runs", "ab_mask_selection", "B_s%d" % seed)
        log = os.path.join(rd, "log.csv"); key = "val_auprc"
        model = DecidabilityNet()
    ep = pick_epoch(log, key)
    p = os.path.join(rd, "epoch_%02d.pth" % ep)
    if not os.path.exists(p):
        raise FileNotFoundError("缺旧主干 checkpoint %s" % p)
    model.load_state_dict(torch_load(p, dev), strict=True)
    model = model.to(dev)
    model = model.to(memory_format=torch.channels_last) if dev.type == "cuda" else model
    model.eval()
    return model, ep, p


def seq_mean(vec, seqs):
    return np.array([np.nanmean(vec[seqs == s]) for s in np.unique(seqs)])


def main():
    rules = [
        "L1第1级评估: snow test(156帧/74序列)每配置只前向一次, val 选 epoch/阈值, 不碰 test",
        "配对: old_S(P2 S臂 LiteUNet) / old_B(step5 B臂 LiteUNet+dec) vs new_S/new_Spre/new_B(ResASPPNet)",
        "逐帧 valid semantic mIoU(19类,invalid/ignore不计) → 帧名前缀74序列聚合 → 配对 bootstrap(seed=20261221)",
        "主指标=配对 ΔmIoU 及 95%CI; CI下界<=0 标证据不足; AUPRC/mIoU_OF 同口径并列报告",
        "边界声明: 5ch RV 低于完整3D点云, 不宣称达到3D SOTA 45-55 mIoU; 阴性如实报,不挑种子",
    ]
    sha, _ = L.freeze("eval_snow_compare", rules)
    dev, amp_dtype, use_scaler, info = L.configure_gpu(prefer_bf16=True)
    L.print_gpu(info)
    sp = snow_splits()
    frames = sp["test"]
    seqs = np.array([L.seq_of_frame(f) for f in frames])
    uniq = np.unique(seqs)
    kw = L.loader_kwargs(dev, 4, workers=2)
    te = DataLoader(L1Dataset(frames), shuffle=False, **kw)
    va = DataLoader(L1Dataset(sp["val"]), shuffle=False, **L.loader_kwargs(dev, 4, workers=2))

    t0 = time.time()
    per_seed = {}
    cfgs = ("old_S", "new_S", "new_Spre", "old_B", "new_B")
    for seed in L.SEEDS:
        row = {}
        # semantic-only 三配置
        oldS, eS, _ = load_old("S", seed, dev)
        row["old_S"] = dict(epoch=eS, ev=T.eval_model(oldS, "S", te, dev, amp_dtype))
        for c, arm_name in (("new_S", "S"), ("new_Spre", "S_pre")):
            mdl, p, name = load_new(arm_name, seed, dev)
            row[c] = dict(epoch="best", run=name, ev=T.eval_model(mdl, "S", te, dev, amp_dtype))
        # joint 两配置（需 val 选 tau）
        oldB, eB, _ = load_old("B", seed, dev)
        tau_old = T.select_tau_on_val(oldB, va, dev, amp_dtype)
        row["old_B"] = dict(epoch=eB, tau=tau_old, ev=T.eval_model(oldB, "B", te, dev, amp_dtype, tau=tau_old))
        newB, _, _ = load_new("B", seed, dev)
        tau_new = T.select_tau_on_val(newB, va, dev, amp_dtype)
        row["new_B"] = dict(epoch="best", tau=tau_new, ev=T.eval_model(newB, "B", te, dev, amp_dtype, tau=tau_new))
        per_seed[seed] = row
        print("[seed%d] old_S=%.4f new_S=%.4f new_Spre=%.4f old_B=%.4f new_B=%.4f" %
              (seed, row["old_S"]["ev"]["pooled_miou"], row["new_S"]["ev"]["pooled_miou"],
               row["new_Spre"]["ev"]["pooled_miou"], row["old_B"]["ev"]["pooled_miou"],
               row["new_B"]["ev"]["pooled_miou"]), flush=True)

    def paired(a_cfg, b_cfg):
        """a - b 的逐序列配对差 + bootstrap CI；三 seed 先按序列均值平均再 bootstrap。"""
        dseq = []
        for seed in L.SEEDS:
            va_ = per_seed[seed][a_cfg]["ev"]["frames_miou"]
            vb_ = per_seed[seed][b_cfg]["ev"]["frames_miou"]
            d = seq_mean(va_, seqs) - seq_mean(vb_, seqs)
            dseq.append(d)
        D = np.nanmean(np.vstack(dseq), axis=0)
        valid = np.isfinite(D)
        ci = L.seq_boot(D[valid])
        return dict(mean=float(np.mean(D[valid])), ci95=ci, n_seq=int(valid.sum()),
                    n_pos=int((D[valid] > 0).sum()),
                    evidence="CI lower>0" if ci[0] > 0 else ("CI upper<0" if ci[1] < 0 else "CI spans 0 (insufficient)"))

    def pooled(cfg):
        return float(np.nanmean([per_seed[s][cfg]["ev"]["pooled_miou"] for s in L.SEEDS]))

    obj = dict(experiment="L1_strong_backbone_eval", prereg_sha=sha, gpu=info,
               n_test_frames=len(frames), n_seq=len(uniq), seconds=round(time.time() - t0, 1),
               pooled_miou={c: pooled(c) for c in cfgs},
               paired_delta_miou=dict(
                   new_S_minus_old_S=paired("new_S", "old_S"),
                   new_Spre_minus_old_S=paired("new_Spre", "old_S"),
                   new_Spre_minus_new_S=paired("new_Spre", "new_S"),
                   new_B_minus_old_B=paired("new_B", "old_B")),
               dec_metrics=dict(
                   old_B_auprc=float(np.nanmean([per_seed[s]["old_B"]["ev"]["auprc"] for s in L.SEEDS])),
                   new_B_auprc=float(np.nanmean([per_seed[s]["new_B"]["ev"]["auprc"] for s in L.SEEDS])),
                   old_B_miou_of=float(np.nanmean([per_seed[s]["old_B"]["ev"]["miou_of"]["miou_of"] for s in L.SEEDS])),
                   new_B_miou_of=float(np.nanmean([per_seed[s]["new_B"]["ev"]["miou_of"]["miou_of"] for s in L.SEEDS])),
                   old_B_recall05=float(np.nanmean([per_seed[s]["old_B"]["ev"]["recall05"] for s in L.SEEDS])),
                   new_B_recall05=float(np.nanmean([per_seed[s]["new_B"]["ev"]["recall05"] for s in L.SEEDS]))),
               val_selected_tau={str(s): dict(old=per_seed[s]["old_B"].get("tau"), new=per_seed[s]["new_B"].get("tau")) for s in L.SEEDS},
               boundary="5-channel range-view cannot reach 3D SOTA 45-55 mIoU; report honest absolute values; "
                        "CI spanning 0 => insufficient evidence; no seed cherry-picking",
               test_access="each_config_once_on_snow_test")
    L.jdump("l1_01_eval_compare.json", obj)
    print("\n[pooled mIoU] " + " ".join("%s=%.4f" % (c, obj["pooled_miou"][c]) for c in cfgs), flush=True)
    for k, v in obj["paired_delta_miou"].items():
        print("[%s] %+.4f CI[%+.4f,%+.4f] %s" % (k, v["mean"], v["ci95"][0], v["ci95"][1], v["evidence"]), flush=True)
    print("[dec] AUPRC old=%.4f new=%.4f | mIoU_OF old=%.4f new=%.4f" %
          (obj["dec_metrics"]["old_B_auprc"], obj["dec_metrics"]["new_B_auprc"],
           obj["dec_metrics"]["old_B_miou_of"], obj["dec_metrics"]["new_B_miou_of"]), flush=True)


if __name__ == "__main__":
    main()
