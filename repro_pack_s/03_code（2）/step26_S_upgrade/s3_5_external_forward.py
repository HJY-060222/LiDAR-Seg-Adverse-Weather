# -*- coding: utf-8 -*-
"""S3-5 外部/跨域纯前向对齐（统一主模型 T1 口径，零训练，纯推理挂机）。

动机：换 T1 为主模型后，正文所有外部/跨域结果应统一由 T1 的前向产生，避免
"4.3 是解耦头、4.11 是联合头"的口径分裂。本脚本用 T1（new_Spre + 冻结 head，
三 seed 平均 q）在以下外部/跨域集上做纯前向推理并报告 AUPRC / mIoU_OF / prevalence：
  - Snowy Scenes（物理雪花标注 stress test，label 28→invalid20）；
  - 跨天气单向外推（雪天 T1 头 → dense_fog / light_fog / rain 的 test 集，
    只前向 + 用雪天 val 冻结的阈值外推，不训练雾/雨模型；rain 无 invalid 点则不作 AUPRC 结论）。

诚信纪律：
  - 阈值只在各自 val / 雪天 val 冻结，test 每配置只前向一次；
  - 报告正样本 prevalence、序列级 CI（可评时）、缺失类与排除帧说明；
  - 负结果（如累积雪/跨天气失败）如实报，不包装成成功；
  - 不复用旧 confirmation 序列当作新主模型的独立确认（独立确认见 s3_4）。

用法：python s3_5_external_forward.py --target snowyscenes
      python s3_5_external_forward.py --target crossweather
"""
import os
import sys
import json
import argparse
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import s26_common as X

sys.path.insert(0, os.path.join(X.CODE, "step22_l1_backbone"))
sys.path.insert(0, os.path.join(X.CODE, "step24_l2_external"))
from l1_model import StrongSemanticOnly                                 # noqa: E402
from l1_common import geometry_channels_fast, geo_of, miou_of_cm, miou_of_from_cm, closedloop_pred  # noqa: E402
from s3_2_t1_decoupled_train import load_frozen_backbone, RUNS_T1       # noqa: E402
from s3_3_t2t3_export import load_head                                  # noqa: E402
import l2_common as L2                                                  # noqa: E402
from l2_data import frame_list                                           # noqa: E402


class UniformDataset(Dataset):
    """统一 5ch range-view 帧读取：snowyscenes 用 l2_common path，天气用 RV/{weather}/。"""
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        z = np.load(self.paths[i], allow_pickle=False)
        x5 = torch.from_numpy(geometry_channels_fast(z))
        m = z["mask"].astype(bool)
        y = z["label"].astype(np.int64)
        valid = m & (y >= 1) & (y <= 19)
        invalid = m & (y == L2.INVALID_ID)
        seg_t = np.where(valid, y, 0).astype(np.int64)
        return (x5, torch.from_numpy(seg_t), torch.from_numpy(invalid),
                torch.from_numpy(m), torch.from_numpy(valid))


def load_t1(seed, dev):
    bb, _, _ = load_frozen_backbone(seed, dev)
    return bb, load_head(seed, dev)


def forward_scores(bb, head, loader, dev, amp_dtype):
    """导出逐帧 (q, pred, y, seq_frame) 平面数组，供 AUPRC / mIoU_OF 统计。"""
    qs, preds, ys, fids = [], [], [], []
    with torch.no_grad():
        for fi, (x5, seg_t, inv, m, val) in enumerate(loader):
            x5 = x5.to(dev)
            x5c = x5.to(memory_format=torch.channels_last) if dev.type == "cuda" else x5
            with torch.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
                seg = bb(x5c, None).float()
                dec = head(seg, geo_of(x5))
            q = torch.softmax(dec.float(), 1)[:, 1].cpu().numpy()
            pred = seg.float()[:, 1:20].argmax(1).cpu().numpy() + 1
            for b in range(x5.shape[0]):
                keep = (val[b].numpy() | inv[b].numpy())
                if not keep.any():
                    continue
                y = np.where(inv[b].numpy()[keep], 20, seg_t[b].numpy()[keep]).astype(np.int64)
                qs.append(q[b][keep].astype(np.float32))
                preds.append(pred[b][keep].astype(np.int16))
                ys.append(y)
                fids.append(np.full(int(keep.sum()), fi + b, dtype=np.int32))
    return dict(q=np.concatenate(qs), pred=np.concatenate(preds),
                y=np.concatenate(ys), frame=np.concatenate(fids))


def auprc(y01, s):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(np.asarray(y01, dtype=np.int64), np.asarray(s, float))) if np.asarray(y01).sum() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=("snowyscenes", "crossweather"), required=True)
    ap.add_argument("--tau", type=float, default=None, help="雪天 val 冻结阈值（跨天气外推用）；缺省则仅报 AUPRC")
    ap.add_argument("--out-name", default=None)
    a = ap.parse_args()
    X.arg_root()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    models = {s: load_t1(s, dev) for s in X.SEEDS}
    dl_kw = dict(batch_size=4, shuffle=False, num_workers=2, pin_memory=(dev.type == "cuda"))

    if a.target == "snowyscenes":
        paths = frame_list("test")
        paths = [os.path.join(L2.OUT_RV, "test", f + ".npz") for f in paths]
        if not paths:
            raise FileNotFoundError("Snowy Scenes test 投影缓存为空（请先跑 step24_l2_external/l2_01_project.py）")
        loader = DataLoader(UniformDataset(paths), **dl_kw)
        per = {s: forward_scores(*models[s], loader, dev, amp_dtype) for s in X.SEEDS}
        y = per[X.SEEDS[0]]["y"]
        Q = X.q3(np.stack([per[s]["q"] for s in X.SEEDS]))
        ap_v = auprc((y == 20), Q)
        prevalence = float((y == 20).mean())
        miou = None
        if a.tau is not None:
            cm = miou_of_cm(y, closedloop_pred(Q, per[X.SEEDS[0]]["pred"], a.tau))
            miou = miou_of_from_cm(cm)
        obj = dict(experiment="s3_5_external_forward", target="SnowyScenes", model="T1",
                   n_points=int(len(y)), n_frames=len(paths),
                   positive_prevalence=prevalence, auprc=ap_v,
                   miou_of_at_tau=miou, tau=a.tau,
                   missing_classes="见 l2 标签映射（Snowy Scenes 缺 4 类）",
                   boundary="物理雪花真值 != STF invalid20; label-mapping stress test, 非语义可判定性终测")
        X.jdump(a.out_name or "s3_5_snowyscenes_T1.json", obj)
        print("S3-5 SnowyScenes T1 完成 -> AUPRC=%s prevalence=%.4f" % (ap_v, prevalence))
    else:
        res = {}
        for w in ("dense_fog", "light_fog", "rain"):
            wd = os.path.join(X.RV, w)
            sp = json.load(open(os.path.join(X.SPLITS, "%s_split.json" % w), encoding="utf-8"))
            paths = [os.path.join(wd, str(f) + ".npz") for f in sp.get("test", [])]
            if not paths:
                res[w] = "not_found"; continue
            loader = DataLoader(UniformDataset(paths), **dl_kw)
            per = {s: forward_scores(*models[s], loader, dev, amp_dtype) for s in X.SEEDS}
            y = per[X.SEEDS[0]]["y"]
            Q = X.q3(np.stack([per[s]["q"] for s in X.SEEDS]))
            n_inv = int((y == 20).sum())
            res[w] = dict(n_points=int(len(y)), n_invalid=n_inv,
                          positive_prevalence=float(n_inv / max(len(y), 1)),
                          auprc=auprc((y == 20), Q) if n_inv > 0 else None,
                          note="无 invalid 点, 不作 AUPRC 结论" if n_inv == 0 else
                               ("雪天头零样本外推, 用雪天 val 冻结阈值 tau=%s" % a.tau))
        obj = dict(experiment="s3_5_external_forward", target="crossweather_unidirectional", model="T1",
                   tau=a.tau, results=res,
                   boundary="雪→雾/雨单向零样本外推; 完整 6 格矩阵(需在雾/雨上分别训练)在轻量骨干上的结果见 SI")
        X.jdump(a.out_name or "s3_5_crossweather_T1.json", obj)
        print("S3-5 crossweather T1 完成 ->", {k: (v.get("auprc") if isinstance(v, dict) else v) for k, v in res.items()})


if __name__ == "__main__":
    main()
