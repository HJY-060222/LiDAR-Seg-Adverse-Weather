# -*- coding: utf-8 -*-
"""方向七正式预算确认（唯一有稳健机制信号的方向，从先导升级为正式证据）。

修正先导的全部设计漏洞：
  - 正式预算：460 train帧 / 78 val帧 / 156 test帧（先导是25/15/15）；
  - EPOCHS=50, PATIENCE=10（先导6/3，恰好停在延迟收敛谷底）；
  - 用**全局池化AUPRC**选模（与主线s55口径一致；先导用逐帧宏平均噪声大）；
  - 四组真不同对照：baseline / occ_only / mtl(标签打乱) / ray_joint(几何一致)；
  - 固定种子42、123（先导只42）；test只评冻结checkpoint一次。

输出：05_results/d7_formal_confirm.json
用法：
  python d7_formal_confirm.py --seed 42
  python d7_formal_confirm.py --seed 123
  python d7_formal_confirm.py --summarize
"""
import os, sys, json, argparse, copy
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ROOT = os.environ.get("EXP_ROOT", os.environ.get("PROJECT_ROOT", os.path.dirname(HERE)))
from rv_experiment import geometry_channels
from s39_decidability_train import DecidabilityNet

DEV = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS, PATIENCE, BATCH, LR = 50, 10, 4, 1e-3
OUT = os.path.join(ROOT, "05_results", "d7_formal_confirm.json")
SPLIT = os.path.join(ROOT, "02_processed", "splits", "snow_split.json")
RV = os.path.join(ROOT, "02_processed", "rangeview", "snow")


def occ_targets(m, mode, seed):
    m = m.astype(bool); H, W = m.shape
    occ = np.full((H, W), -1.0, np.float32)
    for i in range(H):
        idx = np.where(m[i])[0]
        if len(idx) < 2: continue
        occ[i, idx] = 1.0
        for a, b in zip(idx[:-1], idx[1:]):
            if b - a > 1: occ[i, a+1:b] = 0.0
    if mode == "shuffle":
        rng = np.random.RandomState(seed)
        mk = occ >= 0
        occ[mk] = rng.permutation(occ[mk])
    return occ


class OccNet(nn.Module):
    def __init__(self, cfg):
        super().__init__(); self.cfg = cfg
        self.base = DecidabilityNet()
        self.occ = nn.Conv2d(22, 1, 1) if cfg != "baseline" else None
    def forward(self, x, geo):
        seg, dec = self.base(x, geo)
        o = self.occ(torch.cat([seg.float(), geo], 1)) if self.occ is not None else None
        return seg, dec, o


class DS(torch.utils.data.Dataset):
    def __init__(self, frames, occ_by_fid):
        self.frames = frames; self.occ = occ_by_fid
    def __len__(self): return len(self.frames)
    def __getitem__(self, i):
        fid = self.frames[i]; z = np.load(os.path.join(RV, fid + ".npz"))
        x5 = geometry_channels(z); m = z["mask"].astype(bool); y = z["label"].astype(np.int64)
        valid = m & (y>=1) & (y<=19); inv = m & (y==20)
        return (torch.from_numpy(x5.astype(np.float32)),
                torch.from_numpy(np.where(valid,y,0).astype(np.int64)),
                torch.from_numpy(inv.astype(np.float32)),
                torch.from_numpy(valid.astype(np.float32)),
                torch.from_numpy(self.occ[fid]))


def prep(frames, occ_mode, seed):
    occ = {}
    for fid in frames:
        z = np.load(os.path.join(RV, fid + ".npz"))
        occ[fid] = occ_targets(z["mask"], occ_mode, seed)
    return occ


def pooled_ap(model, loader):
    """全局池化AUPRC（与s55主指标口径一致）。"""
    model.eval(); S, Y = [], []
    with torch.no_grad():
        for x5, seg_t, inv, valid, occ in loader:
            x5 = x5.to(DEV)
            with torch.cuda.amp.autocast(enabled=(DEV=="cuda")):
                _, dec, _ = model(x5, geo_of(x5))
            p = torch.softmax(dec.float(), 1)[:, 1]
            y = inv.bool(); keep = valid.bool() | y
            S.append(p[keep].cpu().numpy()); Y.append(y[keep].cpu().numpy())
    s = np.concatenate(S); y = np.concatenate(Y)
    return float(average_precision_score(y, s)) if y.sum() else float("nan")


def geo_of(x5):
    r = torch.expm1(x5[:, 0].float() * np.log(81.0)).clamp(min=0.0)
    dens = F.avg_pool2d((x5[:, 3:4] > 0).float(), 3, 1, 1)
    return torch.cat([r.unsqueeze(1), dens], 1)


def train_cfg(cfg, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    sp = json.load(open(SPLIT, encoding="utf-8"))
    occ_mode = "shuffle" if cfg=="mtl" else ("geom" if cfg in ("occ_only","ray_joint") else "none")
    dl_tr = DataLoader(DS(sp["train"], prep(sp["train"], occ_mode, seed)), batch_size=BATCH, shuffle=True, num_workers=0)
    dl_va = DataLoader(DS(sp["val"], prep(sp["val"], "none", seed)), batch_size=BATCH, shuffle=False, num_workers=0)
    dl_te = DataLoader(DS(sp["test"], prep(sp["test"], "none", seed)), batch_size=BATCH, shuffle=False, num_workers=0)
    net = OccNet(cfg).to(DEV); opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    best, bad, bep, bsd = -1.0, 0, -1, None
    for ep in range(EPOCHS):
        net.train()
        for x5, seg_t, inv, valid, occ in dl_tr:
            x5,seg_t,inv,valid,occ = [t.to(DEV) for t in (x5,seg_t,inv,valid,occ)]
            with torch.cuda.amp.autocast(enabled=(DEV=="cuda")):
                seg,dec,o = net(x5, geo_of(x5))
                sv=valid.float()
                l_seg=(F.cross_entropy(seg,seg_t,reduction="none")*sv).sum()/sv.sum().clamp(min=1)
                mf=(valid+inv).clamp(0,1)
                l_dec=(F.binary_cross_entropy_with_logits(dec[:,1],inv,reduction="none")*mf).sum()/mf.sum().clamp(min=1)
                loss=l_seg+l_dec
                if cfg in ("occ_only","mtl","ray_joint"):
                    w=(occ>=0).float()
                    lo=(F.binary_cross_entropy_with_logits(o[:,0],(occ>0.5).float(),reduction="none")*w).sum()/w.sum().clamp(min=1)
                    loss=loss+lo
                if cfg=="occ_only":   # 无dec监督，机制对照
                    loss=loss-l_dec
            opt.zero_grad(); loss.backward(); opt.step()
        v=pooled_ap(net,dl_va)
        if v==v and v>best: best,bad,bep=v,0,ep; bsd=copy.deepcopy(net.state_dict())
        else:
            bad+=1
            if bad>=PATIENCE: break
    if bsd is not None: net.load_state_dict(bsd)
    return dict(best_val_auprc=round(best,4), test_auprc=round(pooled_ap(net,dl_te),4), best_epoch=bep)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,choices=[42,123])
    ap.add_argument("--summarize",action="store_true")
    args=ap.parse_args()
    if args.summarize:
        if not os.path.exists(OUT): print("无结果文件"); return
        d=json.load(open(OUT,encoding="utf-8"))
        for sd,r in d.items():
            rows=r["rows"]
            cond=dict(ray_gt_baseline=rows["ray_joint"]["best_val_auprc"]>rows["baseline"]["best_val_auprc"],
                      ray_gt_mtl=rows["ray_joint"]["best_val_auprc"]>rows["mtl"]["best_val_auprc"],
                      test_consistent=rows["ray_joint"]["test_auprc"]>rows["baseline"]["test_auprc"])
            print(f"seed{sd}: {json.dumps(rows,ensure_ascii=False)}")
            print(f"  val GO条件={cond['ray_gt_baseline'] and cond['ray_gt_mtl']}, test复现={cond['test_consistent']}")
        return
    data=json.load(open(OUT,encoding="utf-8")) if os.path.exists(OUT) else {}
    rows={}
    for cfg in ("baseline","occ_only","mtl","ray_joint"):
        rows[cfg]=train_cfg(cfg,args.seed)
        print(f"[seed{args.seed}] {cfg:10s} val={rows[cfg]['best_val_auprc']} test={rows[cfg]['test_auprc']} ep={rows[cfg]['best_epoch']}")
    data[str(args.seed)]=dict(rows=rows,protocol="460/78/156帧,50ep,patience10,池化AUPRC选模,test只评一次")
    json.dump(data,open(OUT,"w",encoding="utf-8"),indent=2,ensure_ascii=False)
    print("→",OUT)


if __name__=="__main__": main()
