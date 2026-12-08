# -*- coding: utf-8 -*-
"""V3-B1 缺席类首次误报与误报规模损失（仅 train/val，绝不访问 test）。

实现 GPT《V3 第二张任务单：缺席类首次误报与规模监督》2.1/2.2：
- 有效监督点 I = raw_mask & (y>0) & (y<20)，N=|I|；本帧真值类 P，K=|P|，A={1..19}\\P；
- 20 类 softmax 完整保留类 0；top-2 竞争裕度 m_ic = z_ic - max_{j!=c} z_ij；
- u_c=sigmoid(max_i m_ic / T_u)，H~=sum_{c in A} u_c；
- J_c=sum_i p_ic*1[y=c] / (sum_i(p_ic+1[y=c]-p_ic*1[y=c])+1e-6)，S~=stopgrad(sum J_c)；
- D = S~*H~ / (K*(K+H~))；V = sum_{c in A} sum_i T_v*softplus(m_ic/T_v) / N；
- 原 CE + 0.5*present-only Lovász 完全沿用 V2b，新增项只加在总损失上；
- 不做类别白名单、可学习温度、对偶预算、部署阈值或类特定参数。

Step0 定标：固定 seed42、帧 ID 排序、物理 batch 8；冻结 V2b 权重前向 train logits，
只对 logits 反传，取 L_V2b / mean(D) / mean(V) 的逐批 Frobenius 梯度范数中位数，
lambda_d=0.10*g0/gd，lambda_v=0.10*g0/gv；非有限或中位数<1e-12 直接暂停。
"""
import os
import sys
import json
import argparse

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from lovasz import lovasz_softmax_present  # V2b 原版 present-only Lovász
from final_test_v2b import rig_precision, WEIGHTS, sha256, load_model

NC = 20
CLASSES = tuple(range(1, NC))
TEMPS_DIAG = (0.125, 0.25, 0.5)
T_MAIN = 0.25
LAMBDA_SCALE = 0.10
MEDIAN_FLOOR = 1e-12


def lambda_from_medians(g0, gd, gv):
    """Step0 固定 10% 初始尺度；非有限/过小中位数直接暂停，不自动放大。"""
    vals = (float(g0), float(gd), float(gv))
    if not all(np.isfinite(v) for v in vals):
        raise RuntimeError("[ABORT] non-finite median grad norm")
    if vals[1] < MEDIAN_FLOOR or vals[2] < MEDIAN_FLOOR:
        raise RuntimeError(f"[ABORT] median grad below {MEDIAN_FLOOR}")
    return LAMBDA_SCALE * vals[0] / vals[1], LAMBDA_SCALE * vals[0] / vals[2]


def jdump(path, obj):
    """allow_nan=False 落盘；numpy 标量在调用处已转换。"""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def file_sha(path):
    return sha256(path)


def safe_corr(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2 or b.size < 2 or a.size != b.size:
        return None
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return None
    if float(a.std()) == 0.0 or float(b.std()) == 0.0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def qstats(values):
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return dict(p10=None, p50=None, p90=None, mean=None)
    return dict(p10=float(np.percentile(v, 10)), p50=float(np.percentile(v, 50)),
                p90=float(np.percentile(v, 90)), mean=float(np.mean(v)))


def compute_ce(logits_f, y, valid, cls_w):
    """与 train_v2b.py:143-144 同 reduction：有效点 masked CE，分母 clamp(min=1)。"""
    vf = valid.float()
    ce = (F.cross_entropy(logits_f, y, weight=cls_w, reduction="none") * vf).sum() \
        / vf.sum().clamp(min=1.0)
    return ce


def frame_proxy(logits_frame, y_frame, valid_frame, t_u=T_MAIN, t_v=T_MAIN, need_diag=False):
    """单帧代理项；logits_frame 可为 [20,H,W] 或 [20,N_valid]。

    Returns dict with differentiable tensors D/V/maxp/htilde and python stats.
    """
    z_all = logits_frame.float().reshape(NC, -1)
    if z_all.ndim != 2 or z_all.shape[0] != NC:
        raise ValueError(f"bad logits shape: {tuple(logits_frame.shape)}")
    y_flat = y_frame.reshape(-1).long()
    m_flat = valid_frame.reshape(-1).bool()
    z = z_all[:, m_flat]
    yv = y_flat[m_flat]
    n = int(yv.numel())
    zero = z.sum() * 0.0
    stats = dict(n_valid=n, K=0, tie_rate=None, h_hard=0, h_tilde=0.0,
                 hard_fp_rate=0.0, v_value=0.0, maxp_value=0.0,
                 grad_quality={k: [0.0, 0] for k in ("fp", "near", "strong_neg", "other")})
    if n == 0:
        stats["tie_rate"] = None
        return dict(D=zero, V=zero, maxp=zero, htilde=zero, stats=stats)

    probs = F.softmax(z, dim=0)                    # (20,N) 完整 20 类竞争
    top2v, top2i = torch.topk(z, 2, dim=0)         # 固定 top-k 规则：torch.topk
    tie_rate = float((top2v[0] == top2v[1]).double().mean().item())
    present = sorted(int(c) for c in torch.unique(yv).tolist())
    present = [c for c in present if 1 <= c < NC]
    K = len(present)
    stats["K"] = K
    stats["tie_rate"] = tie_rate
    if K == 0:
        return dict(D=zero, V=zero, maxp=zero, htilde=zero, stats=stats)

    # 存在类 soft IoU J_c；S~ 只用于 D 的分子，detach 后不回传梯度
    Js = []
    for c in present:
        pc = probs[c]
        gt = (yv == c).to(pc.dtype)
        num = (pc * gt).sum()
        den = (pc + gt - pc * gt).sum() + 1e-6
        Js.append(num / den)
    s_tilde = torch.stack(Js).sum().detach()

    absent = [c for c in CLASSES if c not in set(present)]
    if not absent:
        stats["h_tilde"] = 0.0
        stats["v_value"] = 0.0
        stats["maxp_value"] = 0.0
        return dict(D=zero, V=zero, maxp=zero, htilde=zero, stats=stats)

    htilde = z.sum() * 0.0
    vsum = z.sum() * 0.0
    mpsum = z.sum() * 0.0
    hard_h = 0
    hard_fp_px = 0
    h_tilde_val = 0.0
    v_val = 0.0
    mp_val = 0.0
    pred_top = top2i[0]

    for c in absent:
        # 每个点只做一次 top-2；竞争者按类别索引选择（保留类0）
        competitor = torch.where(top2i[0] == c, top2v[1], top2v[0])
        m = z[c] - competitor                      # (N,)
        u = torch.sigmoid(m.max() / t_u)
        htilde = htilde + u
        vsum = vsum + (t_v * F.softplus(m / t_v)).sum()
        mpsum = mpsum + probs[c].max()
        h_tilde_val += float(u.detach().item())
        v_val += float((t_v * F.softplus(m.detach() / t_v)).sum().item())
        mp_val += float(probs[c].detach().max().item())
        hit = (pred_top == c)
        if bool(hit.any().item()):
            hard_h += 1
            hard_fp_px += int(hit.sum().item())
        if need_diag:
            md = m.detach()
            g = torch.sigmoid(md / t_v)
            cats = {
                "fp": md > 0,
                "near": (md >= -0.5) & (md <= 0),
                "strong_neg": md <= -2.0,
            }
            cats["other"] = ~(cats["fp"] | cats["near"] | cats["strong_neg"])
            for k, mask in cats.items():
                cnt = int(mask.sum().item())
                if cnt:
                    stats["grad_quality"][k][0] += float(g[mask].sum().item())
                    stats["grad_quality"][k][1] += cnt

    Kf = float(K)
    D = s_tilde * htilde / (Kf * (Kf + htilde))
    V = vsum / float(n)
    stats["h_hard"] = int(hard_h)
    stats["h_tilde"] = float(h_tilde_val)
    stats["hard_fp_rate"] = float(hard_fp_px / n)
    stats["v_value"] = float(v_val / n)
    stats["maxp_value"] = float(mp_val)
    return dict(D=D, V=V, maxp=mpsum, htilde=htilde, stats=stats)


def proxy_components(logits_f, y, valid, t_u=T_MAIN, t_v=T_MAIN, need_diag=False):
    """Batch 内逐帧计算 D/V/maxp；帧等权平均（N=0 帧跳过，A=空帧按0计入）。"""
    B = int(logits_f.shape[0])
    ds, vs, mps = [], [], []
    agg = dict(frames=0, h_hard=[], h_tilde=[], hard_fp_rate=[], v_value=[],
               maxp_value=[], tie_rate=[], K=[], n_valid=[],
               grad_quality={k: [0.0, 0] for k in ("fp", "near", "strong_neg", "other")})
    for b in range(B):
        r = frame_proxy(logits_f[b], y[b], valid[b], t_u=t_u, t_v=t_v, need_diag=need_diag)
        st = r["stats"]
        if st["n_valid"] == 0:
            continue
        ds.append(r["D"]); vs.append(r["V"]); mps.append(r["maxp"])
        agg["frames"] += 1
        for k in ("h_hard", "h_tilde", "hard_fp_rate", "v_value", "maxp_value", "K", "n_valid"):
            agg[k].append(st[k])
        if st["tie_rate"] is not None:
            agg["tie_rate"].append(st["tie_rate"])
        for k, (s, c) in st["grad_quality"].items():
            agg["grad_quality"][k][0] += s
            agg["grad_quality"][k][1] += c
    if agg["frames"] == 0:
        z = logits_f.sum() * 0.0
        return dict(D=z, V=z, maxp=z, stats=agg)
    return dict(D=torch.stack(ds).mean(), V=torch.stack(vs).mean(),
                maxp=torch.stack(mps).mean(), stats=agg)


def logit_grad_norms(logit_leaf, parts):
    """对同一 logits leaf 逐项反传，返回 Frobenius 范数；保留零值批。"""
    out = {}
    for name, loss in parts.items():
        if not loss.requires_grad:
            out[name] = 0.0
            continue
        if logit_leaf.grad is not None:
            logit_leaf.grad = None
        loss.backward(retain_graph=True)
        g = logit_leaf.grad
        if g is None:
            out[name] = 0.0
            continue
        if not bool(torch.isfinite(g).all().item()):
            raise RuntimeError(f"[ABORT] non-finite logit gradient in {name}")
        out[name] = float(g.detach().norm().item())
    if logit_leaf.grad is not None:
        logit_leaf.grad = None
    return out


def v2b_parts_from_logits(logits_leaf, y, valid, cls_w):
    ce = compute_ce(logits_leaf, y, valid, cls_w)
    lov = lovasz_softmax_present(logits_leaf, y, valid)
    return dict(v2b=ce + 0.5 * lov, ce=ce, lov=lov)


def proxy_parts_from_logits(logits_leaf, y, valid, t_u=T_MAIN, t_v=T_MAIN, need_diag=False):
    p = proxy_components(logits_leaf, y, valid, t_u=t_u, t_v=t_v, need_diag=need_diag)
    return dict(D=p["D"], V=p["V"], maxp=p["maxp"]), p["stats"]


def temp_diagnostics(logits, y, valid):
    """温度 0.125/0.25/0.5 的诊断曲线；主臂恒用 0.25。"""
    out = {}
    with torch.no_grad():
        for t in TEMPS_DIAG:
            p = proxy_components(logits, y, valid, t_u=t, t_v=t, need_diag=False)
            s = p["stats"]
            out[str(t)] = dict(
                H_hard_mean=float(np.mean(s["h_hard"])) if s["h_hard"] else None,
                Htilde_mean=float(np.mean(s["h_tilde"])) if s["h_tilde"] else None,
                corr_H_hard_Htilde=safe_corr(s["h_hard"], s["h_tilde"]),
                hard_fp_rate_mean=float(np.mean(s["hard_fp_rate"])) if s["hard_fp_rate"] else None,
                V_mean=float(np.mean(s["v_value"])) if s["v_value"] else None,
                corr_fp_rate_V=safe_corr(s["hard_fp_rate"], s["v_value"]),
                hard_fp_rate_q=qstats(s["hard_fp_rate"]),
                V_q=qstats(s["v_value"]),
                Htilde_q=qstats(s["h_tilde"]),
                frames=s["frames"])
    return out


def calibrate_step0(model, tr_ds, batch, dev, out_path, seed=42, t_u=T_MAIN, t_v=T_MAIN):
    """Step0：冻结 V2b 权重在 train 上做一次仅 logits 反传，落盘定标配置。"""
    rig_precision()
    model.eval()
    n = len(tr_ds)
    order = sorted(range(n), key=lambda i: tr_ds.ids[i])
    usable = (n // batch) * batch
    batches = [order[i:i + batch] for i in range(0, usable, batch)]
    if not batches:
        raise RuntimeError("[ABORT] no physical batches for Step0")
    records = []
    diag_frames = []
    gq_acc = {k: [0.0, 0] for k in ("fp", "near", "strong_neg", "other")}
    cls_w = torch.ones(NC, device=dev)
    cls_w[0] = 0.0

    from train import collate_shape
    with torch.no_grad():
        for bi, idx in enumerate(batches):
            x, y, m, _ = collate_shape([tr_ds[i] for i in idx])
            x = x.to(dev).float(); y = y.to(dev); m = m.to(dev)
            with torch.autocast(device_type="cuda", enabled=False):
                lg, _ = model(x)
            lg = lg.detach().float()
            valid = m & (y > 0) & (y < NC)
            # 外层 model forward 在 no_grad 内；此处显式重新开启 grad，只对 logits 反传。
            with torch.enable_grad():
                leaf = lg.clone().requires_grad_(True)
                with torch.autocast(device_type="cuda", enabled=False):
                    vparts = v2b_parts_from_logits(leaf, y, valid, cls_w)
                    pparts, pstats = proxy_parts_from_logits(leaf, y, valid, t_u=t_u, t_v=t_v,
                                                              need_diag=True)
                    for k, (s, c) in pstats["grad_quality"].items():
                        gq_acc[k][0] += s
                        gq_acc[k][1] += c
                    parts = dict(v2b=vparts["v2b"], D=pparts["D"], V=pparts["V"],
                                 maxp=pparts["maxp"], ce=vparts["ce"], lov=vparts["lov"])
                    norms = logit_grad_norms(leaf, parts)
            records.append(dict(batch=bi, frames=len(idx), grad_norms=norms,
                                ce=float(vparts["ce"].detach().item()),
                                lov=float(vparts["lov"].detach().item()),
                                D=float(pparts["D"].detach().item()),
                                V=float(pparts["V"].detach().item())))
            # 诊断曲线在 detach logits 上算，避免干扰定标梯度
            diag = temp_diagnostics(lg, y, valid)
            for t, d in diag.items():
                d["batch"] = bi
            diag_frames.append(diag)
            del leaf, lg, x, y, m, valid

    def median(key):
        v = np.array([r["grad_norms"][key] for r in records], dtype=np.float64)
        if not np.isfinite(v).all():
            raise RuntimeError(f"[ABORT] non-finite gradient norms for {key}")
        med = float(np.median(v))
        if med < MEDIAN_FLOOR:
            raise RuntimeError(f"[ABORT] median gradient {key}={med} < {MEDIAN_FLOOR}")
        return med

    g0, gd, gv = median("v2b"), median("D"), median("V")
    lam_d, lam_v = lambda_from_medians(g0, gd, gv)

    # 温度诊断按温度聚合（对 batch 内帧等权近似；已记录每批帧数）
    temp_agg = {}
    for t in (str(x) for x in TEMPS_DIAG):
        rows = [d[t] for d in diag_frames if d[t]["frames"]]
        keys = ("H_hard_mean", "Htilde_mean", "hard_fp_rate_mean", "V_mean")
        agg = {}
        for k in keys:
            vals = [r[k] for r in rows if r[k] is not None]
            agg[k] = float(np.mean(vals)) if vals else None
        agg["corr_H_hard_Htilde"] = float(np.mean([r["corr_H_hard_Htilde"] for r in rows
                                                    if r["corr_H_hard_Htilde"] is not None])) \
            if any(r["corr_H_hard_Htilde"] is not None for r in rows) else None
        agg["corr_fp_rate_V"] = float(np.mean([r["corr_fp_rate_V"] for r in rows
                                                if r["corr_fp_rate_V"] is not None])) \
            if any(r["corr_fp_rate_V"] is not None for r in rows) else None
        agg["hard_fp_rate_q"] = qstats([r["hard_fp_rate_mean"] for r in rows])
        agg["V_q"] = qstats([r["V_mean"] for r in rows])
        temp_agg[t] = agg

    grad_quality = {}
    for k, (s, c) in gq_acc.items():
        grad_quality[k] = dict(mean_sigmoid=(s / c if c else None), count=int(c))
    cfg = dict(
        part="V3-B1 Step0 训练内梯度定标（仅 train，未访问 val/test 做选择）",
        seed=seed, weather="dense_fog", batch=batch, physical_frames=n, used_frames=usable,
        temperature=dict(T_u=t_u, T_v=t_v, main=T_MAIN, diagnostic=list(TEMPS_DIAG)),
        median_logit_grad_frobenius=dict(g0=g0, gd=gd, gv=gv),
        lambda_d=lam_d, lambda_v=lam_v,
        lambda_rule="lambda_d=0.10*g0/gd; lambda_v=0.10*g0/gv; no val tuning",
        provenance=dict(
            split_sha256=file_sha(os.path.join(os.environ.get("EXP_ROOT",
                os.path.dirname(os.path.dirname(HERE))), "02_processed", "splits",
                "dense_fog_split.json")),
            init_weight=os.path.relpath(os.path.join(os.environ.get("SHAPE_OUT",
                os.path.join(HERE, "outputs")), f"seed{seed}_v2", f"init_full_s{seed}_v2.pth"), HERE),
            v2b_weight=WEIGHTS[("full_lovasz_v2b", seed)][0],
            v2b_weight_sha256=WEIGHTS[("full_lovasz_v2b", seed)][1],
            b1_loss_sha256=file_sha(__file__)),
        batches=records,
        temperature_diagnostics=temp_agg,
        gradient_quality_by_margin=grad_quality,
        note="温度曲线只诊断；主臂固定 T_u=T_v=0.25。所有 logits 来自冻结 V2b seed42 权重的 train 前向。")
    jdump(out_path, cfg)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--weather", default="dense_fog")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=os.path.join(HERE, "outputs", "v3_b1_s42",
                                                  "step0_calibration.json"))
    a = ap.parse_args()
    from train import build_dataset
    if a.seed != 42:
        raise SystemExit("[ABORT] Step0 pilot is locked to seed 42; other seeds reuse this config")
    dev = a.device if torch.cuda.is_available() else "cpu"
    model, _ = load_model("full_lovasz_v2b", a.seed, dev)
    ds = build_dataset(os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE))),
                       a.weather, "train", False, a.batch, a.seed,
                       os.environ.get("STF_RAW_ROOT", os.path.join(
                           os.path.dirname(os.path.dirname(HERE)), "01_data", "SemanticSTF")))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    cfg = calibrate_step0(model, ds, a.batch, dev, a.out, seed=a.seed)
    print(json.dumps(dict(out=a.out, lambda_d=cfg["lambda_d"], lambda_v=cfg["lambda_v"],
                          g0=cfg["median_logit_grad_frobenius"]["g0"],
                          gd=cfg["median_logit_grad_frobenius"]["gd"],
                          gv=cfg["median_logit_grad_frobenius"]["gv"]),
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
