# -*- coding: utf-8 -*-
"""独立只读复评（玻尔）：不重训、不读任何旧 CM / signal_summary。

从四个保存的权重独立前向 dense_fog val 78 帧（FP32, batch=1, eval），
自包含地复算全局 mIoU / 逐类 IoU / 排除 traffic-sign 的 mIoU，
并独立重算 shape 的正确几何与置换几何。

指标函数在本文件内独立实现，不 import metrics.py，避免与被测链路同源。
"""
import os
import sys
import json
import hashlib
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

ROOT = os.environ.get("EXP_ROOT", os.path.dirname(os.path.dirname(HERE)))
OUT = os.environ.get("SHAPE_OUT", os.path.join(HERE, "outputs"))
RAW = os.environ.get("STF_RAW_ROOT", os.path.join(ROOT, "01_data", "SemanticSTF"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NC = 20
TGT = (15, 16, 18, 19)

EXPECT = {
    "full": 0.299592,
    "shape": 0.314454,
    "full_pair": 0.313756,
    "shape_ce": 0.305806,
    "permuted": 0.312347,
}
TOL = 5e-4  # 六位小数目标值，容差取 5e-4（覆盖舍入与微小精度差）


# ---------------- 独立指标实现 ----------------
def miou_from_cm(cm):
    diag = np.diag(cm).astype(np.float64)
    gt = cm.sum(1).astype(np.float64)
    pr = cm.sum(0).astype(np.float64)
    union = gt + pr - diag
    present = union > 0
    present[0] = False
    return float(np.mean(diag[present] / union[present])), {
        int(c): (float(diag[c] / union[c]) if union[c] > 0 else None)
        for c in range(1, NC)}


def cm_of(pred, y, mask):
    p = np.asarray(pred).reshape(-1).astype(np.int64)
    t = np.asarray(y).reshape(-1).astype(np.int64)
    m = np.asarray(mask).reshape(-1).astype(bool) & (t > 0) & (t < NC)
    return np.bincount(p[m] * NC + t[m], minlength=NC * NC).reshape(NC, NC).astype(np.float64)


def excl_sign(per_class):
    vals = [v for c, v in per_class.items() if c != 19 and v is not None]
    return float(np.mean(vals)) if vals else None


# ---------------- 权重/模型 ----------------
def load_state(path):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict):
        for k in ("model", "state_dict", "model_state_dict"):
            if k in sd and isinstance(sd[k], dict):
                return sd[k]
    return sd


def build_models():
    from models.salsa_full import SalsaNextLite
    from models.salsa_shape import SalsaShape
    paths = {
        "full": os.path.join(OUT, "best_full_s42.pth"),
        "shape": os.path.join(OUT, "best_shape_s42.pth"),
        "full_pair": os.path.join(OUT, "ablation_full_pair", "best_full_pair_s42.pth"),
        "shape_ce": os.path.join(OUT, "ablation_shape_ce", "best_shape_ce_s42.pth"),
    }
    model_info = {}
    for name, p in paths.items():
        sd = load_state(p)
        has_head = any(k.startswith("shape_head") for k in sd)
        if name in ("shape", "shape_ce"):
            m = SalsaShape(chunk=4096)
            m.load_state_dict(sd, strict=True)
        else:
            m = SalsaNextLite()
            m.load_state_dict(sd, strict=True)
        m = m.eval().to(DEV)
        model_info[name] = dict(model=m, path=p, has_head=has_head,
                                n_keys=len(sd), sha256=hashlib.sha256(open(p, "rb").read()).hexdigest())
    return model_info


# ---------------- 数据 ----------------
def val_frames():
    from data import ShapeRangeViewDataset, collate_shape
    from torch.utils.data import DataLoader
    ds = ShapeRangeViewDataset(ROOT, "dense_fog", "val", raw_root=RAW, need_xyz=True)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_shape)
    return ds, dl


# ---------------- 置换几何（独立实现） ----------------
def permuted_logits(model, x, xyz, rng, it, mask, base_seed):
    """逐帧置换整组 inner/outer：保留 d1/计数/support，inner-outer 随之重算。
    返回 (logits, perm_ok, perm_total, support_unchanged)。"""
    B = x.shape[0]
    assert B == 1
    n = int(mask.sum())
    g = torch.Generator(device="cpu").manual_seed(base_seed)
    perm = None
    if n >= 2:
        p = torch.roll(torch.randperm(n, generator=g), 1)
        perm = p.reshape(1, n)
    # 用 compute_geometry 直接对比：置换应改变 inner/outer，但不改计数/support
    b0, _ = model.shape_head.compute_geometry(xyz, rng, it, mask)
    b1, _ = model.shape_head.compute_geometry(xyz, rng, it, mask, perm=perm)
    ii0, oo0, ni0, no0, sp0, cl0 = b0[0]
    ii1, oo1, ni1, no1, sp1, cl1 = b1[0]
    count_support_unchanged = (torch.equal(ni0, ni1) and torch.equal(no0, no1)
                               and torch.equal(sp0, sp1))
    inner_outer_changed = (float((ii0 - ii1).abs().sum()) > 0 or
                           float((oo0 - oo1).abs().sum()) > 0) if perm is not None else False
    if perm is None:
        logits, _ = model(x, xyz, rng, it, mask)
        return logits, 0, n, count_support_unchanged, inner_outer_changed
    logits, _ = model(x, xyz, rng, it, mask, perm=perm)
    # perm 成功数：从 compute_geometry 的 perm_used 统计
    _, perm_used = model.shape_head.compute_geometry(xyz, rng, it, mask, perm=perm)
    ok = int(sum(perm_used))
    return logits, ok, n, count_support_unchanged, inner_outer_changed


def main():
    torch.backends.cudnn.benchmark = False
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    except Exception:
        pass

    info = build_models()
    ds, dl = val_frames()
    assert len(ds.ids) == 78, f"expected 78 val frames, got {len(ds.ids)}"

    cms = {k: np.zeros((NC, NC), dtype=np.float64) for k in info}
    cms["permuted"] = np.zeros((NC, NC), dtype=np.float64)
    perm_ok_total = 0
    perm_total = 0
    support_unchanged_all = True
    inner_outer_changed_any = False

    with torch.no_grad():
        for i, (x, y, m, meta) in enumerate(dl):
            x = x.to(DEV).float()
            y = y.to(DEV)
            m = m.to(DEV)
            xyz = meta["xyz"].to(DEV).float()
            rng = x[:, 0]
            it = x[:, 1]
            for name, d in info.items():
                model = d["model"]
                if name in ("shape", "shape_ce"):
                    logits, _ = model(x, xyz, rng, it, m)
                else:
                    logits, _ = model(x)
                cms[name] += cm_of(logits.argmax(1).cpu().numpy(),
                                   y.cpu().numpy(), m.cpu().numpy())
            # shape 置换几何
            s = info["shape"]["model"]
            lg_perm, ok, tot, sup_ok, io_changed = permuted_logits(s, x, xyz, rng, it, m, 1000 + i)
            perm_ok_total += ok
            perm_total += tot
            support_unchanged_all = support_unchanged_all and sup_ok
            inner_outer_changed_any = inner_outer_changed_any or io_changed
            cms["permuted"] += cm_of(lg_perm.argmax(1).cpu().numpy(),
                                     y.cpu().numpy(), m.cpu().numpy())

    metrics = {}
    for name, cm in cms.items():
        gm, pc = miou_from_cm(cm)
        metrics[name] = dict(global_miou=gm, per_class_iou=pc,
                             miou_excl_sign=excl_sign(pc),
                             cm=cm.tolist())
    tpfp = {}
    for name, cm in cms.items():
        # V2 修复2：cm[pred, truth] → 列和=GT support，行和=pred_count；
        # FP = pred_count - TP = cm[c,:].sum()-tp；FN = support - TP = cm[:,c].sum()-tp。
        tpfp[name] = {str(c): dict(tp=int(cm[c, c]),
                                   fp=int(cm[c, :].sum() - cm[c, c]),
                                   fn=int(cm[:, c].sum() - cm[c, c]))
                      for c in TGT}

    checks = {}
    for name, exp in EXPECT.items():
        got = metrics[name]["global_miou"]
        checks[name] = dict(expected=exp, got=round(got, 6),
                            abs_diff=round(abs(got - exp), 8),
                            passed=bool(abs(got - exp) <= TOL))
    delta_excl = (metrics["shape"]["miou_excl_sign"]
                  - metrics["full"]["miou_excl_sign"])

    weight_check = {k: dict(has_shape_head=v["has_head"], n_keys=v["n_keys"],
                            sha256=v["sha256"]) for k, v in info.items()}
    res = dict(
        protocol=dict(split="dense_fog val", n_frames=len(ds.ids), precision="FP32",
                      amp=False, tf32=False, batch=1, mode="eval", device=DEV,
                      metric_source="independent in-script implementation",
                      files_read_excluded=["frame_cm_*.json", "signal_summary.json"]),
        checks=checks, all_passed=all(c["passed"] for c in checks.values()),
        global_miou={k: round(v["global_miou"], 6) for k, v in metrics.items()},
        per_class_iou={k: v["per_class_iou"] for k, v in metrics.items()},
        tp_fp_fn=tpfp,
        miou_excl_sign={k: round(v["miou_excl_sign"], 6) for k, v in metrics.items()},
        delta_excl_sign_shape_minus_full=round(delta_excl, 6),
        weight_structure=weight_check,
        permutation=dict(success_rate=round(perm_ok_total / max(perm_total, 1), 4),
                         permuted_centers=perm_ok_total, eligible_centers=perm_total,
                         support_unchanged_all_frames=support_unchanged_all,
                         inner_outer_actually_changed=inner_outer_changed_any,
                         note="置换整组 inner/outer，保留 d1/计数/support，inner-outer 重算"),
        conclusion_hint=("独立复评一致 → 双圈形状分支无必要增量价值；收益来自排序监督。"
                         "full_pair 仍用几何 support 抽样，不能写成所有几何无效。"))
    path = os.path.join(OUT, "independent_recheck.json")
    with open(path, "w", encoding="utf-8") as h:
        json.dump(res, h, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "per_class_iou"},
                     ensure_ascii=False, indent=2))
    return 0 if res["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
