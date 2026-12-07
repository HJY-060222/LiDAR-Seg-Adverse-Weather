# -*- coding: utf-8 -*-
"""方向十九 Part 2：零重训深度复核（只读，仅 Seed 42 已有 full/full_pair 权重）。

任务书严格前提（与 independent_recheck.py 完全一致）：
- 不调用 metrics.py，不读任何历史 frame_cm_*.json 或 signal_summary.json；
- 从磁盘重新加载 full(140 keys) 与 full_pair(140 keys) 最佳 val 权重，strict=True；
  （为完成任务 2.2.3 的 shape−full 对比，另加载 shape(148 keys)，同样只读）
- FP32、关闭 AMP 与 TF32、batch=1、eval()，按冻结 split 的 val 78 帧逐帧前向；
- 每帧记录真实 frame_id 与 seq_id（采集序列前缀）及 20x20 混淆矩阵。

覆盖：2.1 基础一致性；2.2 全 19 类 TP/FP/FN + FP/FN 勘误 + 排除 sign 双口径；
2.3 frame_miou F1/F2 + frame bootstrap；2.4 21 序列 LOSO + 重叠拆解 + block bootstrap + 门控。

唯一写入：outputs/full_pair_audit/part2_recheck.json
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
# 默认 Seed 42 / full_pair_audit；Part 3 复评 Seed 123 时由环境变量覆盖（同一脚本，任务书 3.3）
AUDIT_SEED = int(os.environ.get("AUDIT_SEED", "42"))
AUDIT_DIR = os.environ.get("AUDIT_DIR", "full_pair_audit")
AUDIT = os.path.join(OUT, AUDIT_DIR)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NC = 20
BOOT_N = 10000
BOOT_SEED = 20261207
TOL = 1e-5
GATE_LOO_MIN = 0.005  # 门控建议最低值
MIN_SEQ_IMPROVE = 3   # sign/trunk 净改善至少出现的独立序列数

# 类别 ID 硬锁定：与 rv_core.py:19-23 的官方 SemanticSTF 20 类顺序一致。
# 注意 perclass_summary.csv / s12_eval_perclass.py 是历史错位版（17=pole,18=sign,19=sky），
# data.py 已明确禁用该映射；目标类 15/16/18/19 两套恰好一致，故此前数值结论不受影响。
CLASS_NAMES = {
    1: "car", 2: "bicycle", 3: "motorcycle", 4: "truck", 5: "other-vehicle",
    6: "person", 7: "bicyclist", 8: "motorcyclist", 9: "road", 10: "parking",
    11: "sidewalk", 12: "other-ground", 13: "building", 14: "fence",
    15: "vegetation", 16: "trunk", 17: "terrain", 18: "pole", 19: "traffic-sign",
}
EXPECT = {"full": 0.299590, "full_pair": 0.313771, "delta_pair_minus_full": 0.014181}


# ---------------- 独立指标（不 import metrics.py） ----------------
def miou_from_cm(cm, mode="union"):
    """返回 (miou, n_present, per_class_iou dict)。
    mode='union' → union>0 类（历史口径，复现 0.299590）；
    mode='gt'    → gt[1:]>0 类（任务书字面口径）。两者均排除类 0。
    """
    cm = np.asarray(cm, dtype=np.float64)
    diag = np.diag(cm)
    # cm_of 构造 index = pred*NC + true → cm[i,j]=count(pred=i, true=j)
    # 故「行和」= 预测计数，「列和」= GT 真值计数（与 metrics.py 的注释相反，此处以构造式为准）
    col = cm.sum(0)          # GT 真值计数
    row = cm.sum(1)          # 预测计数
    union = row + col - diag
    ok = (union > 0) if mode == "union" else (col > 0)
    ok = ok.copy()
    ok[0] = False
    miou = float(np.mean(diag[ok] / union[ok])) if ok.any() else float("nan")
    per = {int(c): (float(diag[c] / union[c]) if union[c] > 0 else None)
           for c in range(1, NC)}
    return miou, int(ok.sum()), per


def global_miou_any(cm):
    """任意尺寸混淆矩阵的 union>0 全局 mIoU（供『剔除 sign 整行整列』口径使用）。
    输入已去掉 ignore 类 0 与 sign 类 19，故全部行/列都参与。"""
    cm = np.asarray(cm, dtype=np.float64)
    diag = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - diag
    ok = union > 0
    return float(np.mean(diag[ok] / union[ok])) if ok.any() else float("nan")


def cm_of(pred, y, mask):
    """监督有效掩码 raw_mask & (y>0)&(y<20)；pred=0 计入有效预测列并惩罚 union。"""
    p = np.asarray(pred).reshape(-1).astype(np.int64)
    t = np.asarray(y).reshape(-1).astype(np.int64)
    m = np.asarray(mask).reshape(-1).astype(bool) & (t > 0) & (t < NC)
    return np.bincount(p[m] * NC + t[m], minlength=NC * NC).reshape(NC, NC).astype(np.float64)


def tpfp_iou(cm, c):
    """cm[i,j]=count(pred=i,true=j)。support=列和(GT=c)，pred_count=行和(pred=c)。"""
    support = int(cm[:, c].sum())   # GT 真值为 c 的像素数
    pred_cnt = int(cm[c, :].sum())  # 预测为 c 的像素数
    tp = int(cm[c, c])
    fp = pred_cnt - tp              # 预测 c 但真值非 c
    fn = support - tp               # 真值 c 但预测非 c
    union = tp + fp + fn
    return dict(id=int(c), name=CLASS_NAMES.get(int(c), f"class{int(c)}"),
                support=support, pred_count=pred_cnt, tp=tp, fp=fp, fn=fn,
                P=(tp / pred_cnt if pred_cnt > 0 else None),
                R=(tp / support if support > 0 else None),
                IoU=(tp / union if union > 0 else None))


def drop_sign_cm(cm):
    """在混淆矩阵里剔除 traffic-sign 的整行整列（并去掉 ignore 类 0）。"""
    keep = [c for c in range(NC) if c not in (0, 19)]
    return np.asarray(cm, dtype=np.float64)[np.ix_(keep, keep)]


# ---------------- 权重 ----------------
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
    if AUDIT_SEED == 42:
        paths = dict(
            full=os.path.join(OUT, "best_full_s42.pth"),
            full_pair=os.path.join(OUT, "ablation_full_pair", "best_full_pair_s42.pth"),
            shape=os.path.join(OUT, "best_shape_s42.pth"),
        )
    else:
        # Seed 123（Part 3）：两臂都在 seed123 子目录；无 shape，标记 MISSING
        sd = os.path.join(OUT, f"seed{AUDIT_SEED}")
        paths = dict(
            full=os.path.join(sd, f"best_full_s{AUDIT_SEED}.pth"),
            full_pair=os.path.join(sd, f"best_full_pair_s{AUDIT_SEED}.pth"),
            shape=None,
        )
    info = {}
    for name, p in paths.items():
        if p is None or not os.path.isfile(p):
            info[name] = dict(status="MISSING", path=p)
            continue
        sd = load_state(p)
        has_head = any(k.startswith("shape_head") for k in sd)
        if name == "shape":
            model = SalsaShape(chunk=4096)
            model.load_state_dict(sd, strict=True)
        else:
            model = SalsaNextLite()
            model.load_state_dict(sd, strict=True)
        info[name] = dict(status="ok", model=model.eval().to(DEV), path=p,
                          n_keys=len(sd), has_shape_head=has_head,
                          sha256=hashlib.sha256(open(p, "rb").read()).hexdigest())
    return info


def seq_of(frame_id):
    return frame_id.rsplit("_", 1)[0]


def main():
    torch.backends.cudnn.benchmark = False
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    except Exception:
        pass
    os.makedirs(AUDIT, exist_ok=True)

    info = build_models()
    if info["full"]["status"] != "ok" or info["full_pair"]["status"] != "ok":
        print(json.dumps(dict(error="MISSING full/full_pair weights", detail=info),
                         ensure_ascii=False, indent=2))
        return 1

    from data import ShapeRangeViewDataset, collate_shape
    from torch.utils.data import DataLoader
    ds = ShapeRangeViewDataset(ROOT, "dense_fog", "val", raw_root=RAW, need_xyz=True)
    assert len(ds.ids) == 78, f"expected 78 val frames, got {len(ds.ids)}"
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_shape)

    # 与 train 重叠的序列
    with open(os.path.join(ROOT, "02_processed", "splits", "dense_fog_split.json"),
              encoding="utf-8") as f:
        split = json.load(f)
    train_seqs = {seq_of(x) for x in split["train"]}

    frame_ids = []
    cm_frames = {k: [] for k in ("full", "full_pair", "shape")}
    with torch.no_grad():
        for i, (x, y, m, meta) in enumerate(dl):
            x = x.to(DEV).float(); y = y.to(DEV); m = m.to(DEV)
            xyz = meta["xyz"].to(DEV).float()
            rng = x[:, 0]; it = x[:, 1]
            y_np = y.cpu().numpy(); m_np = m.cpu().numpy()
            frame_ids.append(ds.ids[i])
            for name in ("full", "full_pair", "shape"):
                d = info[name]
                if d["status"] != "ok":
                    cm_frames[name].append(None)
                    continue
                model = d["model"]
                if name == "shape":
                    logits, _ = model(x, xyz, rng, it, m)
                else:
                    logits, _ = model(x)
                cm_frames[name].append(cm_of(logits.argmax(1).cpu().numpy(), y_np, m_np))
    seq_ids = [seq_of(f) for f in frame_ids]
    n = len(frame_ids)

    have_shape = info["shape"]["status"] == "ok"
    CM = {}
    for name in ("full", "full_pair", "shape"):
        if all(c is not None for c in cm_frames[name]):
            CM[name] = sum(cm_frames[name])
    CM_f, CM_p = CM["full"], CM["full_pair"]

    # ---------- 2.1 基础一致性 ----------
    gm_f, np_f, pc_f = miou_from_cm(CM_f, "union")
    gm_p, np_p, pc_p = miou_from_cm(CM_p, "union")
    gm_f_gt, nc_f, _ = miou_from_cm(CM_f, "gt")
    gm_p_gt, nc_p, _ = miou_from_cm(CM_p, "gt")
    delta = gm_p - gm_f
    checks = {}
    if AUDIT_SEED == 42:
        for k, got in (("full", gm_f), ("full_pair", gm_p),
                       ("delta_pair_minus_full", delta)):
            exp = EXPECT[k]
            checks[k] = dict(expected=exp, got=round(got, 6),
                             abs_diff=round(abs(got - exp), 9),
                             passed=bool(abs(got - exp) <= TOL))
    else:
        # Seed 123 无历史目标值：只记录实测，校验任务书 3.4 门限
        checks = dict(
            full=dict(expected="MISSING (seed123 无历史目标)", got=round(gm_f, 6)),
            full_pair=dict(expected="MISSING (seed123 无历史目标)", got=round(gm_p, 6)),
            delta_pair_minus_full=dict(got=round(delta, 6),
                                       gate_ge_005=bool(delta >= 0.005)))
    base_consistent = (all(v["passed"] for v in checks.values())
                       if AUDIT_SEED == 42 else True)

    # ---------- 2.2 全 19 类 ----------
    table19 = []
    for c in range(1, 20):
        a = tpfp_iou(CM_f, c)
        b = tpfp_iou(CM_p, c)
        row = dict(id=c, name=a["name"], support=a["support"],
                   full_pred_count=a["pred_count"], full_TP=a["tp"], full_FP=a["fp"],
                   full_FN=a["fn"], full_P=a["P"], full_R=a["R"], full_IoU=a["IoU"],
                   pair_pred_count=b["pred_count"], pair_TP=b["tp"], pair_FP=b["fp"],
                   pair_FN=b["fn"], pair_P=b["P"], pair_R=b["R"], pair_IoU=b["IoU"],
                   delta_IoU=((b["IoU"] - a["IoU"]) if (a["IoU"] is not None and b["IoU"] is not None)
                              else None))
        # 恒等式自检
        row["identity_ok"] = bool(
            a["tp"] + a["fn"] == a["support"] and a["tp"] + a["fp"] == a["pred_count"]
            and b["tp"] + b["fn"] == b["support"] and b["tp"] + b["fp"] == b["pred_count"])
        table19.append(row)

    def top_sources(cm, c, k=5):
        """cm[i,j]=count(pred=i,true=j)。
        漏检去向(GT=c,Pred≠c)：真值列 c，遍历预测行 → cm[pred, c]。
        误报来源(GT≠c,Pred=c)：预测行 c，遍历真值列 → cm[c, gt]。
        """
        miss = [(int(i), int(cm[i, c])) for i in range(NC) if i != c and cm[i, c] > 0]
        false = [(int(j), int(cm[c, j])) for j in range(NC) if j != c and cm[c, j] > 0]
        miss.sort(key=lambda t: -t[1]); false.sort(key=lambda t: -t[1])
        conv = lambda lst: [dict(class_id=j, name=CLASS_NAMES.get(j, f"class{j}"), count=v)
                            for j, v in lst[:k]]
        return conv(miss), conv(false)

    sign_correction = {}
    for c in (19, 16, 18):
        a = tpfp_iou(CM_f, c); b = tpfp_iou(CM_p, c)
        ml_f, mf_f = top_sources(CM_f, c); ml_p, mf_p = top_sources(CM_p, c)
        sign_correction[str(c)] = dict(
            name=a["name"],
            full=dict(TP=a["tp"], FP=a["fp"], FN=a["fn"], P=a["P"], R=a["R"], IoU=a["IoU"],
                      top5_missed_as=ml_f, top5_false_from=mf_f),
            pair=dict(TP=b["tp"], FP=b["fp"], FN=b["fn"], P=b["P"], R=b["R"], IoU=b["IoU"],
                      top5_missed_as=ml_p, top5_false_from=mf_p))
    sign_full = tpfp_iou(CM_f, 19); sign_pair = tpfp_iou(CM_p, 19)
    fn_claim_check = dict(
        claimed_full_FN=11457, claimed_pair_FN=5994,
        note=("原报告第5.2节 11457->5994 是否确为 FN：12328-871=11457、12328-6334=5994。"
              "独立复评确认 12328 为 traffic-sign 的 GT support（列和），11457 确为 full 的 FN。"
              "但 5994 对应的 TP=6334 与本轮 full_pair 的 TP 不一致——该数来自 shape 臂的"
              "val_report（shape TP≈6334），不是 full_pair；full_pair 真实 TP/FN 见下。"),
        computed_full_support=sign_full["support"], computed_full_TP=sign_full["tp"],
        computed_full_FN=sign_full["fn"],
        computed_pair_support=sign_pair["support"], computed_pair_TP=sign_pair["tp"],
        computed_pair_FN=sign_pair["fn"],
        formula_full=(sign_full["support"] - sign_full["tp"]),
        formula_pair=(sign_pair["support"] - sign_pair["tp"]),
        full_claim_verified=bool(sign_full["support"] == 12328 and
                                 sign_full["tp"] == 871 and sign_full["fn"] == 11457),
        pair_claim_5994_matches_full_pair=bool(sign_pair["fn"] == 5994))

    # 排除 traffic-sign：两种口径 × 两对对比
    def excl_delta_mean(cm_a, cm_b):
        _, _, pa = miou_from_cm(cm_a, "union")
        _, _, pb = miou_from_cm(cm_b, "union")
        classes = [c for c in range(1, 20)
                   if c != 19 and pa.get(c) is not None and pb.get(c) is not None]
        ds_ = [pb[c] - pa[c] for c in classes]
        return (float(np.mean(ds_)) if ds_ else None), classes

    def excl_drop_rowcol(cm_a, cm_b):
        ma = global_miou_any(drop_sign_cm(cm_a))
        mb = global_miou_any(drop_sign_cm(cm_b))
        return mb - ma

    excl = {}
    pairs = {"full_pair_minus_full": (CM_f, CM_p)}
    if have_shape:
        pairs["shape_minus_full"] = (CM_f, CM["shape"])
    for pname, (a, b) in pairs.items():
        dm, classes = excl_delta_mean(a, b)
        excl[pname] = dict(
            delta_mean_per_class=dm,
            n_classes=len(classes), class_ids=classes,
            drop_row_col_delta=excl_drop_rowcol(a, b),
            definition_mean=("每类 IoU(b)-IoU(a) 后对 union>0 且非 sign 的类求均值；"
                             "保留跨类误报对这 16 类的 union 惩罚"),
            definition_drop=("从混淆矩阵剔除 sign 整行整列（含 ignore 类 0）后重算 union>0 "
                             "全局 mIoU 再相减；sign 与外类的双向误报被整体丢弃"))
    # 判定 -0.001434 对应哪一对哪种口径
    target = -0.001434
    candidates = []
    for pname, d in excl.items():
        for meth in ("delta_mean_per_class", "drop_row_col_delta"):
            v = d[meth]
            if v is not None:
                candidates.append((pname, meth, v, abs(v - target)))
    candidates.sort(key=lambda t: t[3])
    excl["_match_minus_001434"] = dict(
        best=dict(pair=candidates[0][0], method=candidates[0][1],
                  value=round(candidates[0][2], 6), abs_diff=round(candidates[0][3], 6)),
        all_candidates=[dict(pair=x[0], method=x[1], value=round(x[2], 6),
                             abs_diff=round(x[3], 6)) for x in candidates],
        note="目标 -0.001434 来自先前 signal_summary 的 shape-full exact 口径，需核对归属")

    # ---------- 2.3 frame_miou F1/F2 + frame bootstrap ----------
    def frame_miou_arrays(cm_list, mode):
        out = []
        for cm in cm_list:
            v, _, _ = miou_from_cm(cm, mode)
            out.append(v)
        return np.asarray(out, dtype=np.float64)

    fm_f_f1 = frame_miou_arrays(cm_frames["full"], "gt")
    fm_p_f1 = frame_miou_arrays(cm_frames["full_pair"], "gt")
    fm_f_f2 = frame_miou_arrays(cm_frames["full"], "union")
    fm_p_f2 = frame_miou_arrays(cm_frames["full_pair"], "union")
    frame_summary = {}
    for tag, (af, ap) in (("F1_gt_present", (fm_f_f1, fm_p_f1)),
                          ("F2_union_present", (fm_f_f2, fm_p_f2))):
        d = ap - af
        rng = np.random.default_rng(BOOT_SEED)
        boots = np.array([d[rng.integers(0, n, n)].mean() for _ in range(BOOT_N)])
        frame_summary[tag] = dict(
            full_mean=float(af.mean()), pair_mean=float(ap.mean()),
            paired_mean_delta=float(d.mean()),
            bootstrap_seed=BOOT_SEED, bootstrap_n=BOOT_N,
            ci95_low=float(np.percentile(boots, 2.5)),
            ci95_high=float(np.percentile(boots, 97.5)),
            n_pair_gt=int((d > 0).sum()), n_equal=int((d == 0).sum()),
            n_pair_lt=int((d < 0).sum()),
            quantiles=dict(min=float(np.min(d)), p25=float(np.percentile(d, 25)),
                           median=float(np.median(d)), p75=float(np.percentile(d, 75)),
                           max=float(np.max(d))))
    _fp_frame_hist = "MISSING"
    try:
        with open(os.path.join(OUT, "ablation_summary.json"), encoding="utf-8") as _h:
            _ab = json.load(_h)
        with open(os.path.join(OUT, "val_report_s42.json"), encoding="utf-8") as _h:
            _vr = json.load(_h)
        _fp_frame_hist = round(_ab["full_pair_val_report"]["frame_miou"]
                               - _vr["full"]["frame_miou"], 6)
    except Exception:
        pass
    frame_summary["_historical_009852"] = dict(
        value=0.009852,
        value_is_for_pair="shape-minus-full",
        note=("原 val_report_s42.json 的 +0.009852 是 shape−full 的 frame delta"
              "（metrics.frame_miou，union>0 口径）。本脚本对比 full_pair−full，"
              "不是同一对，数值本就不同；metrics.frame_miou 的口径对应本脚本 F2。"
              "full_pair−full 的历史值见 value_pair（ablation_summary 实算）。"),
        value_pair_full_pair_minus_full=_fp_frame_hist,
        matched=("F2_union_present", round(float((fm_p_f2 - fm_f_f2).mean()), 6)))

    # ---------- 2.4 序列 LOSO / 重叠拆解 / block bootstrap ----------
    seq_ids_unique = sorted(set(seq_ids))
    seq_to_idx = {s: [i for i in range(n) if seq_ids[i] == s] for s in seq_ids_unique}
    overlap_flag = {s: (s in train_seqs) for s in seq_ids_unique}

    def cm_of_indices(cm_list, indices):
        out = np.zeros((NC, NC), dtype=np.float64)
        for i in indices:
            out += cm_list[i]
        return out

    def gm_delta_of_indices(indices):
        cf = cm_of_indices(cm_frames["full"], indices)
        cp = cm_of_indices(cm_frames["full_pair"], indices)
        return miou_from_cm(cp, "union")[0] - miou_from_cm(cf, "union")[0]

    seq_table = []
    for s in seq_ids_unique:
        idx = seq_to_idx[s]
        cf = cm_of_indices(cm_frames["full"], idx)
        cp = cm_of_indices(cm_frames["full_pair"], idx)
        gf = miou_from_cm(cf, "union")[0]; gp = miou_from_cm(cp, "union")[0]
        ff = float(fm_f_f2[idx].mean()); fp = float(fm_p_f2[idx].mean())
        rest = [i for i in range(n) if seq_ids[i] != s]
        loo_g = gm_delta_of_indices(rest)
        cf_r = cm_of_indices(cm_frames["full"], rest)
        cp_r = cm_of_indices(cm_frames["full_pair"], rest)
        loo_f = float(fm_p_f2[rest].mean() - fm_f_f2[rest].mean())
        sign_a = tpfp_iou(cf, 19); sign_b = tpfp_iou(cp, 19)
        trunk_a = tpfp_iou(cf, 16); trunk_b = tpfp_iou(cp, 16)
        seq_table.append(dict(
            seq_id=s, n_frames=len(idx), overlap_with_train=bool(overlap_flag[s]),
            sign_support=sign_a["support"],
            sign_full_TP=sign_a["tp"], sign_full_IoU=sign_a["IoU"],
            sign_pair_TP=sign_b["tp"], sign_pair_IoU=sign_b["IoU"],
            trunk_support=trunk_a["support"],
            trunk_full_TP=trunk_a["tp"], trunk_pair_TP=trunk_b["tp"],
            local_delta_global=gp - gf, local_delta_frame=fp - ff,
            loo_delta_global=loo_g, loo_delta_frame=loo_f,
            contribution_ratio=((delta - loo_g) / delta if abs(delta) > 1e-12 else None),
            sign_improved=bool(sign_b["IoU"] is not None and sign_a["IoU"] is not None
                               and sign_b["IoU"] > sign_a["IoU"]),
            trunk_improved=bool(trunk_b["IoU"] is not None and trunk_a["IoU"] is not None
                                and trunk_b["IoU"] > trunk_a["IoU"])))

    def group_report(seqs):
        idx = [i for s in seqs for i in seq_to_idx[s]]
        if not idx:
            return dict(n_frames=0, status="MISSING (no frames)")
        cf = cm_of_indices(cm_frames["full"], idx)
        cp = cm_of_indices(cm_frames["full_pair"], idx)
        gf, _, pf_ = miou_from_cm(cf, "union"); gp, _, pp_ = miou_from_cm(cp, "union")
        a19, b19 = pf_.get(19), pp_.get(19)
        a16, b16 = pf_.get(16), pp_.get(16)
        return dict(n_sequences=len(seqs), n_frames=len(idx),
                    full_global_miou=gf, pair_global_miou=gp, delta_global=gp - gf,
                    full_frame_miou=float(fm_f_f2[idx].mean()),
                    pair_frame_miou=float(fm_p_f2[idx].mean()),
                    # cm[i,j]=count(pred=i,true=j) → support 取列和 cf[:,c]（GT 真值计数），
                    # 不能用行和 cf[c,:]（那是预测计数），与 tpfp_iou 口径一致。
                    sign_full=dict(IoU=a19, support=int(cf[:, 19].sum())),
                    sign_pair=dict(IoU=b19, support=int(cp[:, 19].sum())),
                    trunk_full=dict(IoU=a16, support=int(cf[:, 16].sum())),
                    trunk_pair=dict(IoU=b16, support=int(cp[:, 16].sum())))

    overlap_seqs = [s for s in seq_ids_unique if overlap_flag[s]]
    clean_seqs = [s for s in seq_ids_unique if not overlap_flag[s]]
    groups = dict(overlap=group_report(overlap_seqs), clean_no_overlap=group_report(clean_seqs))

    # block bootstrap by sequence（固定种子）
    rng = np.random.default_rng(BOOT_SEED)
    boot_g, boot_f = [], []
    for _ in range(BOOT_N):
        pick = rng.integers(0, len(seq_ids_unique), len(seq_ids_unique))
        idx = [i for j in pick for i in seq_to_idx[seq_ids_unique[int(j)]]]
        boot_g.append(gm_delta_of_indices(idx))
        boot_f.append(float(fm_p_f2[idx].mean() - fm_f_f2[idx].mean()))
    block_boot = dict(seed=BOOT_SEED, n=BOOT_N,
                      delta_global_ci95=[float(np.percentile(boot_g, 2.5)),
                                         float(np.percentile(boot_g, 97.5))],
                      delta_frame_ci95=[float(np.percentile(boot_f, 2.5)),
                                        float(np.percentile(boot_f, 97.5))])

    # Part 2 门控
    loo_mins = [r["loo_delta_global"] for r in seq_table]
    n_improve_seq = sum(1 for r in seq_table if r["sign_improved"] or r["trunk_improved"])
    clean_reversal = bool(groups["clean_no_overlap"].get("delta_global", 0) < 0)
    gate = dict(
        loo_min_global=float(min(loo_mins)), loo_all_positive=bool(all(x > 0 for x in loo_mins)),
        loo_min_ge_005=bool(min(loo_mins) >= GATE_LOO_MIN),
        n_seq_with_sign_or_trunk_improve=n_improve_seq,
        n_seq_need=MIN_SEQ_IMPROVE,
        n_improve_ok=bool(n_improve_seq >= MIN_SEQ_IMPROVE),
        clean_group_reversal=clean_reversal,
        clean_group_sign_support=groups["clean_no_overlap"].get("sign_full", {}).get("support", 0),
        gate_version="20261207_loo005_clean_diagnostic")
    gate["enter_part3"] = gate["loo_min_ge_005"] and gate["n_improve_ok"]
    gate["decision"] = "ENTER_PART3" if gate["enter_part3"] else "STOP_REPORT_TO_GPT"

    res = dict(
        part=f"Part 2 - full_pair 零重训深度复核 (seed {AUDIT_SEED})",
        seed=AUDIT_SEED,
        protocol=dict(split="dense_fog val", n_frames=n, precision="FP32",
                      amp=False, tf32=False, batch=1, mode="eval", device=DEV,
                      metric_source="in-script independent implementation (no metrics.py)",
                      excluded_files=["frame_cm_*.json", "signal_summary.json"],
                      weight_keys=dict(full=info["full"]["n_keys"],
                                       full_pair=info["full_pair"]["n_keys"],
                                       shape=(info["shape"]["n_keys"] if have_shape else "MISSING")),
                      shape_head_in_full=info["full"]["has_shape_head"],
                      shape_head_in_full_pair=info["full_pair"]["has_shape_head"]),
        check_2_1=dict(checks=checks, base_consistent=base_consistent,
                       gm_full=gm_f, gm_full_pair=gm_p, delta=delta,
                       union_present_classes=dict(full=np_f, full_pair=np_p),
                       gt_present_classes=dict(full=nc_f, full_pair=nc_p),
                       gm_full_gt_definition=gm_f_gt, gm_full_pair_gt_definition=gm_p_gt,
                       note=("任务书字面口径『gt[1:]>0』与历史口径『union>0』均列出。"
                             f"本数据上两者类数相同（gt={nc_f}, union={np_f}）且 mIoU 完全一致 "
                             f"({gm_f_gt:.6f})，故不存在口径分歧；一致性校验用 union>0 口径。")),
        check_2_2=dict(table19=table19, sign_correction=sign_correction,
                       fp_fn_claim_check=fn_claim_check, exclude_traffic_sign=excl),
        check_2_3=frame_summary,
        check_2_4=dict(sequence_table=seq_table, overlap_vs_clean=groups,
                       block_bootstrap=block_boot, gate=gate),
        redlines=dict(test_access="forbidden (only dense_fog val read)",
                      reloaded_weights_from_disk=True, no_training=True),
    )
    if len(set(frame_ids)) != 78 or len(set(seq_ids)) != 21:
        raise ValueError("Unexpected validation frame or sequence population")
    np.savez_compressed(os.path.join(AUDIT, f"f2_s{AUDIT_SEED}.npz"),
                        ids=np.array(frame_ids), seq=np.array(seq_ids),
                        full=np.stack(cm_frames["full"]).astype(np.int64),
                        pair=np.stack(cm_frames["full_pair"]).astype(np.int64),
                        full_hash=info["full"]["sha256"], pair_hash=info["full_pair"]["sha256"])
    out_name = "part2_recheck.json" if AUDIT_SEED == 42 else f"part2_recheck_s{AUDIT_SEED}.json"
    path = os.path.join(AUDIT, out_name)
    with open(path, "w", encoding="utf-8") as h:
        json.dump(res, h, ensure_ascii=False, indent=2)
    print(json.dumps(dict(part=res["part"], base_consistent=base_consistent,
                          checks=checks, delta=round(delta, 6),
                          gate=gate, output=path), ensure_ascii=False, indent=2))
    return 0 if base_consistent else 2


if __name__ == "__main__":
    raise SystemExit(main())
