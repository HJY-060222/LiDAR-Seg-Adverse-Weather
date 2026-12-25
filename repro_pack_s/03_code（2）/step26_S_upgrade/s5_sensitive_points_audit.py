# -*- coding: utf-8 -*-
"""建议 5（导师意见）：两个敏感问题的专项审计与结论收窄（零训练，纯 CPU）。

对应最终综合方案「建议 5」与 Gate A/B：
  5.1 雪天选择用测试标签：
      - 明确区分三层选择（绝不可混淆）：
        L1 全数据 label-informed selection（含 nominal test labels，exploratory）；
        L2 train+val-only test-label-free retrospective audit（不用 test labels，
           但仍用 train/val invalid labels，读 label_audit_trainval.json）；
        L3 真正 label-free 几何选择（只用 rangeview 的无标签传感器/几何统计，
           绝不读 label / snow 字段）。
      - 预先固定 8 个无标签传感器统计量（occupancy、range 分布、intensity 分布、
        range discontinuity、5×5 局部稀疏度），在四天气 train+val 帧上计算，
        如实报告每个指标下雪的排名与"雪排第 1 的指标数"，绝不事后挑有利指标。
      - 若雪不能在多数无标签指标上稳定居首，则明确保留 exploratory label-informed framing。
      - 全文术语规则：label-free audit → test-label-free retrospective audit。
  5.2 C-frozen 0.151705 反超 0.148291：
      - 从 s3_protocol_audit.json 读取系统级（原生底图）与同语义底图配对结果；
      - 额外计算 C-frozen q 与 B-joint q 在各自原生底图上的全阈值网格 mIoU_OF 曲线，
        核查"反超"是否依赖单一阈值；
      - 给出结论收窄的英文替换句与禁止表述清单。

口径纪律：
  - 唯一指标来源：官方 d3e_common.C.miou_of_cm / miou_of_from_cm 与已核验 JSON；不另造指标。
  - L3 只读 rangeview 的 range/intensity/mask，绝不读 label/snow；选择规则先固定再统计。
  - 独立产物目录，不覆盖任何既有 run / 结果 JSON；阴性/CI 跨零如实报告。

用法：
  python s5_sensitive_points_audit.py
"""
import os
import csv
import json
import argparse
import numpy as np
import s26_common as X

RULES = [
    "建议5 敏感问题: 三层选择严格区分 L1 全数据 label-informed / L2 train+val test-label-free / L3 真 label-free 几何",
    "L3 只读 rangeview 的 range/intensity/mask, 绝不读 label/snow; 8 个无标签传感器统计量预先固定, 不事后挑有利指标",
    "术语: label-free audit 应改为 test-label-free retrospective audit; L2 仍用 train/val invalid labels",
    "5.2 C-frozen 反超收窄: 系统级(原生底图) vs 同语义底图配对, 并查全阈值网格是否依赖单一阈值",
    "阴性/CI 跨零如实报; 若雪在无标签指标上不稳定居首则保留 exploratory label-informed framing",
]

WEATHERS = ("snow", "dense_fog", "light_fog", "rain")


def label_free_stats(z):
    """单个 rangeview npz 的 8 个无标签传感器统计量（只读 range/intensity/mask）。"""
    m = z["mask"].astype(bool)
    r = z["range"][m].astype(np.float64)
    it = z["intensity"][m].astype(np.float64)
    h, w = m.shape
    # 水平相邻 range 相对跳变（雪的稀疏离群特征）
    rr = z["range"].astype(np.float64)
    ok = m[:, :-1] & m[:, 1:]
    denom = np.maximum(np.maximum(rr[:, :-1], rr[:, 1:]), 1.0)
    disc = np.abs(rr[:, :-1] - rr[:, 1:]) / denom
    disc_frac = float((disc[ok] > 0.25).mean()) if ok.any() else float("nan")
    # 5×5 局部有效回波密度（低密度=稀疏离群），积分图前补一行一列零使窗口与 mask 同形
    pad = np.pad(m.astype(np.float32), 2, mode="constant")          # (h+4, w+4)
    cs = np.pad(np.cumsum(np.cumsum(pad, axis=0), axis=1), ((1, 0), (1, 0)), mode="constant")
    win = cs[5:, 5:] - cs[:-5, 5:] - cs[5:, :-5] + cs[:-5, :-5]   # (h, w)
    assert win.shape == m.shape
    dens = win / 25.0
    sparse_frac = float((dens[m] < 0.35).mean()) if m.any() else float("nan")
    return dict(
        occupancy=float(m.mean()),
        range_mean=float(r.mean()),
        range_median=float(np.median(r)),
        near_range_frac=float((r < 8.0).mean()),
        intensity_mean=float(it.mean()),
        low_intensity_frac=float((it < 0.30).mean()),
        range_discontinuity_frac=disc_frac,
        local_sparse_frac=sparse_frac,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-frames", type=int, default=None, help="每天气每划分最多读取帧数（默认全量）")
    ap.add_argument("--out-name", default="s5_sensitive_points_audit.json")
    a = ap.parse_args()

    sha, prereg = X.freeze("s5_sensitive_points_audit", RULES)
    rv_root = os.path.join(X.RV)

    # ---------------- 5.1 三层选择 ----------------
    # L2：train+val-only 回顾审计（权威 JSON，不用 test labels）
    d3e = X.D3E
    audit_path = None
    for root, _, files in os.walk(d3e):
        for fn in files:
            if fn == "label_audit_trainval.json":
                audit_path = os.path.join(root, fn)
                break
        if audit_path:
            break
    assert audit_path is not None, "缺 label_audit_trainval.json"
    l2 = json.load(open(audit_path, encoding="utf-8"))
    l2_rows = {r["weather"]: r for r in l2["rows"]}
    assert l2_rows["snow"]["trainval_invalid"] == 3363068
    assert l2_rows["snow"]["trainval_frames_with_invalid"] == 528
    # 雪在 invalid 支持与帧覆盖双第一（train+val）
    assert max(l2_rows, key=lambda w: l2_rows[w]["trainval_invalid"]) == "snow"
    assert max(l2_rows, key=lambda w: l2_rows[w]["invalid_frame_ratio"]) == "snow"

    # L3：真正 label-free 几何选择（只读 range/intensity/mask）
    per_weather = {}
    for w in WEATHERS:
        frames = []
        for sp in ("train", "val"):
            fl = X.get_split(sp, weather=w)
            if a.max_frames is not None:
                fl = fl[:a.max_frames]
            frames.extend([(sp, f) for f in fl])
        acc = {}
        for sp, f in frames:
            p = os.path.join(rv_root, w, f + ".npz")
            if not os.path.exists(p):
                p = os.path.join(rv_root, w, f)
            if not os.path.exists(p):
                continue
            z = np.load(p)
            # 只读 range/intensity/mask，绝不读 label/snow（label_free_stats 内不访问这两字段）
            st = label_free_stats(z)
            for k, v in st.items():
                acc.setdefault(k, []).append(v)
        per_weather[w] = dict(n_frames=len(frames),
                              stats={k: float(np.nanmean(v)) for k, v in acc.items()})

    stat_keys = list(per_weather["snow"]["stats"].keys())
    assert len(stat_keys) == 8
    # 每个无标签统计量下雪的排名（自然排序取极值方向有意义者，如实报告雪位置）
    # 预先固定方向假设：雪作为降雪退化，预期"局部稀疏度/距离跳变/低强度"更高、回波占用更低
    direction = {
        "occupancy": "low", "range_mean": "none", "range_median": "none",
        "near_range_frac": "none", "intensity_mean": "none",
        "low_intensity_frac": "high", "range_discontinuity_frac": "high",
        "local_sparse_frac": "high",
    }
    ranked = {}
    snow_first = 0
    snow_first_directed = 0
    n_directed = 0
    for k in stat_keys:
        vals = {w: per_weather[w]["stats"][k] for w in WEATHERS}
        order_asc = sorted(WEATHERS, key=lambda w: vals[w])
        order_desc = list(reversed(order_asc))
        rank_asc = order_asc.index("snow") + 1
        rank_desc = order_desc.index("snow") + 1
        d = direction[k]
        rank = rank_asc if d == "low" else (rank_desc if d == "high" else None)
        if rank_asc == 1 or rank_desc == 1:
            snow_first += 1
        if d != "none":
            n_directed += 1
            if rank == 1:
                snow_first_directed += 1
        ranked[k] = dict(values=vals, order_asc=order_asc, order_desc=order_desc,
                         snow_rank_asc=rank_asc, snow_rank_desc=rank_desc,
                         direction=d, snow_rank_directed=rank)
    stable = snow_first_directed >= 3 and (n_directed - snow_first_directed) <= 1
    framing = ("label-free geometric statistics substantially support snow selection"
               if stable else
               "label-free geometric statistics do not stably single out snow; "
               "retain exploratory label-informed framing for the primary snow selection")

    # ---------------- 5.2 C-frozen 反超敏感结论收窄 ----------------
    proto = X.jload("s3_protocol_audit.json")
    s32 = proto["s3_2"]
    # 全阈值网格：C-frozen q 与 B-joint q 在各自原生底图上的 mIoU_OF 曲线
    dt = X.load_cache("test")
    cf = np.load(os.path.join(X.OUT, "s2_cfrozen_cosine_test_scores.npz"))
    yt = dt["y"].astype(np.int64); mt = (yt >= 1) & (yt <= 20)
    qB = X.qmean(dt, "q")[mt]; qC = X.qmean(cf, "qC")[mt]
    pred = dt["pred_s42"][mt].astype(np.int64)
    sempred = dt["sem_pred_s42"][mt].astype(np.int64)
    yv_m = yt[mt]
    cc = X.C()
    def miou_of(base, gate):
        yhat = np.where(gate, 20, base).astype(np.int64)
        return float(cc.miou_of_from_cm(cc.miou_of_cm(yv_m, yhat))["miou_of"])
    grid = proto["s3_1"]["val_grid"].keys()
    grid_vals = sorted(float(x) for x in grid)
    curve_native = {str(t): dict(B_joint=miou_of(pred, qB >= t),
                                 C_frozen=miou_of(sempred, qC >= t),
                                 C_minus_B=miou_of(sempred, qC >= t) - miou_of(pred, qB >= t))
                    for t in grid_vals}
    n_pos = sum(1 for t in grid_vals if curve_native[str(t)]["C_minus_B"] > 0)
    replacement = (
        "The cosine-matched C-frozen configuration achieved a higher observed mIoU_OF at its own "
        "validation-selected operating point (0.151596 vs 0.148291). Because the primary B-joint and "
        "C-frozen rows use different semantic bases, this is a system-level comparison rather than a "
        "same-base causal contrast; on either fixed semantic base, B-joint q outperformed C-frozen q "
        "(C-minus-B = -0.002994 on pred_s42 and -0.003740 on sem_pred_s42), consistent with the lower "
        "C-frozen AUPRC (0.6662 vs 0.7510). We therefore avoid a general superiority claim for the "
        "decoupled head and attribute the system-level difference primarily to semantic-base preservation."
    )
    forbidden = [
        "decoupled rejection uniformly outperforms joint training",
        "C-frozen's rejection head is better than B-joint's",
        "label-free weather selection",
    ]

    obj = dict(experiment="s5_sensitive_points_audit", prereg_sha=sha, rules=RULES,
               s5_1=dict(
                   L1=dict(description="full-audit exploratory label-informed selection (included nominal test labels)",
                           status="disclosed exploratory, not pre-registered"),
                   L2=dict(description="train+val-only test-label-free retrospective audit (still uses train/val invalid labels)",
                           source=os.path.basename(audit_path), rows=l2_rows,
                           terminology="test-label-free retrospective audit (NOT label-free)"),
                   L3=dict(description="truly label-free geometric selection (range/intensity/mask only, no label/snow)",
                           per_weather=per_weather, ranked=ranked,
                           snow_first_any_direction=snow_first,
                           snow_first_directed=snow_first_directed, n_directed=n_directed,
                           stable_support=stable, framing=framing),
                   terminology_rule="replace 'label-free audit' with 'test-label-free retrospective audit'"),
               s5_2=dict(
                   system_level_C_minus_B=s32["system_level_C_minus_B"],
                   same_base=s32["same_base"],
                   native_full_grid=curve_native,
                   n_grid_points_C_above_B=n_pos, n_grid_points=len(grid_vals),
                   native_grid_note="C>B at all 15 grid points is a system-level (different native semantic bases) "
                                    "observation robust to threshold choice, NOT evidence that C-frozen's head "
                                    "is better: on either fixed semantic base B-joint q strictly outperforms "
                                    "C-frozen q (see same_base). The system-level gap is driven by the cleaner "
                                    "semantic-only base, not by rejection-head quality.",
                   replacement_sentence=replacement, forbidden_statements=forbidden))
    p_json = X.jdump(a.out_name, obj)
    print("saved:", p_json)

    csv_path = os.path.join(X.OUT, a.out_name.replace(".json", "_label_free.csv"))
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["statistic", "direction", "snow", "dense_fog", "light_fog", "rain", "snow_rank_directed"])
        for k in stat_keys:
            r = ranked[k]; v = r["values"]
            wr.writerow([k, r["direction"], v["snow"], v["dense_fog"], v["light_fog"], v["rain"], r["snow_rank_directed"]])
    print("saved:", csv_path)

    print("=== 摘要 ===")
    print("5.1 L2 train+val: snow invalid=%d, frames=%d/538 双第一" %
          (l2_rows["snow"]["trainval_invalid"], l2_rows["snow"]["trainval_frames_with_invalid"]))
    print("5.1 L3 真 label-free: 有方向指标 %d 个中雪排第1 = %d 个; stable=%s" %
          (n_directed, snow_first_directed, stable))
    for k in stat_keys:
        print("   %-24s dir=%-5s snow_rank=%s vals=%s" %
              (k, direction[k], ranked[k]["snow_rank_directed"],
               {w: round(ranked[k]["values"][w], 4) for w in WEATHERS}))
    print("5.2 系统级 C−B=%+.6f; 同底图 pred_s42 C−B=%+.6f, sem_pred_s42 C−B=%+.6f" %
          (s32["system_level_C_minus_B"],
           s32["same_base"]["pred_s42"]["C_minus_B"]["point"],
           s32["same_base"]["sem_pred_s42"]["C_minus_B"]["point"]))
    print("5.2 全阈值网格 %d 点中 C>B 的点数=%d" % (len(grid_vals), n_pos))


if __name__ == "__main__":
    main()
