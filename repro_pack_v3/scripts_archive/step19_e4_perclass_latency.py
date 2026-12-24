# -*- coding: utf-8 -*-
"""E4：逐类 IoU_OF 分解 + 部署开销实测，回应"增益不可解释/部署成本未知"。

A) 逐类分解（零重训，缓存现算）：B_gated−B_no_reject 与 C_gated−S_no_reject 两对，
   19 类逐一报 support、IoU_OF 前后值与 delta、FI 与幻觉误报变化，
   并给出增益/损失最大的类别排序——把 +0.006 的 pooled 增益落到可解释的类别结构上。
B) 部署开销（seed-42 checkpoint，真实 val 帧，batch=1，warmup=10，实测 50 次）：
   联合双头模型 vs semantic-only 骨干的单帧延迟 mean±sd、参数量、
   （CUDA 可用时）峰值显存；dec head 参数量单独列出。
   ensemble 成本为解析值（3× 单模型前向），不重复实测。
产物：e4_perclass_latency.json。
用法：python e4_perclass_latency.py
"""
import os, time
import numpy as np
import torch
import floor_common as F   # 必须先导入：其内部注入 step12_p1 路径与 EXP_ROOT
import p1_common as S

WARMUP, ITERS = 10, 50


def perclass_pair(y, yhat_before, yhat_after, label):
    a = F.per_class_table(y, yhat_before)
    b = F.per_class_table(y, yhat_after)
    rows = []
    for i, c in enumerate(range(1, 20)):
        rows.append(dict(class_id=c, name=F.CLASS_NAMES[i],
                         support=int(b["support"][i]),
                         iou_before=float(a["iou"][i]), iou_after=float(b["iou"][i]),
                         delta=float(b["iou"][i] - a["iou"][i]),
                         fi_after=int(b["fi"][i]),
                         fp_invalid_reduction=int(a["fp_invalid"][i] - b["fp_invalid"][i])))
    improved = sorted([r for r in rows if r["delta"] > 0], key=lambda r: -r["delta"])
    hurt = sorted([r for r in rows if r["delta"] < 0], key=lambda r: r["delta"])
    print("  [E4] %s：改善类数=%d，受损类数=%d；最大改善=%s(%+.4f)，最大受损=%s"
          % (label, len(improved), len(hurt),
             improved[0]["name"] if improved else "无",
             improved[0]["delta"] if improved else 0.0,
             hurt[0]["name"] + "(%+.4f)" % hurt[0]["delta"] if hurt else "无"), flush=True)
    return dict(pair=label, per_class=rows,
                top_gains=[r["name"] for r in improved[:3]],
                top_losses=[r["name"] for r in hurt[:3]],
                n_improved=len(improved), n_hurt=len(hurt))


def time_model(fn):
    for _ in range(WARMUP):
        fn()
    if S.DEV == "cuda":
        torch.cuda.synchronize()
    ts = []
    for _ in range(ITERS):
        t0 = time.perf_counter()
        fn()
        if S.DEV == "cuda":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(ts)
    return dict(ms_mean=float(arr.mean()), ms_sd=float(arr.std(ddof=1)),
                ms_median=float(np.median(arr)), iters=ITERS, warmup=WARMUP, batch=1)


def peak_mib(fn):
    if S.DEV != "cuda":
        return None
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return float(torch.cuda.max_memory_allocated() / (1024 ** 2))


def latency():
    from d3e_s1_semantic_only import SemanticOnly
    joint = S.DecidabilityNetCE().to(S.DEV)
    pj = os.path.join(S.RUNS_CE_B, "B_s42", "best.pth")
    joint.load_state_dict(torch.load(pj, map_location=S.DEV, weights_only=True))
    joint.eval()
    sem = SemanticOnly().to(S.DEV)
    ps = os.path.join(S.RUNS_SEM, "s42", "best.pth")
    sem.load_state_dict(torch.load(ps, map_location=S.DEV, weights_only=True))
    sem.eval()

    ds = S.ABDataset(S.split_frames("val")[:1])
    x5 = ds[0][0].unsqueeze(0).to(S.DEV)
    geo = S.geo_of(x5)

    def run_joint():
        with torch.no_grad():
            joint(x5, geo)

    def run_sem():
        with torch.no_grad():
            sem.seg(x5)

    tj, ts = time_model(run_joint), time_model(run_sem)
    n_joint = int(sum(p.numel() for p in joint.parameters()))
    n_dec = int(sum(p.numel() for p in joint.dec.parameters()))
    n_sem = int(sum(p.numel() for p in sem.parameters()))
    out = dict(device=S.DEV, input_frame="snow val 第1帧（真实 range-view，batch=1）",
               joint_dual_head=dict(latency=tj, params=n_joint,
                                    peak_mem_mib=peak_mib(run_joint)),
               semantic_only=dict(latency=ts, params=n_sem,
                                  peak_mem_mib=peak_mib(run_sem)),
               dec_head_params=n_dec,
               latency_overhead_ms=tj["ms_mean"] - ts["ms_mean"],
               latency_overhead_pct=(tj["ms_mean"] - ts["ms_mean"]) / ts["ms_mean"] * 100.0,
               param_overhead_pct=(n_joint - n_sem) / n_sem * 100.0,
               ensemble_cost_note="三 seed ensemble 为零训练基线的 3× 前向成本（解析值，未重复实测）")
    print("  [E4] 延迟：joint=%.2fms ± %.2f，semantic-only=%.2fms ± %.2f，开销=%.2fms(%.2f%%)；"
          "dec head 参数=%d" % (tj["ms_mean"], tj["ms_sd"], ts["ms_mean"], ts["ms_sd"],
                                out["latency_overhead_ms"], out["latency_overhead_pct"],
                                n_dec), flush=True)
    return out


def main():
    F.freeze("e4_perclass_latency", [
        "逐类分解：B_gated−B_no_reject 与 C_gated−S_no_reject，同一 CM 构造",
        "延迟：seed-42 checkpoint，snow val 真实帧 batch=1，warmup=10，实测50次取 mean±sd",
        "B_gated 硬锚定矩阵A（经 learned_reference）",
    ])
    ref = F.learned_reference()
    ct = F.cache("test")
    y, base = ref["y"], ref["base"]
    sem_base = ct["sem_pred_s42"].astype(np.int64)
    c_gated = F.closedloop(sem_base, F.qmean(ct, "qC"), ref["tau"])

    pairs = [perclass_pair(y, base, ref["yhat"], "B_gated-B_no_reject"),
             perclass_pair(y, sem_base, c_gated, "C_gated-S_no_reject")]
    lat = latency()

    obj = dict(experiment="e4_perclass_latency",
               question="pooled 增益的类别结构是什么？辅助 head 的真实部署开销是多少？",
               perclass=pairs, deployment=lat)
    F.jdump("e4_perclass_latency.json", obj)
    print("E4 完成。", flush=True)


if __name__ == "__main__":
    main()
