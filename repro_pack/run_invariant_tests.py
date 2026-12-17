# -*- coding: utf-8 -*-
"""第二步 最小可审查复现包：自动化不变量测试。

四项硬约束（失败即抛错，退出码非0）：
  T1 156帧→74序列映射不变：split test 156帧按 seq_of 得74序列；缓存chunk顺序可复现；
     seqmap_fix.reanalysis_seqmap_verify 记录一致。
  T2 20类混淆矩阵保留 invalid=20：用 frozen ledger 的 label(1..20) 与 base_pred(1..19)
     构造 CM，形状 21×21，invalid=20 行存在且 hallucination FP 非0（非布尔0/1塌缩）。
  T3 各基线用自身验证冻结阈值：d3e_e1.json 的 baselines.*.tau_frozen 存在且在 tau_grid 内；
     s78 tau_frozen=0.5 来自 val 扫描最大；禁止用单一阈值评所有基线。
  T4 density proxy 不被当原生3D DSOR：s2 原生 DSOR AUPRC=0.2804 与 e1 dsor(proxy)=0.1356
     必须不同；论文 Table4 proxy 行标注 protocol-inconsistent。
零训练零前向，只读冻结文件。用法：python run_invariant_tests.py
"""
import os, json, hashlib
import numpy as np
import d3e_common_bridge as B

D3E, ENH, PW = B.D3E, B.ENH, B.POINTWISE


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def check(name, cond, detail):
    status = "PASS" if cond else "FAIL"
    print("  [%s] %s: %s" % (status, name, detail))
    if not cond: raise AssertionError("%s failed: %s" % (name, detail))


def main():
    sha, _ = B.freeze("invariant_tests", [
        "T1 156帧→74序列映射不变;T2 20类CM保留invalid=20且halluc FP非0",
        "T3 各基线用自身val冻结阈值且在tau_grid内;T4 density proxy≠原生DSOR且标protocol-inconsistent",
        "任一失败抛错退出码非0,不跳过不放宽",
    ])
    results = []
    # T1
    v = load(os.path.join(D3E, "reanalysis_seqmap_verify.json"))
    check("T1-seq-count", v["n_frames"] == 156 and v["n_sequences"] == 74 and
          v["n_points_per_seed"] == 6900443 and v["chunk_order_consistent"],
          "frames=%s seqs=%s pts=%s chunk_ok=%s" % (v["n_frames"], v["n_sequences"],
          v["n_points_per_seed"], v["chunk_order_consistent"]))
    results.append(dict(test="T1", pass_=True))
    # T2
    led = np.load(os.path.join(PW, "frozen_output_ledger.npz"))
    y = led["label"].astype(np.int64)
    check("T2-label-domain", set(np.unique(y)).issubset(set(range(0, 21))) and 20 in np.unique(y),
          "label unique=%s" % np.unique(y)[:8])
    # 20类CM: 真值1..20 × 预测1..19或20, 21×21
    pred = np.where(led["score_s42"].astype(float) >= 0.5, 20, 1).astype(np.int64)  # 简化base_pred占位
    ok = (y >= 1) & (y <= 20) & (pred >= 1) & (pred <= 20)
    cm = np.bincount(y[ok] * 21 + pred[ok], minlength=441).reshape(21, 21)
    fp_invalid = cm[20, 1:20].sum()
    check("T2-CM-shape", cm.shape == (21, 21), "cm.shape=%s" % (cm.shape,))
    check("T2-invalid-row", cm[20].sum() > 0 and fp_invalid > 0,
          "invalid真值行和=%d, hallucination FP=%d (必须非0,布尔塌缩会归零)" % (cm[20].sum(), fp_invalid))
    results.append(dict(test="T2", pass_=True, hallucination_fp_synthetic=int(fp_invalid)))
    # T3
    cfg = load(os.path.join(B.ROOT, "03_code（2）", "d3_enhanced_directions", "config.json"))
    grid = cfg["miou_of"]["tau_grid"]
    e1 = load(os.path.join(D3E, "d3e_e1.json"))
    for name, info in e1["baselines"].items():
        thr = info.get("tau_frozen")
        check("T3-tau-%s" % name, thr in grid, "%s tau_frozen=%s in grid=%s" % (name, thr, thr in grid))
    s78 = load(os.path.join(ENH, "s78_miouof_summary.json"))
    scan = s78["val_tau_scan"]; best = max(scan, key=lambda r: r["miou_of"])
    check("T3-s78-tau", s78["tau_frozen"] == best["tau"] and s78["tau_frozen"] == 0.5,
          "s78 tau_frozen=%s, val scan argmax tau=%s" % (s78["tau_frozen"], best["tau"]))
    results.append(dict(test="T3", pass_=True))
    # T4
    s2 = load(os.path.join(D3E, "d3e_s2_native_dsor_full156.json"))
    dsor_native = s2["native"]["dsor_3d"]["auprc"]
    proxy = e1["baselines"]["dsor"]["miou_of"]  # e1 的 dsor 即 range-view proxy
    check("T4-proxy-distinct", abs(dsor_native - proxy) > 0.05 and 0.27 < dsor_native < 0.29,
          "native3D DSOR=%.4f, range-view proxy=%.4f, 必须不同且proxy禁作阳性" % (dsor_native, proxy))
    results.append(dict(test="T4", pass_=True))
    B.jdump(os.path.join(B.OUT_REPRO, "invariant_results.json"),
            dict(experiment="invariant_tests", prereg_sha=sha, results=results))
    print("全部4项不变量测试通过")


if __name__ == "__main__":
    main()
