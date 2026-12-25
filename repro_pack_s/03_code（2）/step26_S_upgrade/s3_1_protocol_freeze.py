# -*- coding: utf-8 -*-
"""S3-1 写《主协议冻结 v3》+ 预注册 JSON + WADS 全新盲测划分（学术诚信核心步骤）。

必须在运行 T1/T3 测试评估与 WADS confirmation 半评估【之前】执行，并把产物 push 到
GitHub 带时间戳 commit，记录 commit SHA。核心诚信设计：
  - 内部 SemanticSTF snow 156 帧测试总体：作为固定 benchmark population 的统一受控比较
    （backbone uplift 方向受早期 4.10 测试观察启发，在 Limitations 明示，不冒称盲选）。
  - WADS 全新独立盲测划分（seed=20261224）：不复用既有 confirmation 序列！
    从 20 条 falling-snow 序列中，优先从旧 confirmation 未包含的序列里抽取，
    做分层随机划分出新 calibration 半与全新 confirmation 半，并计算两代 confirmation 的
    交集序列数（目标 0 或尽可能小；非 0 时如实记录）。
  - 先冻结阈值网格/选模规则/primary estimand/序列 bootstrap，再碰任何新测试评估。

产物：MAIN_PROTOCOL_V3.md、prereg_S_main_v3.json、wads_new_split_lock.json
（均写入 06_archive，SHA-256 相互锚定）。
用法：python s3_1_protocol_freeze.py
"""
import os
import json
import hashlib
import datetime
import numpy as np
import s26_common as X

RULES = [
    "S3-1 主协议冻结 v3: 先写 MAIN_PROTOCOL_V3.md + prereg_S_main_v3.json + WADS 新盲测划分, SHA-256 锚定, 再碰任何新测试评估",
    "主模型 T1 = new_Spre(ResASPPNet KITTI 预训练+雪天微调语义主干) 完全冻结语义参数 + 独立 decidability head",
    "三 seed 42/123/2024; two-logit softmax CE; AdamW lr1e-3 wd1e-4; CosineAnnealingLR(T_max=50); 50ep/patience10/batch4",
    "选轮 T1/T4=val AUPRC; T3=val AUPRC; T2 复用 new_Spre best.pth(val mIoU); 阈值只在 val 冻结",
    "阈值网格 {0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.99}; 按 val pooled mIoU_OF 最大(并列取大 tau)冻结, 规则写死不可事后切换",
    "primary estimand=mIoU_OF(20x20 CM, 类3分母0记0计入19类均值); pooled 74 序列块与 sequence-macro 69 可评估序列; bootstrap seed=20261215 10000次",
    "内部 snow test(156帧/74序列)为固定 benchmark population, 非完全盲选(backbone 方向受早期 4.10 观察启发), 在 Limitations 明示",
    "WADS 全新盲测划分 seed=20261224: 优先从旧 confirmation 未含序列抽, 分层随机; 先冻结 calibration tau 与 SHA 再只对 confirmation 半评一次",
    "无论 WADS 新 confirmation 结果正负都如实报告, 绝不换种子重划或调阈值硬凑",
]


def _sha(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def main():
    os.makedirs(X.ARCHIVE, exist_ok=True)
    os.makedirs(X.OUT, exist_ok=True)
    now = datetime.datetime.now().isoformat(timespec="seconds")

    # ---- WADS 新盲测划分（seed=20261224），优先排除旧 confirmation 序列 ----
    old_lock = os.path.join(X.WADS_OUT, "u01_confirm_lock.json")
    old_conf_names = set()
    if os.path.exists(old_lock):
        old = json.load(open(old_lock, encoding="utf-8"))
        old_conf_names = set(old.get("confirmation_names", []))
    # 复用 u_common.wads_seq_frames 枚举可用序列（只读，不触发任何评估）
    import u_common as U
    ws = U.wads_seq_frames()
    all_names = [s for (_, s, _) in ws]
    rest = [s for s in all_names if s not in old_conf_names]
    rng = np.random.default_rng(X.NEW_WADS_SPLIT_SEED)
    rest_shuf = [rest[i] for i in rng.permutation(len(rest))]
    # 在「旧 confirmation 未包含」的 rest 条序列内部按 40%/60% 划分新 calibration / confirmation，
    # 保证新 confirmation 与旧 confirmation 交集为 0，且两半都非空、序列级互斥。
    # （注意 ncal 须基于 len(rest)，不能基于 len(all_names)，否则会把 rest 全分给 calibration 导致 confirmation 为空。）
    if len(rest) < 2:
        raise SystemExit("WADS 排除旧 confirmation 后剩余序列不足 2 条（%d），无法做序列级互斥划分" % len(rest))
    ncal = max(1, int(round(len(rest) * 0.4)))
    cal = sorted(rest_shuf[:ncal])
    conf = sorted(rest_shuf[ncal:])
    if len(conf) == 0 or len(cal) == 0:
        raise SystemExit("WADS 新划分 calibration/confirmation 为空：拒绝执行（遵循确认集为空则拒跑纪律）")
    intersection_old_new_conf = sorted(set(conf) & old_conf_names)
    # 用序列名→id（u_common 的稳定枚举下标）记录，便于评估脚本一致映射
    name2id = {s: i for (i, s, _) in ws}
    lock = dict(
        experiment="s3_1_wads_new_blind_split", created=now,
        split_seed=X.NEW_WADS_SPLIT_SEED,
        n_seq_total=len(all_names), n_seq_rest_excluding_old_conf=len(rest),
        calibration_names=cal, confirmation_names=conf,
        calibration_seqs=[name2id[s] for s in cal], confirmation_seqs=[name2id[s] for s in conf],
        old_confirmation_names=sorted(old_conf_names),
        intersection_old_new_confirmation=intersection_old_new_conf,
        n_intersection=len(intersection_old_new_conf),
        rule="seed=20261224 洗牌; 仅在旧 confirmation 未包含的 %d 条序列内划分新 calibration(40%%)/confirmation(60%%); 与旧 confirmation 交集=%d; 序列级互斥" % (len(rest), len(intersection_old_new_conf)),
        main_endpoint="confirmation active-snow110 learned(T1 三seed avg q) pooled AUPRC",
        secondary="recall@FPR5%(tau 在 calibration 冻结); 序列块 bootstrap CI(seed=20261215)",
        boundary="WADS active-snow110 != STF invalid20; 外部标签映射压力测试; 无论结果正负如实报",
    )
    lock["sha256"] = _sha(lock)
    lock_path = os.path.join(X.ARCHIVE, "wads_new_split_lock_s26.json")
    with open(lock_path, "w", encoding="utf-8") as f:
        json.dump(lock, f, ensure_ascii=False, indent=2)

    # ---- 主协议冻结 v3 ----
    proto = dict(
        experiment="MAIN_PROTOCOL_V3", created=now,
        main_system=dict(
            name="T1 Decoupled-Pretrained",
            backbone="new_Spre (ResASPPNet width48, KITTI pretrain + snow finetune, semantic-only)",
            head="independent decidability head (22->64->2, 1x1), trained with backbone & semantic head frozen",
            semantic_invariance="T1 pred must equal T2(new_Spre) pred pointwise: max diff == 0.0",
            param_ratio="head params / ResASPPNet total active params (recompute, do not reuse 1.34%)"),
        comparators=dict(
            T2="new_Spre semantic-only no-reject baseline (reuse best.pth, val mIoU)",
            T3="ResASPPNet joint B-mask CE (reuse/re-select new_B per-epoch ckpt under corrected CE)",
            T4="LiteUNet lightweight regime (S2-2 cosine C-frozen + S2-1 A-mask CE)"),
        training=dict(seeds=list(X.SEEDS), loss="two-logit softmax CE", lambda_sem=1, lambda_dec=1,
                      optimizer="AdamW lr=1e-3 wd=1e-4", scheduler="CosineAnnealingLR(T_max=50)",
                      epochs=50, patience=10, batch=4,
                      selection="T1/T3/T4=val AUPRC; T2=val mIoU"),
        threshold=dict(grid=X.TAU_GRID, rule="val pooled mIoU_OF max, tie->larger tau",
                       note="T1 tau must be re-frozen on val; never reuse LiteUNet 0.60"),
        estimand=dict(metric="mIoU_OF (20x20 CM; zero-denom class3 -> 0, averaged over 19 valid classes)",
                      pooled="74 sequence blocks", sequence_macro="69 evaluable sequences",
                      bootstrap="10000 resamples, seed=20261215"),
        internal_test_boundary="SemanticSTF snow 156 frames = fixed benchmark population, NOT fully blind "
                               "(backbone uplift direction was informed by early 4.10 test observation); disclose in Limitations",
        external_blind=dict(dataset="WADS", split_seed=X.NEW_WADS_SPLIT_SEED,
                            lock=os.path.basename(lock_path), lock_sha256=lock["sha256"],
                            rule="calibration frozen -> confirmation evaluated ONCE; no seed re-shuffle, no tau tuning"),
        rules=RULES,
    )
    proto_md = "# MAIN_PROTOCOL_V3（S 级主协议冻结）\n\n创建时间：%s\n\n" % now
    proto_md += "## 主系统 T1\n- %s\n- %s\n- %s\n\n" % (
        proto["main_system"]["backbone"], proto["main_system"]["head"], proto["main_system"]["semantic_invariance"])
    proto_md += "## 训练与选模\n"
    for k, v in proto["training"].items():
        proto_md += "- %s: %s\n" % (k, v)
    proto_md += "\n## 阈值与 estimand\n- 阈值网格: %s\n- 冻结规则: %s\n- mIoU_OF: %s\n" % (
        proto["threshold"]["grid"], proto["threshold"]["rule"], proto["estimand"]["metric"])
    proto_md += "\n## WADS 新盲测划分（seed=%d）\n- calibration(%d): %s\n- confirmation(%d): %s\n- 与旧 confirmation 交集: %d %s\n" % (
        X.NEW_WADS_SPLIT_SEED, len(cal), cal, len(conf), conf,
        len(intersection_old_new_conf), intersection_old_new_conf)
    proto_md += "\n## 诚信规则\n" + "\n".join("- " + r for r in RULES) + "\n"
    proto_md_path = os.path.join(X.ARCHIVE, "MAIN_PROTOCOL_V3.md")
    with open(proto_md_path, "w", encoding="utf-8") as f:
        f.write(proto_md)
    proto["protocol_md_sha256"] = hashlib.sha256(proto_md.encode("utf-8")).hexdigest()
    proto["sha256"] = _sha(proto)
    prereg_path = os.path.join(X.ARCHIVE, "prereg_S_main_v3.json")
    with open(prereg_path, "w", encoding="utf-8") as f:
        json.dump(proto, f, ensure_ascii=False, indent=2)

    print("S3-1 主协议冻结完成（下一步：push GitHub 带时间戳 commit，再运行任何新测试评估）")
    print("  protocol_md:", proto_md_path, "sha:", proto["sha256"][:16])
    print("  prereg:", prereg_path)
    print("  WADS lock:", lock_path, "sha:", lock["sha256"][:16])
    print("  WADS calibration(%d) / confirmation(%d) / 与旧 confirmation 交集=%d"
          % (len(cal), len(conf), len(intersection_old_new_conf)))


if __name__ == "__main__":
    main()
