# -*- coding: utf-8 -*-
"""第1级-step2：snow 目标域微调强主干（三臂 × 三 seed）。

三臂（控制变量：唯一变化是主干/初始化，协议与 step5/P2 逐项一致）：
  S       = StrongSemanticOnly 从零训练（与 P2 的 S 臂对称，纯主干升级对照）
  S_pre   = StrongSemanticOnly 从 KITTI 预训练初始化（源域 DG 增益）
  B       = StrongDecidability 联合头从零训练（与 P2 的 B 臂对称，保住判定故事）
  注：B_pre（联合头+预训练）作为可选，默认不开，避免配置爆炸；如需可在 run_all 加。

诚信声明：
  - snow_split train460/val78/test156 与既有逐项一致；snow test 不参与训练/选模；
  - batch4/50ep/patience10/lr1e-3/wd1e-4/cosine、三 seed 42/123/2024 全对齐；
  - val 选模：S/S_pre 用 val semantic mIoU，B 用 val dec AUPRC（与 P2 完全一致）；
  - 独立目录 04_runs/l1_backbone/{S,S_pre,B}_s*，不覆盖既有 best.pth；
  - 预注册先 SHA-256 冻结；强主干若 mIoU 提升有限，如实报告不夸大。

用法：python l1_02_finetune_snow.py --arm S|S_pre|B --seed 42|123|2024
"""
import os, argparse
import l1_common as L
import l1_trainlib as T


ARMS = ("S", "S_pre", "B")


def run(arm, seed, epochs=50, patience=10, batch=4, lr=1e-3, wd=1e-4, width=48, workers=4):
    dev, amp_dtype, use_scaler, info = L.configure_gpu(prefer_bf16=True)
    L.print_gpu(info)
    init_from = None
    if arm == "S_pre":
        init_from = os.path.join(L.RUNS, "pretrain_s%d" % seed, "best.pth")
        if not os.path.exists(init_from):
            raise FileNotFoundError("缺 KITTI 预训练 %s；请先跑 l1_01_pretrain_kitti.py" % init_from)

    rules = [
        "L1第1级 snow 微调: 唯一变化=主干 LiteUNet→ResASPPNet(ResNet+ASPP+SE,width48)",
        "臂 %s: %s" % (arm, "强主干从零(symmetric to P2 S)" if arm == "S" else
                       ("强主干+KITTI源域初始化(预训练仅KITTI)" if arm == "S_pre" else "强联合头从零(symmetric to P2 B)")),
        "协议逐项对齐 step5/P2: snow_split 460/78/156, 5ch, CE(valid), 50ep/pat10/batch4/lr1e-3/wd1e-4/cosine",
        "三 seed 42/123/2024; 逐 epoch 双指标(val semantic mIoU + val AUPRC/代理)与逐 epoch ckpt",
        "val 选模: S/S_pre=val semantic mIoU; B=val dec AUPRC(与 P2 完全一致); snow test 不参与选模",
        "joint(B) dec 头与 s39 DecidabilityNet 逐层相同(22->64->2), AUPRC/mIoU_OF 口径可比",
        "GPU 优化只改数值实现/访存; 不挑种子不放宽门槛; 阴性如实报",
    ]
    sha, _ = L.freeze("snow_finetune_%s_seed%d" % (arm, seed), rules)
    rd = T.train_one(arm if arm != "S_pre" else "S", seed, init_from, dev, amp_dtype, use_scaler, info,
                     width=width, epochs=epochs, patience=patience, batch=batch, lr=lr, wd=wd,
                     workers=workers, prereg_sha=sha,
                     note="arm=%s; init=%s" % (arm, init_from or "scratch"),
                     rd_name=("%s_s%d" % (arm, seed)))
    return rd


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", type=str, choices=ARMS, required=True)
    ap.add_argument("--seed", type=int, choices=L.SEEDS, required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    run(a.arm, a.seed, epochs=a.epochs, workers=a.workers)
