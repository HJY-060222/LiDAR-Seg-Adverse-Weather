# -*- coding: utf-8 -*-
"""标准 Lovász-Softmax（present-only，逐帧、FP32、20 通道 softmax）。

严格按 GPT《V2b Lovász Seed42 验证》指令 1.2：
- 在 FP32 下对 logits.float() 做完整 20 通道 softmax（类 0 留在分母中与 1..19 竞争）；
- 逐帧取有效监督像素 vb = raw_mask & (y>0) & (y<20)，全空帧跳过；
- 只遍历该帧真值实际出现的类 c ∈ torch.unique(yb)，不遍历 absent 类（尤其不单列 class 19）；
- 标准 Lovász 降序梯度：errors=(fg-p_c).abs() 降序，jaccard=1-inter/union，grad 差分；
- 帧损失 = 帧内存在类 loss_c 的算术平均；batch 损失 = 有监督帧的等权均值；
- 整个 batch 无监督帧 → 返回 differentiable zero (logits.sum()*0.0)。
"""
import torch
import torch.nn.functional as F

NC = 20


def lovasz_grad(gt_sorted):
    """标准 Lovász 梯度：输入按 errors 降序排列后的 fg_sorted (1-D float)。"""
    p = int(gt_sorted.numel())
    gts = gt_sorted.sum()
    inter = gts - gt_sorted.cumsum(0)
    union = gts + (1.0 - gt_sorted).cumsum(0)
    jaccard = 1.0 - inter / union.clamp(min=1e-12)
    if p > 1:
        return torch.cat([jaccard[:1], jaccard[1:] - jaccard[:-1]])
    return jaccard


def lovasz_softmax_present(logits, y, valid):
    """L_lovasz：逐帧 present-only Lovász-Softmax。

    Args:
        logits: (B,20,H,W) float 或半精度；函数内部一律 .float()
        y: (B,H,W) long，取值 0..19（20 已在外层映射为 0）
        valid: (B,H,W) bool，有效监督掩码 = raw_mask & (y>0) & (y<20)
    Returns:
        scalar tensor，可反传；无监督帧时返回 differentiable zero。
    """
    probs = F.softmax(logits.float(), dim=1)  # (B,20,H,W) 完整 20 类竞争
    B = logits.shape[0]
    frame_losses = []
    for b in range(B):
        vb = valid[b]
        if not bool(vb.any()):
            continue
        yb = y[b][vb].long()                       # (N_valid,)
        pb = probs[b][:, vb]                       # (20, N_valid)
        present = torch.unique(yb)
        c_losses = []
        for c in present:
            ci = int(c.item())
            if ci < 1 or ci >= NC:
                continue
            fg = (yb == c).to(pb.dtype)
            errors = (fg - pb[ci]).abs()
            errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
            fg_sorted = fg[perm]
            grad = lovasz_grad(fg_sorted)
            c_losses.append(torch.dot(errors_sorted, grad))
        if c_losses:
            frame_losses.append(torch.stack(c_losses).mean())
    if not frame_losses:
        return logits.sum() * 0.0
    return torch.stack(frame_losses).mean()
