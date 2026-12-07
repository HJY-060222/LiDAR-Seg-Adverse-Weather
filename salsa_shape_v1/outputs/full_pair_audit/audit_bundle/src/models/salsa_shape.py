# -*- coding: utf-8 -*-
"""SALSA-shape：在严格移植的 full 主干上加双圈形状残差。

- 共有层/BN 缓冲区从 full 完整复制；额外参数恰为 2788（edge 2*272 + head 112+272+2272+132 = 3332? 见下）。
  实际：EdgeMLP Linear(6,16)=112, Linear(16,16)=272；head Linear(70,32)=2272,
  Linear(32,4)=132。合计 112+272+2272+132=2788。
- 末层权重与偏置置零 → 零残差与 full logits 严格一致。
- 前向：base = full 的 logits（可求导副本）；residual 仅加到 target ids 的 support 中心。
"""
import torch
import torch.nn as nn

from .salsa_full import SalsaNextLite
from .local_shape import ShapeHead

TARGET_IDS = (15, 16, 18, 19)  # 硬锁定，见 data.py
TARGET_TENSOR = None


class SalsaShape(nn.Module):
    def __init__(self, in_ch=2, n_classes=20, width=20, chunk=4096):
        super().__init__()
        self.backbone = SalsaNextLite(in_ch=in_ch, n_classes=n_classes, width=width)
        self.shape_head = ShapeHead(chunk=chunk)
        self.target_ids = tuple(TARGET_IDS)

    @classmethod
    def from_full(cls, full, chunk=4096):
        m = cls(in_ch=full.in_ch, n_classes=full.n_classes, width=full.width, chunk=chunk)
        m.backbone.load_state_dict(full.state_dict(), strict=True)
        return m

    def shared_state_dict(self):
        return self.backbone.state_dict()

    def extra_parameter_count(self):
        extra = sum(p.numel() for p in self.shape_head.parameters())
        return extra

    def forward(self, x, xyz=None, rng=None, it=None, raw_mask=None, perm=None,
                return_stats=False):
        # 一次前向同时取 logits 与 d1：Dropout2d 在训练模式随机，调用两次会得到不同 base
        base, d1 = self.backbone.forward_with_d1(x)
        if xyz is None:
            return base.clone(), {}
        if rng is None:
            rng = x[:, 0]
        if it is None:
            it = x[:, 1]
        if raw_mask is None:
            raw_mask = x[:, 0] > 0
        residual, support, stats = self.shape_head(d1, xyz, rng, it, raw_mask, perm=perm)
        logits = base.clone()
        # residual: (B,4,H,W) → (B,H,W,4)；support: (B,H,W)；无支持处严格为 0
        r = residual.permute(0, 2, 3, 1).to(logits.dtype)
        add = torch.where(support[:, :, :, None], r, torch.zeros_like(r))
        for j, cid in enumerate(self.target_ids):
            logits[:, cid] = logits[:, cid] + add[..., j]
        # support_map 必须随 stats 返回：train.py 依赖它计算 L_pair。
        # 之前缺失导致 support=None、pair_loss 整段训练从未执行。
        stats.update({"target_ids": list(self.target_ids), "support_map": support})
        return logits, stats
