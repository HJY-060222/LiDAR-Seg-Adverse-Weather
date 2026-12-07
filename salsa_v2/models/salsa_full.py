# -*- coding: utf-8 -*-
"""严格移植自 03_code/salsa_model.py 的 SalsaNextLite bilinear 路径。

移植原则：参数名、层序、padding、BN、dropout、interpolate align_corners 全部保留，
strict=True 可加载 04_runs/SALSA_s42/best.pth（可训练参数 475,060）。
不搬运 range_guided/guided 分支与旧实验注册表。
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn_relu(in_c, out_c, k=3, stride=1, pad=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, k, stride, pad, dilation=dilation, bias=False),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    )


class ResidualBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.body = nn.Sequential(
            conv_bn_relu(ch, ch),
            nn.Conv2d(ch, ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.body(x) + x)


class DilatedContext(nn.Module):
    def __init__(self, ch, dilations=(1, 2, 4, 8, 16)):
        super().__init__()
        self.branches = nn.ModuleList(
            [conv_bn_relu(ch, ch // 4, 3, 1, d, d) for d in dilations]
        )
        self.fuse = conv_bn_relu((ch // 4) * len(dilations), ch, 1, 1, 0)

    def forward(self, x):
        return self.fuse(torch.cat([b(x) for b in self.branches], dim=1))


class SalsaNextLite(nn.Module):
    """与旧 SalsaNextLite(upsample='bilinear') 逐张量对齐的实现。"""

    def __init__(self, in_ch=2, n_classes=20, width=20):
        super().__init__()
        self.in_ch = in_ch
        self.n_classes = n_classes
        self.width = width
        self.stem = conv_bn_relu(in_ch, width)
        self.e1 = nn.Sequential(ResidualBlock(width), ResidualBlock(width))
        self.e2 = nn.Sequential(
            conv_bn_relu(width, width * 2, stride=2),
            ResidualBlock(width * 2), ResidualBlock(width * 2),
        )
        self.e3 = nn.Sequential(
            conv_bn_relu(width * 2, width * 4, stride=2),
            ResidualBlock(width * 4), ResidualBlock(width * 4),
        )
        self.ctx = DilatedContext(width * 4)
        self.d2 = conv_bn_relu(width * 4 + width * 2, width * 2)
        self.d1 = conv_bn_relu(width * 2 + width, width)
        self.head = nn.Conv2d(width, n_classes, 1)
        self.drop = nn.Dropout2d(0.1)

    def forward_with_d1(self, x):
        """返回 (logits, d1)；d1 为 shape 分支提供 20 维中心特征。"""
        f0 = self.stem(x)
        f1 = self.e1(f0)
        f2 = self.e2(f1)
        f3 = self.e3(f2)
        f3 = self.ctx(f3)
        d2 = self.d2(torch.cat(
            [F.interpolate(f3, size=f2.shape[2:], mode="bilinear", align_corners=False), f2], dim=1))
        d1 = self.d1(torch.cat(
            [F.interpolate(d2, size=f1.shape[2:], mode="bilinear", align_corners=False), f1], dim=1))
        return self.head(self.drop(d1)), d1

    def forward(self, x, mask=None):
        """接口与旧版一致：返回 (logits, None)。mask 仅为兼容保留。"""
        logits, _ = self.forward_with_d1(x)
        return logits, None


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
