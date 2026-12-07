# -*- coding: utf-8 -*-
"""双圈局部三维形状：几何邻域 + 6 维边 + 零填充 max + 支持门控。

严格按任务书 3/4 节与 8.1 节修补：
- 34 个固定偏移（行越界剔除、列 W 取模），两圈互斥；
- 每圈至多 8 点，按米制欧氏距离最近，平局按固定偏移次序（加 k*eps 稳定）；
- 无效边填 0.0（EdgeMLP 末层 ReLU 非负），无 -inf/NaN；
- support = raw_mask & (n_in>=2) & (n_out>=1)，无支持回退原 logits；
- 只 gather 有效中心，分块避免整幅 [B,H,W,34,C]；
- 负对照置换 inner/outer 整组描述时保留 d1/计数/支持，inner-outer 重算。
"""
import torch
import torch.nn as nn

H, W = 64, 2048
# 固定次序：先 dr 后 dc，排除 (0,0)，共 5*7-1=34
_SEVEN = [-4, -2, -1, 0, 1, 2, 4]
DR = [-2] * 7 + [-1] * 7 + [0] * 6 + [1] * 7 + [2] * 7
DC = (_SEVEN + _SEVEN + [-4, -2, -1, 1, 2, 4] + _SEVEN + _SEVEN)
assert len(DR) == 34 and len(DC) == 34
assert (0, 0) not in list(zip(DR, DC)), "offset (0,0) must be excluded"
NBR = 8
EPS = 1e-6


class EdgeMLP(nn.Module):
    """两圈共享的 6→16→16 边编码器；末层 ReLU 保证输出非负。"""
    def __init__(self, in_dim=6, hidden=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
        )

    def forward(self, edges):
        return self.net(edges)


def _gather_frame(mlp, xyz, rng, it, raw_mask, chunk=4096):
    """单帧计算 (inner_desc, outer_desc, n_in, n_out, support, center_lin)。

    张量形状均为 (N_valid, ...)，N_valid=raw_mask.sum()；center_lin 为有效中心线性索引。
    mlp 为共享 EdgeMLP 实例（由 ShapeHead 显式传入，不用模块级全局）。
    """
    dev = xyz.device
    flat_mask = raw_mask.reshape(-1)
    center_lin = torch.nonzero(flat_mask, as_tuple=False).squeeze(1)
    N = center_lin.numel()
    inner_desc = torch.zeros((N, 16), dtype=torch.float32, device=dev)
    outer_desc = torch.zeros((N, 16), dtype=torch.float32, device=dev)
    n_in = torch.zeros(N, dtype=torch.float32, device=dev)
    n_out = torch.zeros(N, dtype=torch.float32, device=dev)
    if N == 0:
        return inner_desc, outer_desc, n_in, n_out, torch.zeros(0, dtype=torch.bool, device=dev), center_lin

    xyz_f = xyz.reshape(-1, 3).float()
    rng_f = rng.reshape(-1).float()
    it_f = it.reshape(-1).float()
    offsets = torch.arange(34, device=dev, dtype=torch.float32)

    for s in range(0, N, chunk):
        sub = center_lin[s:s + chunk]
        M = sub.numel()
        row = sub // W
        col = sub % W
        c_xyz = xyz_f[sub]
        c_r = rng_f[sub]
        c_it = it_f[sub]
        hr = torch.hypot(c_xyz[:, 0], c_xyz[:, 1])
        ux = torch.where(hr < 1e-6, torch.ones_like(hr), c_xyz[:, 0] / hr.clamp_min(EPS))
        uy = torch.where(hr < 1e-6, torch.zeros_like(hr), c_xyz[:, 1] / hr.clamp_min(EPS))
        r_in = (0.12 + 0.009 * c_r).clamp(0.18, 0.65)
        r_out = 3.0 * r_in

        nbr_idx = torch.full((M, 34), -1, dtype=torch.long, device=dev)
        for k, (dr, dc) in enumerate(zip(DR, DC)):
            nr = row + dr
            ok = (nr >= 0) & (nr < H)
            nc = (col + dc) % W
            lin = torch.where(ok, nr * W + nc, torch.full_like(nr, -1))
            valid = ok & flat_mask[lin.clamp_min(0)]
            nbr_idx[:, k] = torch.where(valid, lin, torch.full_like(lin, -1))

        valid_edge = nbr_idx >= 0
        safe_idx = nbr_idx.clamp_min(0)
        nxyz = xyz_f[safe_idx]
        delta = nxyz - c_xyz[:, None, :]
        dist = delta.norm(dim=-1)
        dist = torch.where(valid_edge, dist, torch.full_like(dist, float("inf")))
        # 稳定平局：距离加 k*1e-7（远小于 1e-4m 精度要求），保证相同距离按偏移次序
        rank_dist = dist + offsets[None, :] * 1e-7

        inner = (dist > 0) & (dist <= r_in[:, None]) & valid_edge
        outer = (dist > r_in[:, None]) & (dist <= r_out[:, None]) & valid_edge

        def take_top(mask_k):
            d = torch.where(mask_k, rank_dist, torch.full_like(dist, float("inf")))
            # 第 NBR 小（不足 NBR 时为 inf）
            d_th = d.topk(NBR, dim=1, largest=False).values[:, -1]
            chosen = mask_k & (rank_dist <= d_th[:, None])
            d2 = torch.where(chosen, rank_dist, torch.full_like(dist, float("inf")))
            topv, topi = d2.topk(NBR, dim=1, largest=False)
            keep = topv.isfinite()
            return topi, keep

        for emask, out_desc, out_cnt in ((inner, inner_desc, n_in), (outer, outer_desc, n_out)):
            topi, keep = take_top(emask)
            idx = safe_idx.gather(1, topi)
            nb_xyz = xyz_f[idx]
            nb_r = rng_f[idx]
            nb_it = it_f[idx]
            dvec = nb_xyz - c_xyz[:, None, :]
            dots_u = dvec[..., 0] * ux[:, None] + dvec[..., 1] * uy[:, None]
            dots_v = -dvec[..., 0] * uy[:, None] + dvec[..., 1] * ux[:, None]
            scale = r_in[:, None]
            edges = torch.stack([
                dots_u / scale, dots_v / scale, dvec[..., 2] / scale,
                dvec.norm(dim=-1) / scale,
                nb_it - c_it[:, None],
                (nb_r - c_r[:, None]) / scale,
            ], dim=-1).float()
            edges = torch.where(keep[..., None], edges, torch.zeros_like(edges))
            # MLP 在 AMP 下输出半精度；缓冲用其 dtype，避免 index_put dtype 不匹配
            probe = mlp(edges[:1, :1].reshape(-1, 6))
            feats = torch.zeros((M, NBR, 16), dtype=probe.dtype, device=dev)
            act = keep.any(dim=1)
            if act.any():
                e = edges[act].reshape(-1, 6)
                feats[act] = mlp(e).reshape(-1, NBR, 16)
            pooled = feats.amax(dim=1)
            pooled = torch.where(act[:, None], pooled, torch.zeros_like(pooled))
            out_desc[s:s + M] = pooled.float()
            out_cnt[s:s + M] = keep.sum(1).float().clamp(max=NBR)

    support = flat_mask[center_lin] & (n_in >= 2) & (n_out >= 1)
    return inner_desc, outer_desc, n_in, n_out, support, center_lin


class ShapeHead(nn.Module):
    """形状残差头：70→32→4，末层权重/偏置零初始化；只对 support 中心输出。"""

    def __init__(self, d1_dim=20, hidden=32, n_targets=4, chunk=4096):
        super().__init__()
        self.edge = EdgeMLP()
        self.chunk = int(chunk)
        self.head = nn.Sequential(
            nn.Linear(d1_dim + 16 + 16 + 16 + 1 + 1, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, n_targets),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def compute_geometry(self, xyz, rng, it, raw_mask, perm=None):
        """返回 (batches, perm_used)；batches 每帧含 (inner,outer,n_in,n_out,support,center_lin)。"""
        B = xyz.shape[0]
        batches, perm_used = [], []
        for b in range(B):
            ii, oo, ni, no, sp, cl = _gather_frame(
                self.edge, xyz[b], rng[b], it[b], raw_mask[b], chunk=self.chunk)
            if perm is not None:
                pb = perm[b].to(xyz.device)  # perm 常在 CPU 构造，须与 sp 同设备
                ok = (pb >= 0) & (pb < ii.shape[0]) & sp & sp[pb.clamp_min(0)]
                src = pb.clamp_min(0)
                ii = torch.where(ok[:, None], ii[src], ii)
                oo = torch.where(ok[:, None], oo[src], oo)
                perm_used.append(int(ok.sum().item()))
            else:
                perm_used.append(0)
            batches.append((ii, oo, ni, no, sp, cl))
        return batches, perm_used

    def forward(self, d1, xyz, rng, it, raw_mask, perm=None):
        """返回 (residual_map, support_map, stats)；residual_map (B,4,H,W)。"""
        B, C, Hh, Ww = d1.shape
        assert C == 20 and Hh == H and Ww == W
        batches, perm_used = self.compute_geometry(xyz, rng, it, raw_mask, perm=perm)
        res = torch.zeros((B, 4, H, W), dtype=d1.dtype, device=d1.device)
        support_map = torch.zeros((B, H, W), dtype=torch.bool, device=d1.device)
        amp = []
        for b, (ii, oo, ni, no, sp, cl) in enumerate(batches):
            sel = torch.nonzero(sp, as_tuple=False).squeeze(1)
            if sel.numel() == 0:
                continue
            d1_b = d1[b].reshape(C, -1).transpose(0, 1)[cl[sel]]
            feat = torch.cat([d1_b, ii[sel], oo[sel], ii[sel] - oo[sel],
                              (ni[sel] / NBR)[:, None], (no[sel] / NBR)[:, None]], dim=1)
            r4 = self.head(feat)
            flat = res[b].reshape(4, -1)
            flat[:, cl[sel]] = r4.transpose(0, 1)
            support_map[b].reshape(-1)[cl[sel]] = True
            amp.append(float(r4.abs().mean().item()))
        amp_t = torch.as_tensor(amp if amp else [0.0], dtype=torch.float32, device=d1.device)
        stats = {
            "support_centers": int(sum(int(x[4].sum().item()) for x in batches)),
            "permutation_centers": sum(perm_used),
            "residual_abs_mean": float(sum(amp) / max(len(amp), 1)),
            # 任务书 5 节：残差幅度分位数，用于检测分支是否退化成常数偏置
            "residual_abs_quantiles": {
                "p50": float(torch.quantile(amp_t, 0.5)),
                "p95": float(torch.quantile(amp_t, 0.95)),
                "p99": float(torch.quantile(amp_t, 0.99)),
                "max": float(amp_t.max()),
            },
            "residual_constant_bias": bool((amp_t.max() - amp_t.min()).item() < 1e-8),
        }
        return res, support_map, stats
