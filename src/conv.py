"""LineConv: the convolution of PointsToWood.

Each coarse point gathers its neighbours inside the radius. Every neighbour is routed to one of
16 fixed directions by sparsemax, so each direction keeps its own weighted mean of the
neighbours' features. Reflectance steers the weights with three learned strengths
(bright, even, dim):

  1. gather:   out_gk = sum_j W_gjk f_j * (sum_j a_jk) / n,  W_gjk = a_jk e_gj / sum_j a_jk e_gj
               e_gj = exp(beta_g (r_j - shift)), a_jk the sparsemax weight, n the neighbour count.
               Only the nearest 32 neighbours are gathered.
  2. M_bright: sum_j w_j u_j u_j^T / sum_j w_j over the other neighbours, w_j = exp(beta_b (r_j - shift)).
               M_dim uses beta_dim. The trace is 1. u_j is the unit direction to neighbour j.
  3. readings: sum_j w_j r_j / sum_j w_j, w_j = exp(beta r_j - (d_j / s)^2 / 2), d_j in units of
               the radius, six pairs of s and beta.
  4. output:   [MLP(gathered features), MLP(summary)], the summary being the eigenvalues of
               M_geom, M_bright and M_dim, the readings, six entries of M_bright, the neighbour
               count and the mean distance.

The caller passes only the edges inside the radius (and each point's nearest one).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_add, scatter_max, scatter_min

DIRECTIONS = 16
GATHER = 32
STEER_BETAS = (5.0, 0.0, -5.0)   # start values for bright, even, dim
SIGMAS = (0.19, 0.375)           # reading widths, in units of the radius
SUMMARY = 23                     # 3 + 3 + 3 + 6 + 6 + 1 + 1
FLASH_OUT = 32


def _fixed_directions(n):
    """Origin plus n - 1 points spread over the sphere (Fibonacci lattice)."""
    i = torch.arange(n - 1, dtype=torch.float32)
    phi = (i + 0.5) * (math.pi * (3 - torch.sqrt(torch.tensor(5.0))))
    y = 1 - (i / (n - 2)) * 2
    r = torch.sqrt(1 - y ** 2)
    dirs = torch.stack([r * torch.cos(phi), y, r * torch.sin(phi)], dim=1)
    return torch.cat([torch.zeros(1, 3), dirs], dim=0)


def sparsemax(z):
    """Sparsemax along the last axis (Martins and Astudillo 2016), closed form."""
    zs, _ = torch.sort(z, dim=-1, descending=True)
    k = torch.arange(1, z.size(-1) + 1, dtype=z.dtype, device=z.device)
    cs = zs.cumsum(-1)
    support = (1 + k * zs > cs).to(z.dtype).sum(-1, keepdim=True)
    tau = (cs.gather(-1, support.long() - 1) - 1) / support
    return (z - tau).clamp(min=0)


def eig3(M):
    """Eigenvalues (ascending) of the symmetric part of 3x3 matrices, closed form, in the input dtype."""
    dtype = M.dtype
    M = (M.float() + M.float().transpose(-1, -2)) * 0.5
    a, b, c = M[:, 0, 0], M[:, 0, 1], M[:, 0, 2]
    d, e = M[:, 1, 1], M[:, 1, 2]
    f = M[:, 2, 2]
    p1 = a + d + f
    q = p1 / 3.0
    p2 = a * d - b * b + a * f - c * c + d * f - e * e
    p3 = a * (d * f - e * e) - b * (b * f - c * e) + c * (b * e - c * d)
    neg_pp = (p1 * p1 - 3.0 * p2) / 9.0
    r = (2.0 * p1 ** 3 - 9.0 * p1 * p2 + 27.0 * p3) / 54.0
    safe_sqrt = neg_pp.clamp(min=1e-12).sqrt()
    cos_arg = (r / safe_sqrt.pow(3)).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    phi = torch.acos(cos_arg) / 3.0
    s = 2.0 * torch.where(neg_pp > 1e-12, safe_sqrt, torch.zeros_like(neg_pp))
    vals = torch.stack([q + s * torch.cos(phi + 2 * math.pi / 3),
                        q + s * torch.cos(phi + 4 * math.pi / 3),
                        q + s * torch.cos(phi)], dim=1)
    return torch.nan_to_num(vals.sort(dim=1).values, nan=0.0, posinf=0.0, neginf=0.0).to(dtype)


def _strength_weights(beta, r, dst, n):
    """exp(beta (r - shift)) per edge. The shift is the node's max (beta >= 0) or min (beta < 0).
    It cancels in every ratio, it only keeps the exponent at or below zero."""
    top = scatter_max(r, dst, dim=0, dim_size=n)[0]
    low = scatter_min(r, dst, dim=0, dim_size=n)[0]
    shift = torch.where(beta >= 0, top, low)[dst]
    return torch.exp(beta * (r - shift))


def _direction_tensor(u, w, dst, n):
    """sum_j w_j u_j u_j^T / sum_j w_j per node; identity / 3 for a node with no weight."""
    outer = (u.unsqueeze(-1) * u.unsqueeze(-2)).reshape(-1, 9)
    num = scatter_add(w.unsqueeze(1) * outer, dst, dim=0, dim_size=n)
    den = scatter_add(w, dst, dim=0, dim_size=n)
    has = den > 0
    M = num / torch.where(has, den, torch.ones_like(den)).unsqueeze(1)
    eye = torch.eye(3, device=u.device).reshape(1, 9) / 3.0
    return torch.where(has.unsqueeze(1), M, eye).view(-1, 3, 3)


class LineConv(nn.Module):
    """Steered gathering from the input points to the coarse points (see module docstring)."""

    def __init__(self, c_in, c_out):
        super().__init__()
        c_geom = c_out - FLASH_OUT
        # Feature channels in three nearly equal chunks: chunk g is [bounds[g], bounds[g + 1]).
        self.bounds = tuple(-(-g * c_in // 3) for g in range(4))  # ceil(g * c_in / 3)
        self.steer_beta = nn.Parameter(torch.tensor(STEER_BETAS))
        self.register_buffer('dirs', _fixed_directions(DIRECTIONS), persistent=False)
        slot0 = torch.zeros(DIRECTIONS)
        slot0[0] = 1.0
        self.register_buffer('slot0', slot0, persistent=False)
        self.register_buffer('not_origin', 1.0 - slot0, persistent=False)
        n_in = (c_in + 7) * DIRECTIONS          # features, rel_dir, dist, three reflectances
        self.local = nn.Sequential(
            nn.Linear(n_in, c_out * 4), nn.LeakyReLU(), nn.LayerNorm(c_out * 4),
            nn.Linear(c_out * 4, c_geom), nn.LeakyReLU(), nn.LayerNorm(c_geom))
        self.flash = nn.Sequential(
            nn.Linear(SUMMARY, 128), nn.LeakyReLU(), nn.LayerNorm(128),
            nn.Linear(128, 64), nn.LeakyReLU(), nn.LayerNorm(64),
            nn.Linear(64, FLASH_OUT), nn.LeakyReLU(), nn.LayerNorm(FLASH_OUT))

    def forward(self, x, p_in, p_out, src, dst, rank):
        """x: input features [N_in, C] or None. p_in [N_in, 4] = xyz/R, reflectance.
        p_out [N_out, 5] = xyz/R, reflectance, density. src, dst: edge ends (input, coarse)
        for the kept edges. rank: order of each edge among its coarse point (0 = nearest).
        Returns features [N_out, c_out], M_bright and M_dim [N_out, 3, 3]."""
        n = p_out.size(0)
        c = self.bounds[3]
        dev = p_in.device.type
        with torch.autocast(device_type=dev, enabled=False):
            rel = p_in[src, :3] - p_out[dst, :3]
            dist = rel.norm(dim=1)
            u = F.normalize(rel, dim=1, eps=1e-6)
            r_all = p_in[src, 3]
            self_edge = (dist < 1e-8).unsqueeze(1)

            # Sparsemax routing. Other neighbours give up the origin slot; a self edge goes to slot 0.
            w_sm = sparsemax(u @ self.dirs.t())
            w_other = w_sm * self.not_origin
            w_other = w_other / w_other.sum(1, keepdim=True).clamp(min=1e-8)
            w = torch.where(self_edge, self.slot0, w_other)

            # 1. Steered gathering over the nearest GATHER edges.
            g_sel = rank < GATHER
            src_g, dst_g = src[g_sel], dst[g_sel]
            w_g, r_g, u_g, dist_g = w[g_sel], r_all[g_sel], u[g_sel], dist[g_sel]
            W = []
            for g in range(3):
                ae = w_g * _strength_weights(self.steer_beta[g], r_g, dst_g, n).unsqueeze(1)
                den = scatter_add(ae, dst_g, dim=0, dim_size=n)[dst_g]
                W.append(ae / torch.where(den > 0, den, torch.ones_like(den)))
            ext = torch.cat([x[src_g].to(u.dtype) if x is not None else u.new_zeros(src_g.numel(), 0),
                             u_g, dist_g.clamp(0.0, 1.0).unsqueeze(1), r_g.unsqueeze(1).expand(-1, 3)], dim=1)
            lo = self.bounds
            f = [ext[:, lo[g]:lo[g + 1]] for g in range(3)]
            geo = ext[:, c:c + 4]
            rr = ext[:, c + 4:c + 7]
            parts = [scatter_add(torch.cat([f[0], geo, rr[:, 0:1]], 1).unsqueeze(-1) * W[0].unsqueeze(1),
                                 dst_g, dim=0, dim_size=n),
                     scatter_add(torch.cat([f[1], rr[:, 1:2]], 1).unsqueeze(-1) * W[1].unsqueeze(1),
                                 dst_g, dim=0, dim_size=n),
                     scatter_add(torch.cat([f[2], rr[:, 2:3]], 1).unsqueeze(-1) * W[2].unsqueeze(1),
                                 dst_g, dim=0, dim_size=n)]
            n0, n1, n2 = f[0].size(1), f[1].size(1), f[2].size(1)
            agg = torch.cat([parts[0][:, :n0], parts[1][:, :n1], parts[2][:, :n2],
                             parts[0][:, n0:n0 + 4], parts[0][:, -1:], parts[1][:, -1:], parts[2][:, -1:]], dim=1)
            kmass = scatter_add(w_g, dst_g, dim=0, dim_size=n)
            count = kmass.sum(1, keepdim=True).clamp(min=1e-8)
            agg = agg * (kmass / count).unsqueeze(1)                       # [N, c + 7, 16]

            # 2. Summary over all kept edges (the self edge has u = 0 and no weight in M_bright).
            ones = torch.ones_like(dist)
            cnt = scatter_add(ones, dst, dim=0, dim_size=n).clamp(min=1.0)
            outer = (u.unsqueeze(-1) * u.unsqueeze(-2)).reshape(-1, 9)
            M_geom = (scatter_add(outer, dst, dim=0, dim_size=n) / cnt.unsqueeze(1)).view(n, 3, 3)
            other = (~self_edge.squeeze(1)).float()
            M_bright = _direction_tensor(u, other * _strength_weights(self.steer_beta[0], r_all, dst, n), dst, n)
            M_dim = _direction_tensor(u, other * _strength_weights(self.steer_beta[2], r_all, dst, n), dst, n)

            beta_r = r_all.unsqueeze(1) * self.steer_beta.unsqueeze(0)
            d_term = torch.stack([-(dist / sigma).pow(2) / 2.0 for sigma in SIGMAS], dim=1)
            e = (beta_r.unsqueeze(1) + d_term.unsqueeze(2)).reshape(-1, len(SIGMAS) * 3)
            top = scatter_max(e, dst, dim=0, dim_size=n)[0][dst]
            w_r = torch.exp(e - top)
            num = scatter_add(w_r * r_all.unsqueeze(1), dst, dim=0, dim_size=n)
            den_r = scatter_add(w_r, dst, dim=0, dim_size=n)
            readings_mat = num / den_r.clamp(min=1e-30)
            entries = M_bright.reshape(n, 9)[:, [0, 1, 2, 4, 5, 8]]
            n_other = scatter_add(other, dst, dim=0, dim_size=n)
            mean_dist = scatter_add(other * dist, dst, dim=0, dim_size=n) / n_other.clamp(min=1.0)
            summary = torch.cat([eig3(M_geom), eig3(M_bright), eig3(M_dim), readings_mat,
                                 entries, p_out[:, 4:5].to(u.dtype), mean_dist.unsqueeze(1)], dim=1)
            summary = torch.nan_to_num(summary, nan=0.0, posinf=0.0, neginf=0.0)
            agg = torch.nan_to_num(agg.transpose(1, 2).reshape(n, -1), nan=0.0)

        out = torch.cat([self.local(agg), self.flash(summary)], dim=1)
        return out, M_bright, M_dim
