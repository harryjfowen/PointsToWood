"""PointsToWood network: three encoder stages on growing cells, a decoder back to the points.

Each stage groups its points into cells (3.2, 5.2 and 8.5 cm), gathers neighbours with LineConv,
then runs residual blocks that first move each point towards its neighbours along the local bright
and dim lines and then apply a point-wise MLP. The blocks of the 5.2 cm stage run four times. The decoder copies the
coarse features back to the finer points. The wider view that comes back from the coarse cells
is passed on along the bright and dim lines, not only copied to all points of a cell. The last
step adds a small per-point feature, so points in one 3.2 cm cell can still get different answers.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch_scatter import scatter_add, scatter_max, scatter_min

from src.conv import LineConv
from src.neighbours import neighbours

CELL = 0.02          # metres; stage cells are CELL * RATIO ** level
RATIO = 1.618
RADIUS = 2.5         # neighbourhood radius in cells
COUNT_SCALE = 96     # sets the scale of the neighbour-count input only
K_FOLLOW = 16        # neighbours mixed in the residual blocks
BLOCKS = (6, 3, 2)   # residual blocks per stage
LOOPS = (1, 4, 1)    # the middle stage's block list runs 4 times, with its own offsets
DROP_PATH = 0.1
FINE = 32            # channels of the fine per-point feature
CONTRAST_DIM = 32
CONTACT = 0.065      # contrast edges: neighbours within 6.5 cm (bridges missing 2 cm twig cells)


def grid_cells(pos, refl, batch, cell):
    """Cells of size `cell`, anchored at each cube's own minimum. The cell is the point with the
    highest reflectance; its position is used as the cell position."""
    n = pos.size(0)
    start = scatter_min(pos, batch, dim=0, dim_size=n)[0]
    vox = torch.floor((pos - start[batch]) / cell).long()   # 12 bits per axis always suffice
    key = (batch << 36) | (vox[:, 0] << 24) | (vox[:, 1] << 12) | vox[:, 2]
    uniq, cluster = torch.unique(key, return_inverse=True)
    refl_c, arg = scatter_max(refl, cluster, dim=0, dim_size=uniq.numel())
    return cluster, pos[arg], refl_c, uniq >> 36


def softmax_per_node(score, node, n):
    """Softmax of the edge scores over the edges of each of the n nodes."""
    top = score.new_full((n,), float('-inf')).scatter_reduce(0, node, score.detach(), 'amax')
    weight = torch.exp(score - top[node])
    return weight / weight.new_zeros(n).index_add(0, node, weight)[node]


class Block(nn.Module):
    """Neighbour mix, then a point-wise MLP with a residual connection."""

    def __init__(self, c, drop):
        super().__init__()
        self.drop = drop
        self.norm_mix = nn.LayerNorm(c, bias=False)   # a bias would cancel in the difference
        self.mix_scale = nn.Parameter(torch.full((c,), 0.1))
        self.follow_gamma = nn.Parameter(torch.full((2,), 4.0))  # bright half, dim half
        self.norm1 = nn.LayerNorm(c)
        self.expand = nn.Linear(c, 4 * c, bias=False)
        self.norm2 = nn.LayerNorm(4 * c)
        self.project = nn.Linear(4 * c, c, bias=False)
        self.layer_scale = nn.Parameter(torch.full((c,), 0.1))

    def mix(self, x, src, dst, align, has):
        """Move each point towards its neighbours: the first half of the channels along the bright
        line, the second half along the dim line. Normalised first, so that a point that already
        equals its neighbours stays as it is."""
        n, half = x.size(0), x.size(1) // 2
        z = self.norm_mix(x)
        mean = []
        for part, gamma, score in zip((z[:, :half], z[:, half:]), self.follow_gamma, align.unbind(1)):
            weight = softmax_per_node(gamma * score, dst, n).unsqueeze(1)
            mean.append(part.new_zeros(n, part.size(1)).index_add(0, dst, (weight * part[src]).to(part.dtype)))
        mean = torch.cat(mean, dim=1)
        return x + (mean - z) * self.mix_scale * has.unsqueeze(1)

    def forward(self, x, batch, src, dst, align, has):
        x = self.mix(x, src, dst, align, has)
        h = F.leaky_relu(self.expand(self.norm1(x)))
        out = self.project(self.norm2(h))
        if self.training and self.drop > 0:
            # One draw per cube: the cube index is below the number of nodes.
            keep = (torch.rand(x.size(0), device=x.device) >= self.drop).to(x.dtype) / (1 - self.drop)
            out = out * keep[batch].unsqueeze(1)
        return F.leaky_relu(out * self.layer_scale + x)


class Stage(nn.Module):
    """Cells, neighbours, steered convolution, then the looped block list."""

    def __init__(self, level, c_in, c_out, first_block):
        super().__init__()
        self.cell = CELL * RATIO ** level
        self.radius = RADIUS * self.cell
        self.loops = LOOPS[level - 1]
        total = sum(BLOCKS)
        self.conv = LineConv(c_in, c_out)
        self.loop_offset = nn.Parameter(torch.zeros(self.loops, c_out)) if self.loops > 1 else None
        self.blocks = nn.ModuleList([
            Block(c_out, DROP_PATH * (first_block + i + 1) / total) for i in range(BLOCKS[level - 1])])

    @torch.no_grad()
    def build_graph(self, pos, batch, refl):
        cluster, pos_c, refl_c, batch_c = grid_cells(pos, refl, batch, self.cell)
        n_c = pos_c.size(0)
        row, col, dist, rank = neighbours(pos_c, batch_c, pos, batch, self.radius)
        n_in = scatter_add(torch.ones_like(dist, dtype=pos.dtype), row, dim=0, dim_size=n_c)
        density = torch.log1p(n_in) / math.log1p(COUNT_SCALE)
        f_row, f_col, _, f_rank = neighbours(pos_c, batch_c, pos_c, batch_c, self.radius)
        keep = (f_rank >= 1) & (f_rank <= K_FOLLOW)      # rank 0 is the point itself
        m_dst, m_src = f_row[keep], f_col[keep]
        has = (scatter_add(torch.ones_like(m_dst, dtype=pos.dtype), m_dst, dim=0, dim_size=n_c) > 0).to(pos.dtype)
        return cluster, pos_c, batch_c, refl_c, density, row, col, rank, m_src, m_dst, has

    def _run(self, x, pos, refl, pos_c, batch_c, refl_c, density, row, col, rank, m_src, m_dst, has):
        p_in = torch.cat([pos / self.radius, refl.unsqueeze(1)], dim=1)
        p_out = torch.cat([pos_c / self.radius, refl_c.unsqueeze(1), density.unsqueeze(1)], dim=1)
        x, M_b, M_d = self.conv(x, p_in, p_out, col, row, rank)
        align = follow_align(pos_c, m_src, m_dst, M_b, M_d)
        has_x = has.to(x.dtype)
        for loop in range(self.loops):
            if self.loop_offset is not None:
                x = x + self.loop_offset[loop]
            for block in self.blocks:
                x = block(x, batch_c, m_src, m_dst, align, has_x)
        return x, align

    def forward(self, x, pos, batch, refl):
        cluster, pos_c, batch_c, refl_c, density, row, col, rank, m_src, m_dst, has = self.build_graph(pos, batch, refl)
        x, align = self._run(x, pos, refl, pos_c, batch_c, refl_c, density, row, col, rank, m_src, m_dst, has)
        return x, pos_c, batch_c, refl_c, cluster, (m_src, m_dst, align, has.to(x.dtype))


def follow_align(pos_c, src, dst, M_b, M_d):
    """Per edge from neighbour j to point i: u^T M_i u + u^T M_j u, for M_bright and M_dim."""
    with torch.autocast(device_type=pos_c.device.type, enabled=False):
        u = F.normalize(pos_c[src] - pos_c[dst], dim=1, eps=1e-6).unsqueeze(1)
        out = []
        for M in (M_b, M_d):
            out.append(torch.bmm(torch.bmm(u, M[dst]), u.transpose(1, 2)).view(-1)
                       + torch.bmm(torch.bmm(u, M[src]), u.transpose(1, 2)).view(-1))
        return torch.stack(out, dim=1)


class Up(nn.Module):
    """Grid unpooling: copy each coarse feature to its points, add the skip features, MLP."""

    def __init__(self, c_coarse, c_skip, c_out, gated):
        super().__init__()
        c_in = c_coarse + c_skip
        self.gated = gated
        if gated:
            hidden = max(32, min(c_out, c_in // 2))
            self.gate = nn.Sequential(nn.Linear(c_in, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(),
                                      nn.Linear(hidden, c_skip))
        self.mlp = nn.Sequential(nn.Linear(c_in, c_out), nn.LeakyReLU(), nn.LayerNorm(c_out),
                                 nn.Linear(c_out, c_out), nn.LeakyReLU(), nn.LayerNorm(c_out))

    def forward(self, x, cluster, skip):
        x = x[cluster]
        if self.gated:
            skip = skip * (0.5 + torch.sigmoid(self.gate(torch.cat([x, skip], dim=1))))
        return self.mlp(torch.cat([x, skip], dim=1))


def fine_features(mlp, pos, refl, focal_pos, focal_refl, cell):
    """Offset from the focal point (over the cell), its length, own reflectance and its difference."""
    off = (pos - focal_pos) / cell
    own = refl.unsqueeze(1)
    inp = torch.cat([off, off.norm(dim=1, keepdim=True), own, own - focal_refl.unsqueeze(1)], dim=1)
    return mlp(inp)


def projection(c):
    return nn.Sequential(nn.Linear(c, c), nn.LayerNorm(c), nn.LeakyReLU(), nn.Linear(c, CONTRAST_DIM))


def _kaiming(layer):
    """Start values for the layers of the blocks and the head."""
    nn.init.kaiming_uniform_(layer.weight, mode='fan_in', nonlinearity='leaky_relu')
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


class PointsToWood(nn.Module):
    """Wood/leaf segmentation of TLS points. forward(batch) -> logits [N]."""

    def __init__(self, width=128, checkpointing=True):
        super().__init__()
        self.checkpointing = checkpointing
        if width < 32:
            raise ValueError('width must be 32 or more: 32 channels of the first stage hold the brightness summary')
        c1, c2, c3 = int(width * 1.5), 2 * width, 3 * width
        self.stage1 = Stage(1, 0, c1, first_block=0)
        self.stage2 = Stage(2, c1, c2, first_block=BLOCKS[0])
        self.stage3 = Stage(3, c2, c3, first_block=BLOCKS[0] + BLOCKS[1])
        self.up3 = Up(c3, c2, c3, gated=True)
        self.up2 = Up(c3, c1, c3, gated=True)
        self.up1 = Up(c3, FINE, c3, gated=False)
        self.follow2 = Block(c3, 0.0)   # on the 5.2 cm graph, after the merge
        self.follow1 = Block(c3, 0.0)   # on the 3.2 cm graph, after the merge
        self.fine = nn.Sequential(nn.Linear(6, FINE), nn.LayerNorm(FINE), nn.LeakyReLU(),
                                  nn.Linear(FINE, FINE), nn.LayerNorm(FINE), nn.LeakyReLU())
        self.head = nn.Sequential(nn.Linear(c3, 128), nn.LayerNorm(128), nn.LeakyReLU())
        self.refine = nn.Sequential(nn.Linear(128, 128), nn.LayerNorm(128), nn.LeakyReLU(),
                                    nn.Linear(128, 128), nn.LayerNorm(128))
        self.classifier = nn.Linear(128, 1)
        self.proj = nn.ModuleList([projection(c3) for _ in range(3)])
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for block in self.modules():
            if isinstance(block, Block):
                _kaiming(block.expand)
                _kaiming(block.project)
        for layer in (self.head[0], self.refine[0], self.refine[3], self.classifier):
            _kaiming(layer)
        for up in (self.up3, self.up2):
            nn.init.zeros_(up.gate[-1].weight)
            nn.init.zeros_(up.gate[-1].bias)
        nn.init.constant_(self.classifier.bias, -0.5)
        self.contrast = None

    def _run_stage(self, stage, x, pos, b, refl, run):
        cluster, pos_c, batch_c, refl_c, density, row, col, rank, m_src, m_dst, has = stage.build_graph(pos, b, refl)
        x, align = run(stage._run, x, pos, refl, pos_c, batch_c, refl_c, density, row, col, rank, m_src, m_dst, has)
        return x, pos_c, batch_c, refl_c, cluster, (m_src, m_dst, align, has.to(x.dtype))

    def forward(self, batch):
        pos, refl, b = batch.pos, batch.reflectance, batch.batch
        use_ckpt = self.training and self.checkpointing
        run = (lambda f, *a: checkpoint(f, *a, use_reentrant=False)) if use_ckpt else (lambda f, *a: f(*a))
        x1, pos1, b1, refl1, cl1, g1 = self._run_stage(self.stage1, None, pos, b, refl, run)
        x2, pos2, b2, refl2, cl2, g2 = self._run_stage(self.stage2, x1, pos1, b1, refl1, run)
        x3, _, _, _, cl3, _ = self._run_stage(self.stage3, x2, pos2, b2, refl2, run)
        fine = fine_features(self.fine, pos, refl, pos1[cl1], refl1[cl1], self.stage1.cell)
        d3 = self.up3(x3, cl3, x2)
        d3 = run(self.follow2, d3, b2, *g2)
        d2 = self.up2(d3, cl2, x1)
        d2 = run(self.follow1, d2, b1, *g1)
        d1 = self.up1(d2, cl1, fine)
        h = self.head(d1)
        logits = self.classifier(F.leaky_relu(h + self.refine(h))).squeeze(-1)
        self.contrast = self._contrast(batch, d1, d2, d3, cl1, cl2, g1, g2) if self.training else None
        return logits

    def _contrast(self, batch, d1, d2, d3, cl1, cl2, g1, g2):
        """(z, edges, wood share) for the points, the 3.2 cm cells and the 5.2 cm cells."""
        y = batch.y
        ones = torch.ones_like(y)
        n1, n2 = d2.size(0), d3.size(0)
        cnt1 = scatter_add(ones, cl1, dim=0, dim_size=n1).clamp(min=1.0)
        share1 = scatter_add(y, cl1, dim=0, dim_size=n1) / cnt1
        cl_pts2 = cl2[cl1]
        cnt2 = scatter_add(ones, cl_pts2, dim=0, dim_size=n2).clamp(min=1.0)
        share2 = scatter_add(y, cl_pts2, dim=0, dim_size=n2) / cnt2
        p_row, p_col, _, p_rank = neighbours(batch.pos, batch.batch, batch.pos, batch.batch, CONTACT)
        keep = (p_row != p_col) & (p_rank <= 32)   # enough slots so dense needles do not evict twig neighbours
        point_edges = torch.stack([p_col[keep], p_row[keep]])   # (neighbour, centre)
        levels = [(d1, point_edges, y), (d2, torch.stack(g1[:2]), share1), (d3, torch.stack(g2[:2]), share2)]
        return [(F.normalize(self.proj[k](feat), dim=1), graph, wood)
                for k, (feat, graph, wood) in enumerate(levels)]

    def parameter_groups(self, weight_decay):
        """Linear weights get weight decay; norms, biases, strengths, scales and offsets do not."""
        decay, none = [], []
        for name, p in self.named_parameters():
            (decay if name.endswith('weight') and p.dim() == 2 else none).append(p)
        return [{'params': decay, 'weight_decay': weight_decay}, {'params': none, 'weight_decay': 0.0}]


def load_model(path, device):
    """Load a PointsToWood checkpoint {'model': state_dict, 'width': int} in eval mode."""
    ck = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(ck, dict) or 'model' not in ck or 'width' not in ck:
        raise ValueError(f"{path} is not a PointsToWood checkpoint: expected keys 'model' and 'width'")
    model = PointsToWood(int(ck['width'])).to(device)
    model.load_state_dict(ck['model'])
    return model.eval()
