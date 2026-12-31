"""Tests for steer, follow, loops and fine (radius mode).

Run with pytest, or directly:  python tests/test_follow.py
Prints each test name with OK or FAIL and exits 1 if any test fails.
"""
import importlib
import math
import os
import subprocess
import sys
import tempfile
import traceback
from types import SimpleNamespace

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

# This torch build has no torch.jit.script, which torch_geometric calls at import time.
# Test-only shim so the modules import; training code is not changed.
if not hasattr(torch.jit, 'script'):
    torch.jit.script = lambda obj, *a, **k: obj

from torch_geometric.data import Data  # noqa: E402
from torch_geometric.nn import knn_graph  # noqa: E402
from torch_geometric.utils import softmax  # noqa: E402
from sparsemax import Sparsemax  # noqa: E402

from src.model import NetLight, NetFull, SAModule  # noqa: E402
from src.AnisotropicConv import (  # noqa: E402
    AnisotropicConv, steer_gather_weights, steer_tensor, steer_readings, STEER_SIGMAS,
)
from src.logger import ModelManager  # noqa: E402
from src.predicter import load_inference_model  # noqa: E402

HEAD = 'HEAD'  # the latest commit; the switches-off outputs must equal it
SMALL = dict(num_classes=1, C=16, num_kernel_points=16, sa1_blocks=1, sa2_blocks=2, sa3_blocks=1, k_neighbors=16)
# point_norm is the density option used by train.py; without it the residual GroupNorm mixes cubes.
ALL = dict(radius=2.5, steer=True, follow=True, loops=4, fine=True, spatial_mix_lite=True, point_norm=True)


def make_cube(n, scale=1.0, seed=0):
    """Random cube of n points in a box of side `scale` (metres), centred on 0."""
    g = torch.Generator().manual_seed(seed)
    pos = (torch.rand(n, 3, generator=g) - 0.5) * scale
    refl = torch.rand(n, generator=g) * 2 - 1
    y = (torch.rand(n, generator=g) > 0.5).float()
    return pos, refl, y


def cube_data(pos, refl):
    """One cube as a Data object (what the model gets from the loader)."""
    sf = torch.sqrt((pos - pos.mean(0)).pow(2).sum(1)).max().clamp(min=1e-8).reshape(1)
    return Data(pos=pos, reflectance=refl, batch=torch.zeros(len(pos), dtype=torch.long),
                sf=sf, voxel_size=2.0)


def batch_data(cubes):
    """Several cubes in one batch, the way the loader stacks them."""
    pos = torch.cat([c[0] for c in cubes])
    refl = torch.cat([c[1] for c in cubes])
    batch = torch.cat([torch.full((len(c[0]),), i, dtype=torch.long) for i, c in enumerate(cubes)])
    sf = torch.stack([torch.sqrt((c[0] - c[0].mean(0)).pow(2).sum(1)).max().clamp(min=1e-8) for c in cubes])
    return Data(pos=pos, reflectance=refl, batch=batch, sf=sf, voxel_size=2.0)


def run_model(model, data, train=False):
    model.train(train)
    return model(data)


def load_head_modules():
    """Import src/model.py and src/AnisotropicConv.py as committed in HEAD."""
    tmp = tempfile.mkdtemp(prefix='headsrc_')
    pkg = os.path.join(tmp, 'headsrc')
    os.makedirs(pkg)
    open(os.path.join(pkg, '__init__.py'), 'w').close()
    for name in ('model.py', 'AnisotropicConv.py'):
        text = subprocess.check_output(['git', 'show', f'{HEAD}:src/{name}'], cwd=REPO).decode()
        text = text.replace('from src.AnisotropicConv', 'from headsrc.AnisotropicConv')
        with open(os.path.join(pkg, name), 'w') as f:
            f.write(text)
    sys.path.insert(0, tmp)
    return importlib.import_module('headsrc.model')


# ------------------------------------------------------------ numpy references

def np_shift(beta, r, idx, n):
    """Per-edge shift: focal max if beta >= 0, focal min otherwise."""
    out = np.zeros_like(r)
    for i in range(n):
        m = idx == i
        if m.any():
            out[m] = r[m].max() if beta >= 0 else r[m].min()
    return out


def np_gather(a, r, idx, gather, betas, n):
    """Slow version of steer_gather_weights, straight from the formula."""
    W = np.zeros((3, len(r), a.shape[1]))
    for g in range(3):
        b = betas[g]
        e = np.exp(b * (r - np_shift(b, r, idx, n)))
        for i in range(n):
            ids = np.where((idx == i) & gather)[0]
            for k in range(a.shape[1]):
                den = sum(a[j, k] * e[j] for j in ids)
                for j in ids:
                    W[g, j, k] = a[j, k] * e[j] / den if den > 0 else 0.0
    return W


def np_tensor(u, r, idx, beta, nonself, n):
    """Slow M = sum w u u^T / sum w over non-self edges, identity/3 if none."""
    M = np.zeros((n, 3, 3))
    w = np.exp(beta * (r - np_shift(beta, r, idx, n))) * nonself
    for i in range(n):
        ids = np.where((idx == i) & nonself)[0]
        if len(ids) == 0:
            M[i] = np.eye(3) / 3
            continue
        num = sum(w[j] * np.outer(u[j], u[j]) for j in ids)
        M[i] = num / sum(w[j] for j in ids)
    return M


def np_readings(d, r, idx, betas, n):
    out = np.zeros((n, 6))
    col = 0
    for sigma in STEER_SIGMAS:
        for b in betas:
            for i in range(n):
                ids = np.where(idx == i)[0]
                w = np.exp(b * r[ids] - (d[ids] / sigma) ** 2 / 2)
                out[i, col] = (w * r[ids]).sum() / w.sum()
            col += 1
    return out


def random_neighbourhoods(seed, n_nodes=12, max_nb=9, K=24):
    """Random edge list: a self edge per node plus 0..max_nb neighbours, sparsemax weights."""
    rng = np.random.default_rng(seed)
    idx, u, d, r, src_list = [], [], [], [], []
    for i in range(n_nodes):
        idx.append(i); u.append(np.zeros(3)); d.append(0.0); r.append(rng.uniform(-1, 1))
        for _ in range(rng.integers(0, max_nb + 1)):
            v = rng.normal(size=3)
            v /= np.linalg.norm(v)
            idx.append(i); u.append(v); d.append(rng.uniform(0.05, 1.0)); r.append(rng.uniform(-1, 1))
    idx = np.array(idx); u = np.array(u); d = np.array(d); r = np.array(r)
    nonself = d > 1e-8
    # Kernel directions: 16 fixed random ones, sparsemax of the cosine with the edge direction.
    kd = rng.normal(size=(16, 3)); kd /= np.linalg.norm(kd, axis=1, keepdims=True)
    cos = np.clip(u @ kd.T, -1, 1)
    a = Sparsemax(dim=1)(torch.tensor(cos * 3.0, dtype=torch.float64)).numpy()
    a[~nonself] = 0.0
    a[~nonself, 0] = 1.0
    # Gathering: nearest K per node (by distance), as the radius path does.
    gather = np.zeros(len(idx), bool)
    for i in range(n_nodes):
        ids = np.where(idx == i)[0]
        order = ids[np.argsort(d[ids], kind='stable')]
        gather[order[:K]] = True
    return idx, u, d, r, a, nonself, gather, n_nodes


# ------------------------------------------------------------------ tests

def test_a_switches_off_identical_to_head():
    old = load_head_modules()
    cases = [
        ('NetLight old mode', NetLight, old.NetLight, dict(SMALL)),
        ('NetLight radius', NetLight, old.NetLight, dict(SMALL, radius=2.5)),
        ('NetLight radius spread', NetLight, old.NetLight, dict(SMALL, radius=2.5, spread=True)),
        ('NetFull old mode', NetFull, old.NetFull, dict(num_classes=1, C=16)),
        ('NetFull radius', NetFull, old.NetFull, dict(num_classes=1, C=16, radius=2.5)),
    ]
    pos, refl, _ = make_cube(1500, seed=1)
    data = cube_data(pos, refl)
    for name, New, Old, kw in cases:
        torch.manual_seed(0)
        new = New(**kw).eval()
        old_m = Old(**kw).eval()
        old_m.load_state_dict(new.state_dict())
        assert set(new.state_dict()) == set(old_m.state_dict()), f'{name}: state dict keys differ'
        a = run_model(new, data)
        b = run_model(old_m, data)
        assert torch.equal(a, b), f'{name}: outputs differ from HEAD'


def test_b_steer_formulas_match_numpy():
    torch.manual_seed(0)
    betas = [1.7, 0.0, -2.3]
    for seed in range(3):
        idx, u, d, r, a, nonself, gather, n = random_neighbourhoods(seed)
        t = lambda x: torch.tensor(x, dtype=torch.float64)
        it = torch.tensor(idx, dtype=torch.long)
        gm = gather
        W = steer_gather_weights(t(a[gm]), t(r[gm]), it[gm], t(betas), n).numpy()
        Wn = np_gather(a, r, idx, gather, betas, n)[:, gm]
        assert np.allclose(W, Wn, atol=1e-10), f'gather weights differ (seed {seed})'

        Mb = steer_tensor(t(u), t(r), it, betas[0], torch.tensor(nonself), n).numpy()
        Mbn = np_tensor(u, r, idx, betas[0], nonself, n)
        assert np.allclose(Mb, Mbn, atol=1e-10), f'M_bright differs (seed {seed})'
        Md = steer_tensor(t(u), t(r), it, betas[2], torch.tensor(nonself), n).numpy()
        Mdn = np_tensor(u, r, idx, betas[2], nonself, n)
        assert np.allclose(Md, Mdn, atol=1e-10), f'M_dim differs (seed {seed})'

        R_ = steer_readings(t(d).unsqueeze(1), t(r), it, betas, n).numpy()
        Rn = np_readings(d, r, idx, betas, n)
        assert np.allclose(R_, Rn, atol=1e-10), f'readings differ (seed {seed})'

    # beta = 0: the gathering weights are a / sum a, so the gathered value is today's sum(a f) / n.
    idx, u, d, r, a, nonself, gather, n = random_neighbourhoods(7)
    t = lambda x: torch.tensor(x, dtype=torch.float64)
    it = torch.tensor(idx, dtype=torch.long)
    feat = torch.randn(len(idx), 5, dtype=torch.float64)
    g = torch.tensor(gather)
    W = steer_gather_weights(t(a)[g], t(r)[g], it[g], t([0.0, 0.0, 0.0]), n)
    for k in range(a.shape[1]):
        steered = torch.zeros(n, 5, dtype=torch.float64).index_add_(
            0, it[g], feat[g] * W[0, :, k].unsqueeze(1))
        kmass = torch.zeros(n, dtype=torch.float64).index_add_(0, it[g], t(a)[g, k])
        ncount = torch.zeros(n, dtype=torch.float64).index_add_(0, it[g], t(a)[g].sum(1))
        steered = steered * (kmass / ncount).unsqueeze(1)
        plain = torch.zeros(n, 5, dtype=torch.float64).index_add_(0, it[g], feat[g] * t(a)[g, k].unsqueeze(1))
        plain = plain / ncount.unsqueeze(1)
        assert torch.allclose(steered, plain, atol=1e-10), f'beta 0 differs from unsteered gathering (k={k})'


def test_b2_full_steered_aggregate_matches_reference():
    """The conv output (no local MLP, no flashlight MLP) equals a slow formula, and memory_efficient
    gives the same numbers."""
    torch.manual_seed(0)
    idx, u, d, r, a, nonself, gather, n = random_neighbourhoods(11, n_nodes=10, max_nb=9)
    c = 7  # feature channels before rel_dir and dist
    feat = torch.randn(len(idx), c + 4, dtype=torch.float64)
    ext = torch.cat([feat, torch.tensor(r).unsqueeze(1).expand(-1, 3)], dim=1).numpy()
    betas = torch.tensor([1.3, 0.2, -1.1], dtype=torch.float64)
    conv = AnisotropicConv(local_nn=None, real_dist=True, steer=True, flashlight_out_dim=0).double().eval()
    with torch.no_grad():
        conv.steer_beta.copy_(betas)
    conv_me = AnisotropicConv(local_nn=None, real_dist=True, steer=True, flashlight_out_dim=0,
                              memory_efficient=True).double().eval()
    conv_me.load_state_dict(conv.state_dict())
    rel = torch.tensor(u, dtype=torch.float64)
    dd = torch.tensor(d, dtype=torch.float64).unsqueeze(1)
    it = torch.tensor(idx, dtype=torch.long)
    gm = torch.tensor(gather)
    ref_in = dict(weights=torch.tensor(a), refl_j=torch.tensor(r), rel_dir=rel, is_self_loop=torch.tensor(~nonself),
                  dists=dd, density_e=None, gather=gm, index=it, dim_size=n)
    with torch.no_grad():
        out = conv._steer_aggregate(feat, ref_in['weights'], ref_in['refl_j'], rel, ref_in['is_self_loop'],
                                    dd, None, gm, it, n)
        out_me = conv_me._steer_aggregate(feat, ref_in['weights'], ref_in['refl_j'], rel,
                                          ref_in['is_self_loop'], dd, None, gm, it, n)
    W = np_gather(a, r, idx, gather, betas.tolist(), n)
    K = a.shape[1]
    ref = np.zeros((n, K, c + 7))
    for i in range(n):
        ids = np.where((idx == i) & gather)[0]
        mass = a[ids].sum(0)
        cnt = mass.sum()
        for k in range(K):
            for ch in range(c + 7):
                g = conv._group_channels(c)
                grp = [q for q in range(3) if ch in g[q]][0]
                ref[i, k, ch] = sum(ext[j, ch] * W[grp, j, k] for j in ids) * mass[k] / max(cnt, 1e-8)
    got = out[:, :K * (c + 7)].reshape(n, K, c + 7).numpy()
    assert np.allclose(got, ref, atol=1e-8), f'steered aggregate differs from reference: {np.abs(got-ref).max():.2e}'
    got_me = out_me[:, :K * (c + 7)].numpy()
    assert np.allclose(got_me, out[:, :K * (c + 7)].numpy(), atol=1e-10), 'memory_efficient differs'


def _line_cloud(seed=0, line_refl=0.8, dull_refl=-0.5, invert=False):
    """Bright (or dull, if invert) points on the x axis, in a cloud of random points off the line."""
    g = torch.Generator().manual_seed(seed)
    xs = torch.linspace(-0.5, 0.5, 60)
    line = torch.stack([xs, torch.zeros(60), torch.zeros(60)], 1)
    bg = (torch.rand(700, 3, generator=g) * torch.tensor([1.2, 0.8, 0.8]) - torch.tensor([0.6, 0.4, 0.4]))
    pos = torch.cat([line, bg])
    lr = torch.full((60,), line_refl + 0.02 * torch.randn(60, generator=g).clamp(-1, 1).mean().item())
    lr = lr + 0.02 * (torch.rand(60, generator=g) - 0.5)
    br = dull_refl + 0.05 * (torch.rand(700, generator=g) - 0.5)
    refl = torch.cat([lr, br])
    if invert:
        refl = -refl
    is_line = torch.cat([torch.ones(60, dtype=torch.bool), torch.zeros(700, dtype=torch.bool)])
    return pos, refl, is_line


def _brute_edges(pos, R, K):
    """Edges from every point (coarse = all) to the nearest K within R, incl. self."""
    d = torch.cdist(pos, pos)
    rows, cols = [], []
    for i in range(len(pos)):
        order = torch.argsort(d[i])[:K]
        keep = order[(d[i, order] <= R) | (torch.arange(len(order)) == 0)]
        rows.append(torch.full((len(keep),), i, dtype=torch.long))
        cols.append(keep)
    row = torch.cat(rows)
    col = torch.cat(cols)
    return torch.stack([col, row]), row, col


def test_c_bright_line_meaning():
    torch.manual_seed(0)
    R = 0.5
    K = 96
    conv = AnisotropicConv(local_nn=None, num_kernel_points=16, real_dist=True, steer=True, flashlight_out_dim=0).eval()
    for invert, key, sel in [(False, 'last_M_bright', 0), (True, 'last_M_dim', 2)]:
        pos, refl, is_line = _line_cloud(invert=invert)
        ei, row, col = _brute_edges(pos, R, K)
        gather = torch.ones(len(row), dtype=torch.bool)
        pos_conv = torch.cat([pos / R, refl.unsqueeze(1)], 1)
        pos_c = torch.cat([pos / R, refl.unsqueeze(1), torch.zeros(len(pos), 1)], 1)
        conv.last_M_bright = None
        with torch.no_grad():
            conv(None, (pos_conv, pos_c), ei, gather=gather)
        M = conv.last_M_bright if not invert else conv.last_M_dim
        evals, evecs = torch.linalg.eigh(M)
        main = evecs[:, :, -1]  # eigenvector of the largest eigenvalue
        cos = main[:, 0].abs()  # line direction is the x axis
        angle = torch.rad2deg(torch.arccos(cos.clamp(max=1.0)))
        frac = (angle[is_line][1:-1] < 10).float().mean().item()
        assert frac >= 0.8, f'{key}: only {frac:.2f} of line points have the axis within 10 degrees'

    # Follow: among coarse nodes = all points, on-line neighbours get higher weight than beside.
    pos, refl, is_line = _line_cloud(invert=False)
    ei, row, col = _brute_edges(pos, R, K)
    pos_conv = torch.cat([pos / R, refl.unsqueeze(1)], 1)
    pos_c = torch.cat([pos / R, refl.unsqueeze(1), torch.zeros(len(pos), 1)], 1)
    conv.last_M_bright = None
    with torch.no_grad():
        conv(None, (pos_conv, pos_c), ei, gather=torch.ones(len(row), dtype=torch.bool))
    mix = knn_graph(pos, k=16, loop=False)
    mix = mix[:, torch.norm(pos[mix[0]] - pos[mix[1]], dim=1) <= R]
    align = SAModule._follow_align(pos, mix, conv.last_M_bright, conv.last_M_dim)[:, 0]
    w = softmax(align * 4.0, mix[1], num_nodes=len(pos))  # gamma = 4 as at the start
    src, dst = mix
    on = is_line[src] & (torch.abs(pos[src, 1:]).max(1).values < 0.05)
    off = (~is_line[src]) & is_line[dst]
    assert on.any() and off.any(), 'no on-line or off-line neighbours'
    assert w[on].mean() > w[off].mean(), 'follow does not favour on-line neighbours'


def _all_switch_models(seed=0):
    torch.manual_seed(seed)
    light = NetLight(**SMALL, **ALL).eval()
    full = NetFull(num_classes=1, C=16, radius=2.5, steer=True, follow=True, loops=4, fine=True,
                   spatial_mix_lite=True, sa2_blocks=3, point_norm=True).eval()
    return {'NetLight': light, 'NetFull': full}


def test_d_degenerate_cubes_finite():
    cases = {
        'missing reflectance': (make_cube(600, seed=3)[0], torch.full((600,), 0.25)),
        'one point': (torch.zeros(1, 3), torch.rand(1)),
        'five points': make_cube(5, seed=7)[:2],
        'isolated': (torch.arange(12, dtype=torch.float).view(12, 1).repeat(1, 3) * 5.0, torch.rand(12)),
        'all equal points': (torch.full((40, 3), 0.3), torch.rand(40)),
    }
    for mname, model in _all_switch_models().items():
        for name, (p, r) in cases.items():
            y = (torch.rand(len(p)) > 0.5).float()
            out = run_model(model, cube_data(p, r), train=True).reshape(-1)
            assert torch.isfinite(out).all(), f'{mname} {name}: output not finite'
            loss = torch.nn.functional.binary_cross_entropy_with_logits(out, y.reshape(-1))
            model.zero_grad()
            loss.backward()
            for pname, q in model.named_parameters():
                if q.grad is not None:
                    assert torch.isfinite(q.grad).all(), f'{mname} {name}: grad of {pname} not finite'


def test_e_batch_invariance_all_switches():
    for mname, model in _all_switch_models(seed=1).items():
        a = make_cube(800, scale=1.0, seed=2)
        b = make_cube(1500, scale=2.0, seed=3)
        c = make_cube(300, scale=0.5, seed=4)
        alone = run_model(model, cube_data(*a[:2]))
        together = run_model(model, batch_data([a, b, c]))
        diff = (alone - together[:len(alone)]).abs().max().item()
        assert diff < 1e-4, f'{mname}: cube output changes with batch, max diff {diff:.2e}'


def test_f_loops_share_weights():
    torch.manual_seed(0)
    one = NetLight(**SMALL, radius=2.5, steer=True, follow=True, spatial_mix_lite=True, loops=1).eval()
    torch.manual_seed(0)
    four = NetLight(**SMALL, radius=2.5, steer=True, follow=True, spatial_mix_lite=True, loops=4).eval()
    p1 = dict(one.named_parameters())
    p4 = dict(four.named_parameters())
    extra = set(p4) - set(p1)
    assert extra == {'sa2_module.loop_offset'}, f'unexpected extra parameters: {extra}'
    sa2_1 = sum(p.numel() for n, p in p1.items() if n.startswith('sa2_module'))
    sa2_4 = sum(p.numel() for n, p in p4.items() if n.startswith('sa2_module')) - p4['sa2_module.loop_offset'].numel()
    assert sa2_1 == sa2_4, 'sa2 parameters grow with loops'
    assert p4['sa2_module.loop_offset'].shape == (4, p4['sa2_module.loop_offset'].shape[1])
    assert torch.count_nonzero(p4['sa2_module.loop_offset']) == 0, 'offsets not zero at start'

    # loops 1 is the same as a model without the loops argument.
    torch.manual_seed(0)
    plain = NetLight(**SMALL, radius=2.5, steer=True, follow=True, spatial_mix_lite=True).eval()
    plain.load_state_dict(one.state_dict())
    pos, refl, _ = make_cube(900, seed=9)
    assert torch.equal(run_model(one, cube_data(pos, refl)), run_model(plain, cube_data(pos, refl))), \
        'loops 1 differs from the model without loops'

    # Gradient reaches the offsets.
    model = four.train()
    out = model(cube_data(pos, refl)).reshape(-1)
    out.sum().backward()
    g = four.sa2_module.loop_offset.grad
    assert g is not None and float(g.abs().sum()) > 0, 'no gradient on the loop offsets'


def test_g_fine_separates_points_in_one_cell():
    torch.manual_seed(0)
    pos, refl, _ = make_cube(2000, scale=0.3, seed=11)
    data = cube_data(pos, refl)
    base = NetLight(**SMALL, radius=2.5, steer=True, follow=True, spatial_mix_lite=True, fine=False).eval()
    fine = NetLight(**SMALL, radius=2.5, steer=True, follow=True, spatial_mix_lite=True, fine=True).eval()
    # Find two points that share a 3.2 cm cell at stage 1.
    cell = base.sa1_module.resolution
    cluster = base.sa1_module._fixed_grid_cluster(torch.cat([pos, refl.unsqueeze(1)], 1),
                                                  torch.zeros(len(pos), dtype=torch.long), cell)[0]
    pairs = None
    for c in torch.unique(cluster):
        ids = torch.where(cluster == c)[0]
        if len(ids) >= 2:
            pairs = ids[:2]
            break
    assert pairs is not None, 'no two points in one cell'
    i, j = int(pairs[0]), int(pairs[1])
    # Same features in the cell, so the fine-off output is equal for both points.
    off = run_model(base, data)
    assert (off[i] - off[j]).abs().item() < 1e-6, 'fine off: points in one cell differ'
    on = run_model(fine, data)
    assert (on[i] - on[j]).abs().item() > 1e-6, 'fine on: points in one cell still get the same answer'


def test_h_checkpoint_round_trip():
    tmp = tempfile.mkdtemp(prefix='ckpt_')
    os.makedirs(os.path.join(tmp, 'model'))
    pos, refl, _ = make_cube(1200, seed=21)
    data = cube_data(pos, refl)
    models = {
        'NetLight': NetLight(**SMALL, **ALL),
        'NetFull': NetFull(num_classes=1, C=16, radius=2.5, steer=True, follow=True, loops=4, fine=True,
                           spatial_mix_lite=True, sa2_blocks=3, point_norm=True),
    }
    for name, model in models.items():
        model.eval()
        ref = run_model(model, data)
        path = os.path.join(tmp, 'model', f'{name}.pth')
        torch.save(ModelManager(model, torch.device('cpu')).checkpoint_payload(), path)
        args = SimpleNamespace(model=f'{name}.pth', wdir=tmp, batch_size=0, max_points_per_batch=32768)
        loaded = load_inference_model(args, device=torch.device('cpu'))
        out = run_model(loaded, data)
        assert torch.equal(ref, out), f'{name}: outputs differ after checkpoint round trip'
        if name == 'NetFull':
            assert loaded.sa2_blocks == 3 and loaded.loops == 4, 'NetFull block count not restored'


def test_i_inverted_brightness_swaps_follow_halves():
    """Inverting reflectance swaps M_bright and M_dim exactly (betas 5, 0, -5), so the two
    follow alignments swap columns."""
    R = 0.5
    K = 96
    conv = AnisotropicConv(local_nn=None, num_kernel_points=16, real_dist=True, steer=True, flashlight_out_dim=0).eval()
    pos, refl, _ = _line_cloud(invert=False)
    ei, _, _ = _brute_edges(pos, R, K)
    mix = knn_graph(pos, k=16, loop=False)
    mix = mix[:, torch.norm(pos[mix[0]] - pos[mix[1]], dim=1) <= R]
    aligns = {}
    for name, r_ in (('orig', refl), ('inv', -refl)):
        pos_conv = torch.cat([pos / R, r_.unsqueeze(1)], 1)
        pos_c = torch.cat([pos / R, r_.unsqueeze(1), torch.zeros(len(pos), 1)], 1)
        with torch.no_grad():
            conv(None, (pos_conv, pos_c), ei, gather=torch.ones(ei.size(1), dtype=torch.bool))
        aligns[name] = SAModule._follow_align(pos, mix, conv.last_M_bright, conv.last_M_dim)
    diff_b = (aligns['inv'][:, 0] - aligns['orig'][:, 1]).abs().max().item()
    diff_d = (aligns['inv'][:, 1] - aligns['orig'][:, 0]).abs().max().item()
    assert diff_b < 1e-5 and diff_d < 1e-5, f'halves do not swap: {diff_b:.2e}, {diff_d:.2e}'


def test_j_reflectance_augmentation_rules():
    from src import augmentation as A
    torch.manual_seed(0)
    # Rank stretch keeps the order and the range.
    r = torch.rand(500) * 2 - 1
    out = A.rank_stretch_reflectance(r)
    assert torch.equal(torch.argsort(r), torch.argsort(out)) or (out.argsort() == r.argsort()).all(), 'stretch changed order'
    assert out.min() >= -1 - 1e-6 and out.max() <= 1 + 1e-6, 'stretch left [-1, 1]'
    # Drift is linear along one direction (no clamping: start at 0, change < 0.3).
    pos = torch.randn(300, 3)
    out = A.drift_reflectance(torch.zeros(300), pos, max_change=0.3)
    X = torch.cat([pos, torch.ones(300, 1)], 1)
    coef = torch.linalg.lstsq(X, out.unsqueeze(1)).solution
    resid = (X @ coef - out.unsqueeze(1)).abs().max().item()
    assert resid < 1e-5, f'drift is not a linear ramp (residual {resid:.2e})'
    assert abs(out.min().item()) < 1e-6 and 0.0 < out.max().item() <= 0.3 + 1e-6, 'drift range wrong'
    # Clamp: values near the ends stay in [-1, 1] after drift and speckle.
    edge = torch.full((300,), 0.99)
    assert A.drift_reflectance(edge, pos).max() <= 1.0 and A.speckle_reflectance(edge).max() <= 1.0
    assert A.speckle_reflectance(-edge).min() >= -1.0

    # Probabilities over many draws (training mode, non-constant reflectance).
    counts = {'stretch': 0, 'drift': 0, 'speckle': 0, 'flip': 0, 'constant': 0}
    real = {k: getattr(A, n) for k, n in [('stretch', 'rank_stretch_reflectance'), ('drift', 'drift_reflectance'),
                                         ('speckle', 'speckle_reflectance'), ('flip', 'flip_reflectance'),
                                         ('constant', 'reflectance_constant_dropout')]}
    def wrap(name):
        def f(*args, **kw):
            counts[name] += 1
            return real[name](*args, **kw)
        return f
    for name, fn in [('stretch', 'rank_stretch_reflectance'), ('drift', 'drift_reflectance'),
                     ('speckle', 'speckle_reflectance'), ('flip', 'flip_reflectance'),
                     ('constant', 'reflectance_constant_dropout')]:
        setattr(A, fn, wrap(name))
    try:
        n = 3000
        pos_b = torch.randn(200, 3)
        lab = (torch.rand(200) > 0.5).float()
        refl = torch.rand(200) * 2 - 1
        for _ in range(n):
            A.augmentations(pos_b.clone(), refl.clone(), lab, 'train', difficulty=0.0)
        # Mild ops are skipped after a constant dropout, so their rate is p * (1 - constant share).
        keep = 1 - counts['constant'] / n
        assert abs(counts['stretch'] / n - 0.50 * keep) < 0.03, f"stretch rate {counts['stretch']/n:.3f}"
        assert abs(counts['drift'] / n - 0.30 * keep) < 0.03, f"drift rate {counts['drift']/n:.3f}"
        assert abs(counts['speckle'] / n - 0.30 * keep) < 0.03, f"speckle rate {counts['speckle']/n:.3f}"
        assert abs(counts['flip'] / n - 0.10) < 0.02, f"flip rate {counts['flip']/n:.3f}"
        for k in counts:
            counts[k] = 0
        for _ in range(n):
            A.augmentations(pos_b.clone(), refl.clone(), lab, 'train', difficulty=0.6)
        assert abs(counts['flip'] / n - 0.10) < 0.02, f"hard flip rate {counts['flip']/n:.3f}"
        assert abs(counts['constant'] / n - 0.10) < 0.02, f"hard constant rate {counts['constant']/n:.3f}"
        for k in counts:
            counts[k] = 0
        for _ in range(200):  # constant reflectance: mild ops skipped
            A.augmentations(pos_b.clone(), torch.full((200,), 0.3), lab, 'train', difficulty=0.0)
        assert counts['stretch'] == 0 and counts['drift'] == 0 and counts['speckle'] == 0, \
            'mild ops ran on constant reflectance'
    finally:
        for k, fn in [('stretch', 'rank_stretch_reflectance'), ('drift', 'drift_reflectance'),
                      ('speckle', 'speckle_reflectance'), ('flip', 'flip_reflectance'),
                      ('constant', 'reflectance_constant_dropout')]:
            setattr(A, fn, real[k])

    # Nothing changes reflectance outside training mode.
    refl = torch.rand(200) * 2 - 1
    _, r_val, _, _ = A.augmentations(pos_b.clone(), refl.clone(), lab, 'val')
    assert torch.equal(r_val, refl), 'val mode changed reflectance'
    _, r_nr, _, _ = A.augmentations(pos_b.clone(), refl.clone(), lab, 'val_no_reflectance')
    assert torch.equal(r_nr, torch.zeros_like(refl)), 'val_no_reflectance did not zero'


TESTS = [test_j_reflectance_augmentation_rules, test_a_switches_off_identical_to_head, test_b_steer_formulas_match_numpy,
         test_b2_full_steered_aggregate_matches_reference, test_i_inverted_brightness_swaps_follow_halves,
         test_c_bright_line_meaning, test_d_degenerate_cubes_finite,
         test_e_batch_invariance_all_switches, test_f_loops_share_weights,
         test_g_fine_separates_points_in_one_cell, test_h_checkpoint_round_trip]


def main():
    failed = 0
    for fn in TESTS:
        try:
            fn()
            print(f'{fn.__name__}: OK')
        except Exception:
            failed += 1
            print(f'{fn.__name__}: FAIL')
            traceback.print_exc()
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
