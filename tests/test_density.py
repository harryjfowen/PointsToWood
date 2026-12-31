"""Tests for the density-robust network (radius, spread, point_norm, random point drop).

Run with pytest, or directly:  python tests/test_density.py
Prints each test name with OK or FAIL and exits 1 if any test fails.
"""
import importlib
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

from src.model import NetLight, NetFull, SAModule  # noqa: E402
from src.dataset import TrainingDataset, SHARD_FILENAME  # noqa: E402
from src.logger import ModelManager  # noqa: E402
from src.predicter import load_inference_model  # noqa: E402

OLD_COMMIT = '6389d0f'
DENSITY_KEYS = ('radius', 'spread', 'point_norm')
NEW = dict(radius=2.5, spread=True, point_norm=True)
SMALL = dict(num_classes=1, C=16, num_kernel_points=16, sa1_blocks=1, sa2_blocks=2, sa3_blocks=1, k_neighbors=16)


def make_cube(n, scale=1.0, seed=0):
    """Random cube of n points in a box of side `scale` (metres), centred on 0."""
    g = torch.Generator().manual_seed(seed)
    pos = (torch.rand(n, 3, generator=g) - 0.5) * scale
    refl = torch.rand(n, generator=g)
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


def load_old_modules():
    """Import src/model.py and src/AnisotropicConv.py as committed in OLD_COMMIT."""
    tmp = tempfile.mkdtemp(prefix='oldsrc_')
    pkg = os.path.join(tmp, 'oldsrc')
    os.makedirs(pkg)
    open(os.path.join(pkg, '__init__.py'), 'w').close()
    for name in ('model.py', 'AnisotropicConv.py'):
        text = subprocess.check_output(['git', 'show', f'{OLD_COMMIT}:src/{name}'], cwd=REPO).decode()
        text = text.replace('from src.AnisotropicConv', 'from oldsrc.AnisotropicConv')
        with open(os.path.join(pkg, name), 'w') as f:
            f.write(text)
    sys.path.insert(0, tmp)
    return importlib.import_module('oldsrc.model')


def run_model(model, data, train=False):
    model.train(train)
    return model(data)


# ----------------------------------------------------------------- tests

def test_a_old_mode_identical_to_committed_code():
    old = load_old_modules()
    pos, refl, _ = make_cube(2000, seed=1)
    data = cube_data(pos, refl)
    torch.manual_seed(0)
    new_light = NetLight(**SMALL).eval()
    old_light = old.NetLight(**SMALL).eval()
    old_light.load_state_dict(new_light.state_dict())
    assert torch.equal(run_model(new_light, data), run_model(old_light, data)), 'NetLight differs'

    torch.manual_seed(0)
    new_full = NetFull(num_classes=1, C=16).eval()
    old_full = old.NetFull(num_classes=1, C=16).eval()
    old_full.load_state_dict(new_full.state_dict())
    assert torch.equal(run_model(new_full, data), run_model(old_full, data)), 'NetFull differs'


def test_b_batch_invariance_new_mode():
    torch.manual_seed(0)
    model = NetLight(**SMALL, **NEW).eval()
    a = make_cube(800, scale=1.0, seed=2)
    b = make_cube(1500, scale=2.0, seed=3)
    c = make_cube(300, scale=0.5, seed=4)
    alone = run_model(model, cube_data(*a[:2]))
    together = run_model(model, batch_data([a, b, c]))
    diff = (alone - together[:len(alone)]).abs().max().item()
    assert diff < 1e-4, f'cube output changes with batch, max diff {diff:.2e}'


def test_c_neighbour_choice_matches_brute_force():
    torch.manual_seed(0)
    k = 8
    sa = SAModule(resolution=0.05, k=k, NN=[(0 + 4) * 16, 64, 32], num_blocks=1,
                  num_kernel_points=16, radius=2.5, spread=True)
    sa.eval()
    captured = []
    sa.conv.register_forward_pre_hook(lambda m, args: captured.append(args))
    pos, refl, _ = make_cube(700, scale=0.5, seed=5)
    batch = torch.zeros(len(pos), dtype=torch.long)
    sa(None, pos, batch, refl, torch.ones(1))
    _, (pos_conv, pos_conv_coarse), edge_index = captured[0]

    R = 2.5 * sa.resolution
    K = 3 * k
    coarse = pos_conv_coarse[:, :3].numpy().astype(np.float64) * R
    fine = pos.numpy().astype(np.float64)
    n_c = len(coarse)
    got = [[] for _ in range(n_c)]
    col, row = edge_index.numpy()
    for j, i in zip(col, row):
        got[i].append(j)
    dens = pos_conv_coarse[:, 4].numpy().astype(np.float64)

    for i in range(n_c):
        d = np.linalg.norm(fine - coarse[i], axis=1)
        order = np.argsort(d, kind='stable')[:K]        # nearest K
        keep = [j for r, j in enumerate(order) if d[j] <= R or r == 0]
        n_in = len(keep)
        if k < n_in:
            keep = [keep[(q * n_in) // k] for q in range(k)]  # spread: floor(i * n / k)
        assert sorted(got[i]) == sorted(keep), f'coarse {i}: neighbours differ'
        n_all = n_in
        n_back = round(np.expm1(dens[i] * np.log1p(K)))
        assert n_back == n_all, f'coarse {i}: density says {n_back}, brute force {n_all}'

    # Distances in the conv are true lengths divided by R.
    d_conv = torch.norm(pos_conv[col, :3] - pos_conv_coarse[row, :3], dim=1).numpy()
    d_true = np.linalg.norm(fine[col] - coarse[row], axis=1) / R
    assert np.allclose(d_conv, d_true, atol=1e-5), 'conv distances are not true length / R'
    assert (d_conv <= 1.0 + 1e-5).all(), 'an edge is longer than the radius'


def test_d_real_size_and_translation():
    torch.manual_seed(0)
    model = NetLight(**SMALL, **NEW).eval()
    pos, refl, _ = make_cube(800, scale=1.0, seed=6)
    base = run_model(model, cube_data(pos, refl))
    big = run_model(model, cube_data(pos * 2.0, refl))
    assert not torch.allclose(base, big, atol=1e-3), 'scaled cube gives the same output'

    # Float32 noise of 1e-7 already moves some outputs by ~0.5 (also in old mode, random weights),
    # so the move is made exact: positions are multiples of 2^-10, shifts are whole metres,
    # and the centre is a multiple of 2^-10. Then both cubes hold identical floats.
    p = torch.round(pos * 1024) / 1024
    centre = torch.round(p.mean(0) * 1024) / 1024
    shift = torch.tensor([1.0, 2.0, -3.0])
    a = run_model(model, cube_data(p - centre, refl))
    b = run_model(model, cube_data((p + shift) - (centre + shift), refl))
    diff = (a - b).abs().max().item()
    assert diff < 1e-4, f'moved cube differs, max diff {diff:.2e}'


def test_e_isolated_and_tiny_cubes_are_finite():
    torch.manual_seed(0)
    # A node with no mixing neighbour must keep its features exactly.
    from src.model import InvertedBottleneck
    block = InvertedBottleneck(16, 16, spatial_mixing=True, drop_isolated=True, point_norm=True).eval()
    x = torch.randn(4, 16)
    edge_index = torch.tensor([[1], [0]])  # only node 1 -> node 0; nodes 1, 2, 3 have no neighbour
    mixed = block._spatial_mix(x, edge_index)
    assert torch.equal(mixed[1:], x[1:]), 'node without neighbours was changed by mixing'
    model = NetLight(**SMALL, **NEW, spatial_mix_lite=True)
    cases = {
        'one point': (torch.zeros(1, 3), torch.rand(1)),
        'five points': make_cube(5, seed=7)[:2],
        'all equal': (torch.full((40, 3), 0.3), torch.rand(40)),
        'isolated': (torch.arange(12, dtype=torch.float).view(12, 1).repeat(1, 3) * 5.0, torch.rand(12)),
    }
    for name, (p, r) in cases.items():
        y = (torch.rand(len(p)) > 0.5).float()
        out = run_model(model, cube_data(p, r), train=True).reshape(-1)  # 1 point gives a 0-d output
        assert torch.isfinite(out).all(), f'{name}: output not finite'
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out, y.reshape(-1))
        model.zero_grad()
        loss.backward()
        for pname, q in model.named_parameters():
            if q.grad is not None:
                assert torch.isfinite(q.grad).all(), f'{name}: grad of {pname} not finite'


def _training_dataset(points, drop_prob, mode='train', tmp=None):
    """A TrainingDataset built from one shard file holding the given (n, 6) arrays."""
    shard = [{'name': 'plot_voxel_0', 'point_cloud': points, 'grid_size': 2.0}]
    torch.save(shard, os.path.join(tmp, SHARD_FILENAME))
    ds = TrainingDataset(tmp, augmentation=False, mode=mode, max_pts=0, device='cpu', pointcutmix=False)
    ds.drop_prob = drop_prob
    return ds


def _cloud(n, n_core=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    pts = torch.zeros(n, 6)
    pts[:, :3] = (torch.rand(n, 3, generator=g) - 0.5)
    pts[:, 3] = torch.rand(n, generator=g)
    pts[:, 4] = (torch.rand(n, generator=g) > 0.5).float()
    pts[:, 5] = 1.0
    if n_core is not None:
        pts[:, 5] = 0.0
        pts[:n_core, 5] = 1.0
    return pts


def test_f_random_drop_rules():
    tmp = tempfile.mkdtemp(prefix='drop_')
    # Share and minimum count on a large cube.
    ds = _training_dataset(_cloud(5000), drop_prob=1.0, tmp=tmp)
    kept = [ds._random_drop(*_split(ds._load_by_index(0)[0]))[0].shape[0] for _ in range(300)]
    assert min(kept) >= 312 and max(kept) <= 5000, f'share out of 1/16..1: {min(kept)}..{max(kept)}'
    logs = np.log(np.array(kept) / 5000.0)
    assert abs(logs.mean() - (-np.log(16) / 2)) < 0.25, 'share is not log-uniform'

    # A cube of 300 points keeps at least 128; a cube below 128 keeps everything.
    small = _training_dataset(_cloud(300), drop_prob=1.0, tmp=tmp)
    assert min(small._random_drop(*_split(small._load_by_index(0)[0]))[0].shape[0] for _ in range(200)) >= 128
    tiny = _training_dataset(_cloud(100), drop_prob=1.0, tmp=tmp)
    assert all(tiny._random_drop(*_split(tiny._load_by_index(0)[0]))[0].shape[0] == 100 for _ in range(50))

    # One core point among 1000: every drop keeps a core point.
    core_ds = _training_dataset(_cloud(1000, n_core=1), drop_prob=1.0, tmp=tmp)
    for _ in range(300):
        core = core_ds._random_drop(*_split(core_ds._load_by_index(0)[0]))[3]
        assert int(core.sum()) >= 1, 'no core point kept'

    # All arrays filtered alike: encode the row id in the arrays.
    ids = torch.arange(1000, dtype=torch.float)
    pts = _cloud(1000, n_core=50)
    pts[:, 3] = ids * 10.0
    pts[:, 4] = ids * 100.0
    keep_ds = _training_dataset(pts, drop_prob=1.0, tmp=tmp)
    p, r, y, c = keep_ds._random_drop(pts[:, :3], pts[:, 3], pts[:, 4], pts[:, 5] > 0.5)
    assert len(r) == len(y) == len(c) == len(p)
    assert torch.equal(r, pts[torch.round(r / 10.0).long(), 3])
    assert torch.equal(y, pts[torch.round(r / 10.0).long(), 4])
    assert torch.equal(c, pts[torch.round(r / 10.0).long(), 5] > 0.5)

    # __getitem__ keeps every array the same length.
    out = keep_ds[0]
    assert out.pos.shape[0] == out.reflectance.shape[0] == out.y.shape[0] == out.core.shape[0] == out.edge_scores.shape[0]

    # Off outside training and when drop_prob is 0.
    val = _training_dataset(_cloud(2000), drop_prob=1.0, mode='val', tmp=tmp)
    assert val[0].pos.shape[0] == 2000, 'validation dropped points'
    off = _training_dataset(_cloud(2000), drop_prob=0.0, tmp=tmp)
    assert off[0].pos.shape[0] == 2000, 'drop_prob 0 dropped points'


def _split(points):
    return points[:, :3], points[:, 3], points[:, 4], points[:, 5] > 0.5


def test_g_checkpoint_round_trip():
    torch.manual_seed(0)
    tmp = tempfile.mkdtemp(prefix='ckpt_')
    pos, refl, _ = make_cube(1200, seed=8)
    data = cube_data(pos, refl)

    model = NetLight(**SMALL, **NEW).eval()
    path = os.path.join(tmp, 'new.pt')
    torch.save(ModelManager(model, torch.device('cpu')).checkpoint_payload(), path)
    args = SimpleNamespace(model=path, wdir=tmp, batch_size=0, max_points_per_batch=32768)
    loaded = load_inference_model(args, device=torch.device('cpu'))
    assert (loaded.radius, loaded.spread, loaded.point_norm) == (2.5, True, True), 'new keys not restored'
    assert torch.equal(run_model(model, data), run_model(loaded, data)), 'new-mode round trip differs'

    # Old checkpoint: strip the new keys, it must load in old mode and match the old model.
    old_model = NetLight(**SMALL).eval()
    payload = ModelManager(old_model, torch.device('cpu')).checkpoint_payload()
    for key in DENSITY_KEYS:
        payload['model_config'].pop(key, None)
    path_old = os.path.join(tmp, 'old.pt')
    torch.save(payload, path_old)
    args_old = SimpleNamespace(model=path_old, wdir=tmp, batch_size=0, max_points_per_batch=32768)
    loaded_old = load_inference_model(args_old, device=torch.device('cpu'))
    assert loaded_old.radius == 0.0 and not loaded_old.spread and not loaded_old.point_norm
    assert torch.equal(run_model(old_model, data), run_model(loaded_old, data)), 'old payload differs'


TESTS = [v for k, v in list(globals().items()) if k.startswith('test_') and callable(v)]


def _main():
    failed = 0
    for fn in TESTS:
        name = fn.__name__
        try:
            fn()
            print(f'{name}: OK')
        except Exception:
            failed += 1
            print(f'{name}: FAIL')
            traceback.print_exc()
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    _main()
