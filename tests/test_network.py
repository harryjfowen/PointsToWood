"""Tests of the network on synthetic cubes. Run: python tests/test_network.py"""
import os
import sys
import tempfile
import traceback
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import PointsToWood, load_model, follow_align, grid_cells
from src.conv import LineConv
from src.neighbours import neighbours

WIDTH = 32


# ----------------------------------------------------------------- helpers

def batch_of(cubes):
    """Several cubes in one batch: pos, reflectance, batch, y (training only)."""
    pos = torch.cat([c['pos'] for c in cubes])
    refl = torch.cat([c['refl'] for c in cubes])
    y = torch.cat([c['y'] for c in cubes])
    b = torch.cat([torch.full((len(c['pos']),), i, dtype=torch.long) for i, c in enumerate(cubes)])
    return SimpleNamespace(pos=pos, reflectance=refl, batch=b, y=y)


def random_cube(n, scale=0.9, seed=0):
    g = torch.Generator().manual_seed(seed)
    pos = (torch.rand(n, 3, generator=g) - 0.5) * scale
    return dict(pos=pos, refl=torch.rand(n, generator=g) * 2 - 1,
                y=(torch.rand(n, generator=g) > 0.5).float())


# ------------------------------------------------------------------ tests

def test_2_batch_independent():
    torch.manual_seed(1)
    net = PointsToWood(WIDTH).eval()
    a, b, c = random_cube(800, seed=2), random_cube(1500, scale=1.8, seed=3), random_cube(300, scale=0.5, seed=4)
    alone = net(batch_of([a]))
    together = net(batch_of([a, b, c]))
    diff = (alone - together[:len(alone)]).abs().max().item()
    assert diff < 1e-4, f'answer depends on the batch: {diff:.2e}'


def test_3_inverted_brightness_swaps_halves():
    """Inverting reflectance turns M_bright into M_dim and back (betas 5, 0, -5 are symmetric)."""
    R = 0.5
    conv = LineConv(0, 48).eval()
    pos = torch.cat([torch.linspace(-0.5, 0.5, 60).unsqueeze(1) * torch.tensor([1.0, 0, 0]),
                     (torch.rand(700, 3, generator=torch.Generator().manual_seed(0)) * 2 - 1) * torch.tensor([1.2, .8, .8])])
    refl = torch.cat([0.8 + 0.02 * torch.rand(60), -0.5 + 0.05 * torch.rand(700)])
    d = torch.cdist(pos, pos)
    rows, cols = [], []
    for i in range(len(pos)):
        order = torch.argsort(d[i])[:96]
        keep = order[(d[i, order] <= R) | (torch.arange(len(order)) == 0)]
        cols.append(keep)
        rows.append(torch.full((len(keep),), i, dtype=torch.long))
    row, col = torch.cat(rows), torch.cat(cols)
    dist = (pos[col] - pos[row]).norm(dim=1)
    rank = torch.cat([torch.arange(len(r)) for r in rows])
    res = {}
    for name, r in (('orig', refl), ('inv', -refl)):
        p_in = torch.cat([pos / R, r.unsqueeze(1)], 1)
        p_out = torch.cat([pos / R, r.unsqueeze(1), torch.zeros(len(pos), 1)], 1)
        with torch.no_grad():
            _, Mb, Md = conv(None, p_in, p_out, col, row, rank)
        res[name] = (Mb, Md)
    diff_b = (res['inv'][0] - res['orig'][1]).abs().max().item()
    diff_d = (res['inv'][1] - res['orig'][0]).abs().max().item()
    assert diff_b < 1e-5 and diff_d < 1e-5, f'halves do not swap: {diff_b:.2e}, {diff_d:.2e}'
    # Same for the block's follow alignment: the two columns swap as well.
    mix = neighbours(pos, torch.zeros(len(pos), dtype=torch.long), pos, torch.zeros(len(pos), dtype=torch.long), R)
    keep = mix[3] > 0
    mix_dst, mix_src = mix[0][keep], mix[1][keep]
    al = {k: follow_align(pos, mix_src, mix_dst, res[k][0], res[k][1]) for k in res}
    assert (al['inv'][:, 0] - al['orig'][:, 1]).abs().max() < 1e-5


def test_4_degenerate_cubes_finite():
    cases = {
        'one point': dict(pos=torch.zeros(1, 3), refl=torch.tensor([0.3]), y=torch.tensor([1.0])),
        'two equal points': dict(pos=torch.zeros(2, 3), refl=torch.tensor([0.2, -0.4]), y=torch.tensor([0.0, 1.0])),
        'on a line': dict(pos=torch.arange(40).float().unsqueeze(1).repeat(1, 3) * 0.01,
                          refl=torch.rand(40) * 2 - 1, y=(torch.rand(40) > 0.5).float()),
        'constant reflectance': dict(random_cube(300, seed=5), refl=torch.full((300,), 0.1)),
    }
    net = PointsToWood(WIDTH)
    for train in (False, True):
        net.train(train)
        for name, c in cases.items():
            c = dict(c)
            c.setdefault('y', torch.zeros(len(c['pos'])))
            out = net(batch_of([c]))
            assert torch.isfinite(out).all(), f'{name} train={train}: output not finite'
            if train:
                loss = F.binary_cross_entropy_with_logits(out, c['y'])
                net.zero_grad()
                loss.backward()
                for pname, p in net.named_parameters():
                    if p.grad is not None:
                        assert torch.isfinite(p.grad).all(), f'{name}: grad of {pname} not finite'


def test_5_contrast_levels():
    torch.manual_seed(2)
    net = PointsToWood(WIDTH).train()
    cubes = [random_cube(700, seed=6), random_cube(500, scale=0.6, seed=7)]
    b = batch_of(cubes)
    net(b)
    levels = net.contrast
    assert len(levels) == 3
    n_pts = len(b.pos)
    z0, e0, w0 = levels[0]
    assert z0.shape == (n_pts, 32) and torch.allclose(z0.norm(dim=1), torch.ones(n_pts), atol=1e-5)
    dist0 = (b.pos[e0[0]] - b.pos[e0[1]]).norm(dim=1)
    assert (dist0 <= 0.05 + 1e-6).all(), 'point edge longer than 5 cm'
    assert torch.equal(w0, b.y), 'point share is the label'
    for lvl in (1, 2):
        z, e, w = levels[lvl]
        assert z.shape[1] == 32 and e.shape[0] == 2 and w.shape == (z.shape[0],)
        assert ((w >= 0) & (w <= 1)).all(), 'share outside 0..1'
    # Slow check of the 3.2 cm shares: the mean label of the points in each cell.
    cells = grid_cells(b.pos, b.reflectance, b.batch, net.stage1.cell)[0]
    slow = torch.stack([b.y[cells == i].mean() for i in range(int(cells.max()) + 1)])
    assert torch.allclose(levels[1][2], slow, atol=1e-6)
    # Edges of the cell levels exist between cells of one cube only.
    _, e2, _ = levels[2]
    assert e2.numel() > 0
    net.eval()
    net(b)
    assert net.contrast is None, 'contrast not None in eval mode'


def test_6_checkpoint_format():
    tmp = tempfile.mkdtemp(prefix='ckpt_')
    torch.manual_seed(3)
    net = PointsToWood(WIDTH).eval()
    cube = random_cube(900, seed=8)
    ref_out = net(batch_of([cube]))
    good = os.path.join(tmp, 'good.pth')
    torch.save({'model': net.state_dict(), 'width': WIDTH}, good)
    loaded = load_model(good, torch.device('cpu'))
    assert torch.equal(loaded(batch_of([cube])), ref_out), 'round trip differs'
    bad = os.path.join(tmp, 'bad.pth')
    torch.save(net.state_dict(), bad)
    try:
        load_model(bad, torch.device('cpu'))
    except ValueError as e:
        assert 'PointsToWood checkpoint' in str(e)
    else:
        raise AssertionError('other format was accepted')


def test_7_bfloat16_close_to_float32():
    torch.manual_seed(4)
    net = PointsToWood(WIDTH).train()
    c = random_cube(1200, seed=9)
    c['y'] = (c['pos'][:, 0] > 0).float()
    b = batch_of([c])
    out32 = net(b)
    loss32 = F.binary_cross_entropy_with_logits(out32, c['y'])
    net.zero_grad(); loss32.backward()
    net.zero_grad()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        out16 = net(b)
    loss16 = F.binary_cross_entropy_with_logits(out16.float(), c['y'])
    loss16.backward()
    assert torch.isfinite(out16).all() and torch.isfinite(loss16)
    for n, p in net.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f'bf16 grad {n} not finite'
    dlogit = (out16.float() - out32).abs().max().item()
    print(f'    bf16 vs fp32: logits max abs diff {dlogit:.2e}, loss {loss16.item():.4f} vs {loss32.item():.4f}')
    assert dlogit < 1.0 and abs(loss16.item() - loss32.item()) < 0.1


def test_0_neighbours_match_all_pairs():
    """The exact radius search equals a plain all-pairs search, in two cubes, with rotations
    and duplicates."""
    g = torch.Generator().manual_seed(11)
    pts, qry, pb, qb = [], [], [], []
    for cube_id in range(2):
        p = (torch.rand(300, 3, generator=g) - 0.5) * 0.6
        p[:20] = p[20:40]                                   # duplicates
        theta = 0.3 + cube_id
        rot = torch.tensor([[torch.cos(torch.tensor(theta)), -torch.sin(torch.tensor(theta)), 0.0],
                            [torch.sin(torch.tensor(theta)), torch.cos(torch.tensor(theta)), 0.0],
                            [0.0, 0.0, 1.0]])
        p = p @ rot.t()
        pts.append(p)
        pb.append(torch.full((300,), cube_id, dtype=torch.long))
        qry.append(p[::7].clone())
        qb.append(torch.full((len(p[::7]),), cube_id, dtype=torch.long))
    points, pbatch = torch.cat(pts), torch.cat(pb)
    query, qbatch = torch.cat(qry), torch.cat(qb)
    for radius in (0.08, 0.2, 0.5, 0.12):
        row, col, dist, rank = neighbours(query, qbatch, points, pbatch, radius)
        d = (query[:, None, :] - points[None, :, :]).norm(dim=2)   # exact, not the matmul shortcut
        same = qbatch[:, None] == pbatch[None, :]
        inside = (d <= radius) & same
        # Duplicates tie in distance, so compare the sorted distances of each query, and that
        # every returned point is inside the radius and in the query's cube.
        got_counts = torch.bincount(row, minlength=len(query))
        for i in range(len(query)):
            idx = inside[i].nonzero().flatten()
            want = torch.sort(d[i, idx]).values
            have = torch.sort(dist[row == i]).values
            assert have.numel() == want.numel() == int(got_counts[i]), f'query {i}: count differs'
            assert torch.allclose(have, want, atol=1e-6), f'radius {radius}: distances differ at query {i}'
            r_i = rank[row == i]
            assert torch.equal(r_i, torch.arange(len(r_i))), 'rank is not 0..n-1 in distance order'
        assert torch.equal(pbatch[col], qbatch[row]), 'edge crosses cubes'
        assert torch.all(dist >= 0)
        assert torch.all(dist <= radius + 1e-6)
        assert (row[1:] >= row[:-1]).all(), 'edges not sorted by query'


def test_8_quiet_where_nothing_differs():
    """Mixing leaves points alone when all neighbours are equal, and tiny noise stays tiny."""
    torch.manual_seed(5)
    net = PointsToWood(WIDTH).eval()
    block = net.stage1.blocks[0]
    x = torch.randn(1, block.mix_scale.numel()).repeat(6, 1)
    src, dst = torch.tensor([1, 2, 3, 4, 5, 0]), torch.arange(6)
    assert (block.mix(x, src, dst, torch.rand(6, 2), torch.ones(6)) - x).abs().max() < 1e-6
    c = random_cube(1500, seed=12)
    noisy = dict(c, refl=c['refl'] + 1e-6 * torch.randn(1500))
    with torch.no_grad():
        shift = (net(batch_of([c])) - net(batch_of([noisy]))).abs().median().item()
    assert shift < 1e-2, f'noise of 1e-6 in reflectance moves the middle answer by {shift:.1e}'


def test_9_gates_start_neutral():
    net = PointsToWood(WIDTH)
    for up in (net.up3, net.up2):
        assert not up.gate[-1].weight.any() and not up.gate[-1].bias.any()


TESTS = [fn for name, fn in sorted(globals().items()) if name.startswith('test_')]


if __name__ == '__main__':
    failed = 0
    for fn in TESTS:
        try:
            fn()
            print(f'{fn.__name__}: OK', flush=True)
        except Exception:
            failed += 1
            print(f'{fn.__name__}: FAIL', flush=True)
            traceback.print_exc()
    sys.exit(1 if failed else 0)
