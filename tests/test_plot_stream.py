"""Tests for src/plot_stream.py. Run with pytest, or with `python tests/test_plot_stream.py`.

The checks use plain numpy (not the module's own functions) wherever they compare results.
"""
import os
import subprocess
import sys
import tempfile
import traceback

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import plot_stream as ps  # noqa: E402

SP = 0.02
WORK = tempfile.mkdtemp(prefix='p2w_plot_stream_')


# ---------------------------------------------------------------- helpers

def _write_ply(path, cols):
    """Binary little-endian PLY. cols: list of (name, type word, array)."""
    n = len(cols[0][2])
    head = ['ply', 'format binary_little_endian 1.0', f'element vertex {n}']
    head += [f'property {t} {nm}' for nm, t, _ in cols] + ['end_header']
    dt = np.dtype([(nm, '<' + {'float': 'f4', 'double': 'f8', 'uchar': 'u1', 'int': 'i4', 'float32': 'f4',
                               'uint8': 'u1', 'int32': 'i4'}[t]) for nm, t, _ in cols])
    arr = np.empty(n, dt)
    for nm, _, v in cols:
        arr[nm] = v
    with open(path, 'wb') as f:
        f.write(('\n'.join(head) + '\n').encode())
        f.write(arr.tobytes())
    return dt


def _read_ply_bin(path):
    """Independent reader for the test: header names/types and the structured rows."""
    with open(path, 'rb') as f:
        raw = f.read()
    end = raw.index(b'end_header\n') + len(b'end_header\n')
    lines = raw[:end].decode().splitlines()
    n = int([ln for ln in lines if ln.startswith('element vertex')][0].split()[2])
    props = [ln.split() for ln in lines if ln.startswith('property')]
    code = {'float': 'f4', 'float32': 'f4', 'double': 'f8', 'float64': 'f8', 'uchar': 'u1', 'uint8': 'u1',
            'int': 'i4', 'int32': 'i4'}
    dt = np.dtype([(p[2], '<' + code[p[1]]) for p in props])
    return np.frombuffer(raw[end:end + n * dt.itemsize], dt), [p[2] for p in props], [p[1] for p in props]


def _np_rank(r):
    """Average rank scaled to -1..1 over the finite values (as quantile_normalize_reflectance). Non-finite gets 0."""
    r = np.asarray(r, np.float32)
    out = np.zeros(len(r))
    fin = np.isfinite(r)
    v = r[fin]
    n = len(v)
    if n <= 1 or v.max() - v.min() < 1e-8:
        return out
    u, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    avg = (np.cumsum(cnt) - cnt) + (cnt - 1) / 2.0
    out[fin] = avg[inv.ravel()] / (n - 1) * 2.0 - 1.0
    return out


def _np_brightest(xyz, r, spacing=SP):
    """Index of the brightest return per cell (ties: first in file; non-finite lowest), numpy only."""
    o = np.floor(xyz[0].astype(np.float64))
    key = np.floor((xyz.astype(np.float64) - o) * (1.0 / spacing)).astype(np.int64)
    _, cid = np.unique(key, axis=0, return_inverse=True)
    cid = cid.ravel()
    rr = np.where(np.isfinite(r), r, -np.inf)
    order = np.lexsort((np.arange(len(r)), -rr, cid))
    cs = cid[order]
    first = np.r_[True, cs[1:] != cs[:-1]]
    return order[first], key


def _sig(v):
    return 1.0 / (1.0 + np.exp(-v))


class _Stand(torch.nn.Module):
    """Stand-in network: 10 * reflectance."""

    def forward(self, data):
        return 10.0 * data.reflectance


def _cloud(rng, n, ties=False, utm=False, neg=True):
    span = 3.0
    x = rng.uniform(-span if neg else 0, span, n)
    y = rng.uniform(-span if neg else 0, span, n)
    z = rng.uniform(0, 2.0, n)
    if utm:
        x = x + 458157.0
        y = y + 5431507.0
    r = rng.normal(size=n) * 50
    if ties:
        r = np.round(rng.uniform(0, 4, n))
    return np.stack([x, y, z], 1), r


# ---------------------------------------------------------------- tests

def test_thinning():
    rng = np.random.default_rng(1)
    cases = [
        ('ties and negative coordinates', *_cloud(rng, 30000, ties=True), True),
        ('float64 UTM coordinates', *_cloud(rng, 30000, utm=True), True),
        ('non-finite reflectance', *_cloud(rng, 20000), True),
    ]
    for name, xyz, r, _ in cases:
        if name.startswith('non-finite'):
            r = r.copy()
            r[rng.choice(len(r), 3000, replace=False)] = np.nan
            r[rng.choice(len(r), 500, replace=False)] = -np.inf
        _check_thin(name, xyz, r)
    # no reflectance column: first point per cell
    xyz, _ = _cloud(rng, 20000)
    path = os.path.join(WORK, 'thin_norefl.ply')
    _write_ply(path, [('x', 'double', xyz[:, 0]), ('y', 'double', xyz[:, 1]), ('z', 'double', xyz[:, 2])])
    out = ps.read_plot(path, spacing=SP)
    idx, key = _np_brightest(xyz, np.zeros(len(xyz)))
    assert len(out['cell']) == len(idx), ('no reflectance: kept cells', len(out['cell']), len(idx))
    assert np.all(out['refl'] == 0)
    _same_cells(out, idx, key, xyz, np.zeros(len(xyz)))
    # no_refl=True with a reflectance column behaves the same way
    path2 = os.path.join(WORK, 'thin_norefl2.ply')
    r = rng.normal(size=len(xyz))
    _write_ply(path2, [('x', 'float', xyz[:, 0]), ('y', 'float', xyz[:, 1]), ('z', 'float', xyz[:, 2]),
                       ('reflectance', 'float', r.astype(np.float32))])
    out2 = ps.read_plot(path2, spacing=SP, no_refl=True)
    idx2, key2 = _np_brightest(xyz, np.zeros(len(xyz)))
    _same_cells(out2, idx2, key2, xyz, np.zeros(len(xyz)))


def _check_thin(name, xyz, r):
    path = os.path.join(WORK, 'thin_%s.ply' % abs(hash(name)))
    _write_ply(path, [('x', 'double', xyz[:, 0]), ('y', 'double', xyz[:, 1]), ('z', 'double', xyz[:, 2]),
                      ('scalar_Reflectance', 'float', r.astype(np.float32))])
    out = ps.read_plot(path, spacing=SP)
    idx, key = _np_brightest(xyz, r.astype(np.float32))
    assert len(out['cell']) == len(idx), (name, 'kept cells', len(out['cell']), len(idx))
    rank_all = _np_rank(r.astype(np.float32))
    tol = 1e-6 if name.startswith('ties') else 0.002
    _same_cells(out, idx, key, xyz, r, rank_all, tol)


def _same_cells(out, idx, key, xyz, r, rank_all=None, tol=1e-6):
    """Kept cells and their values must match the numpy brightest return.
    Float reflectance is ranked by bins of 2^-12 of the float key, so there the rank may differ by up to 0.002."""
    if rank_all is None:
        rank_all = _np_rank(r)
    want = {tuple(key[i]): i for i in idx}
    got_keys = [tuple(c) for c in (out['cell']).astype(np.int64)]
    origin = np.floor(xyz[0].astype(np.float64))
    assert np.array_equal(out['origin'], origin), ('origin', out['origin'], origin)
    for j, k in enumerate(got_keys):
        i = want[k]
        assert abs(out['refl'][j] - rank_all[i]) < tol, ('rank of brightest', k, out['refl'][j], rank_all[i])
        assert np.all(np.abs(out['xyz'][j] - (xyz[i] - origin)) < 1e-4), ('xyz of brightest', k)


def test_rank_values():
    import torch as _t
    from src.utils import quantile_normalize_reflectance
    rng = np.random.default_rng(2)
    cases = {'integers 0..255': rng.integers(0, 256, 5000).astype(np.float32),
             'random floats with negatives': (rng.normal(size=5000) * 30).astype(np.float32)}
    for name, vals in cases.items():
        n = len(vals)
        xyz = np.stack([np.arange(n) * 0.05, np.full(n, 0.01), np.full(n, 0.01)], 1)
        path = os.path.join(WORK, 'rank_%d.ply' % n)
        _write_ply(path, [('x', 'double', xyz[:, 0]), ('y', 'double', xyz[:, 1]), ('z', 'double', xyz[:, 2]),
                          ('reflectance', 'float', vals)])
        out = ps.read_plot(path, spacing=SP)
        order = np.argsort(out['cell'][:, 0])
        got = out['refl'][order]
        want = quantile_normalize_reflectance(_t.tensor(vals)).numpy()
        tol = 1e-6 if name.startswith('integers') else 0.002
        assert np.max(np.abs(got - want)) < tol, (name, np.max(np.abs(got - want)))
        assert np.max(np.abs(got - _np_rank(vals))) < tol, (name, 'numpy rank')


def _cut_check(cell, offset, capacity=16384):
    point, ptr, is_core, box = ps.cut_cubes(cell, offset=offset, capacity=capacity)
    n = len(cell)
    assert np.all(np.bincount(point[is_core], minlength=n) == 1), 'each point must be core exactly once'
    counts = np.diff(ptr)
    assert counts.max() <= capacity, ('cube above capacity', counts.max())
    for c in range(len(box)):
        b = box[c]
        mem = point[ptr[c]:ptr[c + 1]]
        inbox = np.ones(n, bool)
        for ax in range(3):
            lo, hi = b[2 * ax], b[2 * ax + 1]
            inbox &= (cell[:, ax] >= lo - 8) & (cell[:, ax] < hi + 8)
        want = np.flatnonzero(inbox)
        assert np.array_equal(np.sort(mem), want), ('cube members differ from box search', c)
        core_want = np.ones(len(mem), bool)
        for ax in range(3):
            core_want &= (cell[mem, ax] >= b[2 * ax]) & (cell[mem, ax] < b[2 * ax + 1])
        assert np.array_equal(is_core[ptr[c]:ptr[c + 1]], core_want), ('core flags', c)


def test_cut_cubes():
    rng = np.random.default_rng(3)
    uniform = np.unique(rng.integers(0, [300, 60, 40], size=(60000, 3)), axis=0)
    dense = np.array(np.meshgrid(np.arange(80), np.arange(80), np.arange(40)), dtype=np.int64).reshape(3, -1).T
    line = np.stack([np.arange(2000), np.full(2000, 5), np.full(2000, 5)], 1)
    for name, cell in (('uniform', uniform), ('dense', dense), ('line', line)):
        for off in ((0, 0, 0), (3, 7, -5), (25, 1, 13)):
            _cut_check(cell.astype(np.int64), off)


def _predict(path, out, model=None, **kw):
    model = model or _Stand()
    return ps.predict_plot(path, out, model, 'cpu', **kw)


def _expected_pwood(xyz, r):
    best, key = _np_brightest(xyz, r)
    rank = _np_rank(r)
    val = np.zeros(len(xyz))
    _, cid = np.unique(key, axis=0, return_inverse=True)
    cid = cid.ravel()
    lut = {cid[i]: rank[i] for i in best}
    for i in range(len(xyz)):
        val[i] = _sig(10.0 * lut[cid[i]])
    return val


def test_predict_values_and_columns():
    rng = np.random.default_rng(4)
    xyz, r = _cloud(rng, 120000, ties=True)
    r = r.astype(np.float32)
    lab = rng.integers(0, 3, len(xyz)).astype(np.uint8)
    ids = np.arange(len(xyz), dtype=np.int32)
    old_pw = np.full(len(xyz), 9.0, np.float32)
    old_pr = np.full(len(xyz), 7, np.uint8)
    src = os.path.join(WORK, 'pred_in.ply')
    dt = _write_ply(src, [('x', 'double', xyz[:, 0]), ('y', 'double', xyz[:, 1]), ('z', 'double', xyz[:, 2]),
                          ('scalar_Reflectance', 'float', r), ('label', 'uchar', lab), ('id', 'int', ids),
                          ('pwood', 'float', old_pw), ('prediction', 'uchar', old_pr)])
    want = _expected_pwood(xyz, r)
    for rot in (1, 2, 4):
        out = os.path.join(WORK, f'pred_out_{rot}.ply')
        st = _predict(src, out, rotations=rot, block=20000)
        assert st['points'] == len(xyz) and st['skipped'] == 0
        rows, names, types = _read_ply_bin(out)
        assert names == ['x', 'y', 'z', 'scalar_Reflectance', 'label', 'id', 'prediction', 'pwood'], names
        assert types[-2:] == ['uchar', 'float'], types
        got = rows['pwood'].astype(np.float64)
        assert np.max(np.abs(got - want)) < 1e-3, ('pwood', rot, np.max(np.abs(got - want)))
        assert np.array_equal(rows['prediction'], (rows['pwood'] >= 0.5).astype(np.uint8))
        for nm in ('x', 'y', 'z', 'scalar_Reflectance', 'label', 'id'):
            assert rows[nm].tobytes() == _col(src, dt, nm).tobytes(), ('column changed', nm)
    # ascii PLY, one point, las
    _check_ascii(xyz[:500], r[:500])
    _check_single()
    _check_las(rng)
    _check_batches(rng)


def _col(path, dt, nm):
    with open(path, 'rb') as f:
        raw = f.read()
    end = raw.index(b'end_header\n') + len(b'end_header\n')
    arr = np.frombuffer(raw[end:], dt)
    return arr[nm].copy()


def _check_ascii(xyz, r):
    path = os.path.join(WORK, 'pred_ascii.ply')
    with open(path, 'w') as f:
        f.write('ply\nformat ascii 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n'
                'property float reflectance\nend_header\n' % len(xyz))
        for p, v in zip(xyz, r):
            f.write('%.6f %.6f %.6f %.4f\n' % (p[0], p[1], p[2], v))
    out = os.path.join(WORK, 'pred_ascii_out.ply')
    _predict(path, out, block=50000)
    rows, names, _ = _read_ply_bin(out)
    want_xyz = np.array([[float('%.6f' % v) for v in p] for p in xyz])
    want_r = np.array([float('%.4f' % v) for v in r])
    want = _expected_pwood(want_xyz, want_r)
    assert np.max(np.abs(rows['pwood'].astype(np.float64) - want)) < 1e-3, 'ascii pwood'
    assert names[-2:] == ['prediction', 'pwood']


def _check_single():
    path = os.path.join(WORK, 'pred_one.ply')
    _write_ply(path, [('x', 'float', np.array([1.5], np.float32)), ('y', 'float', np.array([2.5], np.float32)),
                      ('z', 'float', np.array([0.5], np.float32)), ('reflectance', 'float', np.array([3.0], np.float32))])
    out = os.path.join(WORK, 'pred_one_out.ply')
    st = _predict(path, out)
    rows, _, _ = _read_ply_bin(out)
    assert st['points'] == 1 and st['kept'] == 1
    assert abs(rows['pwood'][0] - 0.5) < 1e-3, ('single point', rows['pwood'][0])


def _check_las(rng):
    import laspy
    xyz, _ = _cloud(rng, 5000)
    path = os.path.join(WORK, 'pred_in.las')
    las = laspy.create(file_version='1.4', point_format=6)
    las.header.offsets = xyz.min(0)
    las.header.scales = [0.001, 0.001, 0.001]
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    las.write(path)
    out = os.path.join(WORK, 'pred_las_out.ply')
    _predict(path, out, block=1000)
    rows, names, _ = _read_ply_bin(out)
    assert len(rows) == 5000 and names[-2:] == ['prediction', 'pwood']
    # no reflectance in the table (load_file keeps only x, y, z): every point gets rank 0, pwood 0.5
    assert np.max(np.abs(rows['pwood'] - 0.5)) < 1e-3, 'las without reflectance'


def _check_batches(rng):
    seen = {}

    class Check(torch.nn.Module):
        def forward(self, data):
            b = data.batch.numpy() if hasattr(data.batch, 'numpy') else data.batch
            assert np.all(np.diff(b) >= 0), 'batch numbers must be increasing'
            u = np.unique(b)
            assert np.array_equal(u, np.arange(len(u))), 'batch numbers must be consecutive from 0'
            assert len(b) <= seen.get('ppb', 32768), ('batch above points_per_batch', len(b))
            assert float(data.voxel_size.reshape(-1)[0]) == 2.0
            d = np.diff(b)
            assert np.all((d == 0) | (d == 1)), 'points of one cube must be contiguous'
            assert len(data.sf) == len(u)
            seen['batches'] = seen.get('batches', 0) + 1
            return torch.zeros(len(b))

    xyz, r = _cloud(rng, 150000)
    path = os.path.join(WORK, 'batch_in.ply')
    _write_ply(path, [('x', 'double', xyz[:, 0]), ('y', 'double', xyz[:, 1]), ('z', 'double', xyz[:, 2]),
                      ('reflectance', 'float', r.astype(np.float32))])
    seen['ppb'] = 32768
    _predict(path, os.path.join(WORK, 'batch_out.ply'), model=Check(), points_per_batch=32768)
    assert seen.get('batches', 0) > 0


def test_real_network():
    try:
        import torch_scatter  # noqa: F401
    except ImportError:
        print('  (skipped: torch_scatter is not installed)')
        return
    from src.model import NetFull
    from src.predicter import load_inference_model
    import types as _types

    torch.manual_seed(0)
    net = NetFull(num_classes=1, C=16, num_kernel_points=16, spatial_mix_lite=True, flash_dim=32,
                  compressed_head=True, k_neighbors=32)
    ckpt = os.path.join(WORK, 'random_net.pth')
    torch.save({'model_state_dict': net.state_dict(),
                'model_config': {'model_family': 'full', 'c_base': 16, 'num_kernel_points': 16,
                                 'spatial_mix_lite': True, 'flash_dim': 32, 'compressed_head': True,
                                 'k_neighbors': 32}}, ckpt)
    # 3 m piece of ger08
    src_ply = '/mnt/user-data/uploads/pointstowood/data/library/ger08.ply'
    piece = os.path.join(WORK, 'piece3m.ply')
    from src.io import load_file
    df = load_file(src_ply)
    cx = df['x'].median()
    cy = df['y'].median()
    df = df[(df.x >= cx) & (df.x < cx + 3) & (df.y >= cy) & (df.y < cy + 3)]
    cols = [(c, 'double', df[c].to_numpy(np.float64)) for c in ('x', 'y', 'z')]
    _write_ply(piece, cols + [('reflectance', 'float', df['reflectance'].to_numpy(np.float32))]
               if 'reflectance' in df.columns else cols)
    # run predict.py as a separate process
    res = subprocess.run([sys.executable, os.path.join(ROOT, 'predict.py'), piece, '--model', ckpt,
                          '--num-procs', '2'], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    out = os.path.join(WORK, 'piece3m-ptw.ply')
    rows, names, _ = _read_ply_bin(out)
    assert len(rows) == len(df)
    pw = rows['pwood'].astype(np.float64)
    assert np.all(np.isfinite(pw)) and pw.min() >= 0 and pw.max() <= 1
    # in-process run of the same network: same batches, so the answers must agree with the CLI run
    loaded = _types.SimpleNamespace(wdir=ROOT, model=ckpt, batch_size=0, max_points_per_batch=32768)
    model = load_inference_model(loaded, torch.device('cpu'))
    inproc = os.path.join(WORK, 'piece3m_inproc.ply')
    ps.predict_plot(piece, inproc, model, 'cpu', points_per_batch=loaded.max_points_per_batch)
    ref, _, _ = _read_ply_bin(inproc)
    assert np.array_equal(ref['x'], rows['x']) and np.array_equal(ref['z'], rows['z']), 'order of points changed'
    assert np.max(np.abs(ref['pwood'].astype(np.float64) - pw)) < 1e-4, (
        'predict.py vs in-process run', np.max(np.abs(ref['pwood'].astype(np.float64) - pw)))


# ---------------------------------------------------------------- pipeline, memory, LAS and messages

def _expect_error(fn, msg):
    try:
        fn()
    except Exception as e:
        assert msg in str(e), (msg, str(e))
        return
    raise AssertionError(f'no error raised: {msg}')


def _las_file(path, xyz, intensity=None, extra=()):
    """LAS point format 7 with classification, optional intensity and extra (name, array) dimensions."""
    import laspy
    las = laspy.create(file_version='1.4', point_format=7)
    las.header.offsets = xyz.min(0)
    las.header.scales = [0.001, 0.001, 0.001]
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    las.classification = (np.arange(len(xyz)) % 5).astype(np.uint8)
    if intensity is not None:
        las.intensity = intensity
    for nm, v in extra:
        las.add_extra_dim(laspy.ExtraBytesParams(name=nm, type=v.dtype))
        las[nm] = v
    las.write(path)


def test_background_errors():
    import threading
    rng = np.random.default_rng(9)
    xyz, r = _cloud(rng, 30000)
    path = os.path.join(WORK, 'err_in.ply')
    _write_ply(path, [('x', 'double', xyz[:, 0]), ('y', 'double', xyz[:, 1]), ('z', 'double', xyz[:, 2]),
                      ('reflectance', 'float', r.astype(np.float32))])
    out = os.path.join(WORK, 'err_out.ply')
    from tqdm.auto import tqdm
    tqdm(total=0).close()      # starts tqdm's monitor thread once, so it is not counted below
    before = threading.active_count()
    real_slices, real_runs = ps._layer_slots, ps._runs

    class Boom(torch.nn.Module):
        def forward(self, data):
            raise RuntimeError('boom in network')
    try:
        def bad_slices(L, l, sp):
            raise ValueError('boom in slicing')
        ps._layer_slots = bad_slices          # error in the cutting thread
        _expect_error(lambda: _predict(path, out, block=5000), 'boom in slicing')
        ps._layer_slots = real_slices

        def bad_runs(c):
            raise ValueError('boom in batching')
        ps._runs = bad_runs                   # error in the batching thread
        _expect_error(lambda: _predict(path, out, block=5000), 'boom in batching')
        ps._runs = real_runs

        _expect_error(lambda: _predict(path, out, model=Boom(), block=5000), 'boom in network')
    finally:
        ps._layer_slots, ps._runs = real_slices, real_runs
    assert threading.active_count() <= before, 'background threads still running after an error'
    assert not os.path.exists(out + '.part'), 'partial output left behind'


def test_out_of_memory_halving():
    import contextlib
    import io as _io
    rng = np.random.default_rng(11)
    xyz, r = _cloud(rng, 150000)
    path = os.path.join(WORK, 'oom_in.ply')
    _write_ply(path, [('x', 'double', xyz[:, 0]), ('y', 'double', xyz[:, 1]), ('z', 'double', xyz[:, 2]),
                      ('reflectance', 'float', r.astype(np.float32))])
    ref_out = os.path.join(WORK, 'oom_ref.ply')
    _predict(path, ref_out)

    class Big(torch.nn.Module):
        """Stand-in: out of memory for any batch above one slot (CAP points)."""
        raised = 0

        def forward(self, data):
            if data.pos.shape[0] > ps.CAP:
                Big.raised += 1
                raise torch.cuda.OutOfMemoryError('stand-in: batch too big')
            return 10.0 * data.reflectance

    out = os.path.join(WORK, 'oom_out.ply')
    buf = _io.StringIO()
    with contextlib.redirect_stdout(buf):
        _predict(path, out, model=Big(), points_per_batch=32768)
    assert 'out of memory: slots per batch 2 -> 1' in buf.getvalue(), buf.getvalue()
    assert 1 <= Big.raised <= 4, ('halved size must be kept', Big.raised)
    a, _, _ = _read_ply_bin(ref_out)
    b, _, _ = _read_ply_bin(out)
    assert a.tobytes() == b.tobytes(), 'results differ after halving'

    class Never(torch.nn.Module):
        def forward(self, data):
            raise torch.cuda.OutOfMemoryError('stand-in: always out of memory')
    _expect_error(lambda: _predict(path, out, model=Never(), points_per_batch=32768), 'one slot per batch')


def test_las_reflectance():
    rng = np.random.default_rng(7)
    xyz, _ = _cloud(rng, 20000)
    inten = rng.integers(1, 60000, len(xyz)).astype(np.uint16)
    refl = rng.normal(size=len(xyz)).astype(np.float32)
    # the LAS answers must equal those of a PLY that holds the same values as its reflectance column
    def same_as_ply(las_path, col, tag):
        out = os.path.join(WORK, f'las_{tag}_out.ply')
        _predict(las_path, out, block=3000)
        rows, names, types = _read_ply_bin(out)
        assert names[-2:] == ['prediction', 'pwood'] and col in names, names
        ply = os.path.join(WORK, f'las_{tag}_as_ply.ply')
        _write_ply(ply, [('x', 'double', rows['x']), ('y', 'double', rows['y']), ('z', 'double', rows['z']),
                         ('reflectance', 'float', rows[col].astype(np.float32))])
        out2 = os.path.join(WORK, f'las_{tag}_ply_out.ply')
        _predict(ply, out2, block=3000)
        ref, _, _ = _read_ply_bin(out2)
        assert np.array_equal(ref['pwood'], rows['pwood']), ('LAS answers differ from PLY', tag)
        return rows, names

    # standard intensity is the reflectance when there is no refl dimension
    p1 = os.path.join(WORK, 'las_int.las')
    _las_file(p1, xyz, intensity=inten)
    rows, names = same_as_ply(p1, 'intensity', 'int')
    assert 'intensity' in names and 'classification' in names, names
    assert np.array_equal(rows['intensity'], inten.astype(np.float64)), 'intensity values lost'
    # an extra refl dimension is the reflectance, not the intensity
    p2 = os.path.join(WORK, 'las_refl.las')
    _las_file(p2, xyz, intensity=inten, extra=[('reflectance', refl)])
    rows, names = same_as_ply(p2, 'reflectance', 'refl')
    assert 'intensity' in names, names
    assert np.array_equal(rows['reflectance'], refl.astype(np.float64)), 'reflectance values lost'
    alt = os.path.join(WORK, 'las_refl_alt.ply')     # the same points with intensity as reflectance
    _write_ply(alt, [('x', 'double', rows['x']), ('y', 'double', rows['y']), ('z', 'double', rows['z']),
                     ('reflectance', 'float', rows['intensity'].astype(np.float32))])
    alt_out = os.path.join(WORK, 'las_refl_alt_out.ply')
    _predict(alt, alt_out, block=3000)
    alt_rows, _, _ = _read_ply_bin(alt_out)
    assert not np.array_equal(rows['pwood'], alt_rows['pwood']), 'intensity was used instead of reflectance'
    # all-zero intensity counts as no reflectance
    p3 = os.path.join(WORK, 'las_zero.las')
    _las_file(p3, xyz, intensity=np.zeros(len(xyz), np.uint16))
    out3 = os.path.join(WORK, 'las_zero_out.ply')
    _predict(p3, out3, block=3000)
    rows, names, _ = _read_ply_bin(out3)
    assert 'intensity' not in names, names
    assert np.max(np.abs(rows['pwood'] - 0.5)) < 1e-3, 'all-zero intensity must give shape-only answers'


def test_memory_freed():
    rng = np.random.default_rng(12)
    xyz = rng.uniform(0, 6.0, (60000, 3)) * np.array([1.0, 1.0, 0.3])
    r = rng.normal(size=len(xyz)).astype(np.float32)
    path = os.path.join(WORK, 'free_in.ply')
    _write_ply(path, [('x', 'double', xyz[:, 0]), ('y', 'double', xyz[:, 1]), ('z', 'double', xyz[:, 2]),
                      ('reflectance', 'float', r)])
    seen = {'checks': 0}
    real = ps._layer_slots

    def watch(L, l, sp):
        lay = sorted(L)
        i = lay.index(l)
        for m in lay[:max(0, i - 2)]:
            assert L[m]['P'].shape[0] == 0 and L[m]['R'].shape[0] == 0, ('early layer still holds points', m, l)
        if i >= 1:
            assert L[lay[i - 1]]['P'].shape[0] > 0, ('margin layer freed too early', lay[i - 1], l)
        seen['checks'] += 1
        seen['L'] = L
        return real(L, l, sp)

    ps._layer_slots = watch
    try:
        _predict(path, os.path.join(WORK, 'free_out.ply'), block=10000)
    finally:
        ps._layer_slots = real
    assert seen['checks'] >= 4, 'plot must have several layers'
    L = seen['L']
    lay = sorted(L)
    for m in lay[:-1]:
        assert L[m]['P'].shape[0] == 0, ('layer kept after the run', m)
    assert L[lay[-1]]['n'] > 0 and L[lay[-1]]['K'].shape[0] >= L[lay[-1]]['n'], 'keys must stay for the writing'


def test_no_reflectance_message():
    rng = np.random.default_rng(13)
    xyz, r = _cloud(rng, 5000)
    cols = [('x', 'double', xyz[:, 0]), ('y', 'double', xyz[:, 1]), ('z', 'double', xyz[:, 2])]
    out = os.path.join(WORK, 'norefl_out.ply')
    msgs = []
    cases = [(cols, True), (cols + [('reflectance', 'float', np.full(len(xyz), 2.0, np.float32))], True),
             (cols + [('reflectance', 'float', r.astype(np.float32))], False)]
    for c, shape_only in cases:
        path = os.path.join(WORK, 'norefl_in.ply')
        _write_ply(path, c)
        msgs.clear()
        st = ps.predict_plot(path, out, _Stand(), 'cpu', info=msgs.append)
        assert st['refl'] is (not shape_only)
        assert any('shape alone' in m for m in msgs) == shape_only, msgs


TESTS = [test_thinning, test_rank_values, test_cut_cubes, test_predict_values_and_columns,
         test_background_errors, test_out_of_memory_halving, test_las_reflectance, test_memory_freed,
         test_no_reflectance_message, test_real_network]


def test_all():
    for t in TESTS:
        t()


if __name__ == '__main__':
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f'{t.__name__}: OK')
        except Exception:
            failed += 1
            print(f'{t.__name__}: FAIL')
            traceback.print_exc()
    sys.exit(1 if failed else 0)
