"""Tests for the plot-cut training data and the core-point loss path.

Run with pytest, or directly:  python tests/test_plot_dataset.py
Prints each test name with OK or FAIL and exits 1 if any test fails.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import traceback

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

# This torch build has no torch.jit.script, which torch_geometric calls at import time.
# Test-only shim so the modules import; training code is not changed.
if not hasattr(torch.jit, 'script'):
    torch.jit.script = lambda obj, *a, **k: obj

from torch_geometric.data import Data  # noqa: E402

from src.plot_stream import cut_cubes  # noqa: E402
from src.plot_dataset import PlotDataset, CAP  # noqa: E402
from src.dataset import (TrainingDataset, point_budget_collate,  # noqa: E402
                         _downsample_batch_to_point_budget, _parse_group)
from src.augmentation import sparse_wood_augmentation, augmentations  # noqa: E402

SRC_PLY_DIR = '/mnt/user-data/uploads/pointstowood/data/library'
WORK = '/home/claude/p2wtrain'


# ----------------------------------------------------------------- helpers

def write_ply(path, x, y, z, refl, label):
    """Binary PLY with the columns the loader looks for (x, y, z, reflectance, label)."""
    n = len(x)
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {n}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property float reflectance\nproperty float label\nend_header\n")
    rec = np.empty(n, dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                             ('reflectance', '<f4'), ('label', '<f4')])
    rec['x'], rec['y'], rec['z'] = x, y, z
    rec['reflectance'], rec['label'] = refl, label
    with open(path, 'wb') as f:
        f.write(header.encode('ascii'))
        f.write(rec.tobytes())


def make_synthetic_plots(folder, seed=0):
    """Two small labelled plots: a 'ger' and a 'fin' file, about 2.6 x 2.6 x 1.3 m."""
    rng = np.random.default_rng(seed)
    paths = []
    for name in ('ger01', 'fin02'):
        n = 300_000
        x = rng.uniform(0, 2.6, n).astype(np.float32)
        y = rng.uniform(0, 2.6, n).astype(np.float32)
        z = rng.uniform(0, 1.3, n).astype(np.float32)
        refl = rng.uniform(-1, 1, n).astype(np.float32)
        label = (y > 1.3).astype(np.float32)
        path = os.path.join(folder, f'{name}.ply')
        write_ply(path, x, y, z, refl, label)
        paths.append(path)
    return paths


def cut_reference(pl, offset, core, margin):
    return cut_cubes(pl['cell'], offset=tuple(int(v) for v in offset), core=core,
                     margin=margin, capacity=CAP)


def make_plot_dataset(folder, mode):
    paths = make_synthetic_plots(folder)
    return PlotDataset(paths, mode=mode, max_pts=32768, device='cpu', augmentation=True, verbose=False)


class _Payload(TrainingDataset):
    """Training dataset over in-memory [n, 6] payloads, for __getitem__ tests."""

    def __init__(self, payloads, augmentation=True):
        n = len(payloads)
        self.mode = 'train'
        self.max_pts = 0
        self.augmentation = augmentation
        self.reflectance_index = 3
        self.label_index = 4
        self.denoise = False
        self.denoise_k = 16
        self.denoise_std = 1.0
        self.voxel_size = 0.25
        self.pointcutmix = False
        self._num_mix_slots = 0
        self._eligible_leaf = []
        self._eligible_wood = []
        self._shard = None
        self.difficulty_scores = None
        self.edge_fractions = [0.0] * n
        self.group_indices = [0] * n
        self.keys = [f'ger01_voxel_{i}' for i in range(n)]
        self._payloads = payloads

    def _load_by_index(self, index):
        return self._payloads[index].clone(), 2.0


def make_payloads(n_cubes=12, seed=1):
    """Random cubes. Core points get label 1, margin points label 0, so core == (label == 1)."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n_cubes):
        n = int(torch.randint(300, 900, (1,), generator=g))
        pos = torch.rand(n, 3, generator=g) * 1.2
        refl = torch.rand(n, generator=g) * 2 - 1
        core = torch.rand(n, generator=g) < 0.5
        core[0] = True
        label = core.float()
        out.append(torch.cat([pos, refl[:, None], label[:, None], core[:, None].float()], dim=1))
    return out


# ----------------------------------------------------------------- tests

def test_cutting_core_margin_and_home():
    """Cut-level brute force, dataset rows, home cells and group names over several recuts."""
    with tempfile.TemporaryDirectory(dir=WORK if os.path.isdir(WORK) else None) as tmp:
        d_train = make_plot_dataset(tmp, 'train')
        d_test = PlotDataset([os.path.join(tmp, f) for f in ('ger01.ply', 'fin02.ply')],
                             mode='test', max_pts=32768, device='cpu', verbose=False)
        core, margin = d_train.core, d_train.margin

        for _ in range(3):
            d_train.recut()
            offsets = d_train.last_offsets
            assert offsets.min() >= 0 and offsets.max() < core, "offsets must be 0..core-1"
            for pi, pl in enumerate(d_train._plots):
                point, ptr, is_core, box = cut_reference(pl, offsets[pi], core, margin)
                n_plot = len(pl['cell'])
                # Every point is core exactly once.
                core_count = np.bincount(point[is_core], minlength=n_plot)
                assert (core_count == 1).all(), "a point is core in 0 or 2+ cubes"
                for c in range(len(ptr) - 1):
                    sl = slice(ptr[c], ptr[c + 1])
                    assert ptr[c + 1] - ptr[c] <= CAP, "cube over capacity"
                    cells = pl['cell'][point[sl]].astype(np.int64)
                    b = box[c]
                    lo = np.array([b[0], b[2], b[4]])
                    hi = np.array([b[1], b[3], b[5]])
                    brute = np.all((cells >= lo) & (cells < hi), axis=1)
                    assert np.array_equal(brute, is_core[sl]), "core flag differs from box check"

        # Dataset rows against the cutter, using offset 0 (test mode keeps every cube).
        offsets0 = np.zeros((2, 3), dtype=np.int64)
        d_test.recut()
        cube_no = 0
        for pi, pl in enumerate(d_test._plots):
            point, ptr, is_core, box = cut_reference(pl, offsets0[pi], core, margin)
            for c in range(len(ptr) - 1):
                row = d_test._load_by_index(cube_no)[0].numpy()
                idx = point[ptr[c]:ptr[c + 1]]
                assert np.allclose(row[:, :3], pl['xyz'][idx]), "xyz rows differ"
                assert np.array_equal(row[:, 3], pl['refl'][idx]), "reflectance rows differ"
                assert np.array_equal(row[:, 4], pl['label'][idx]), "label rows differ"
                assert np.array_equal(row[:, 5] > 0.5, is_core[ptr[c]:ptr[c + 1]]), "core rows differ"
                # Home: a valid id whose 1 m cell holds core points of this cube.
                h = int(d_test.home[cube_no])
                assert 0 <= h < d_test.n_home, "home index out of range"
                core_idx = idx[is_core[ptr[c]:ptr[c + 1]]]
                core_cells = pl['cell'][core_idx].astype(np.int64) // core
                home_cells = d_test._plots[pi]['home_cells']
                off = d_test._plots[pi]['home_offset']
                assert h >= off and h < off + len(home_cells), "home belongs to another plot"
                assert np.any(np.all(home_cells[h - off] == core_cells, axis=1)), \
                    "home cell holds no core point of this cube"
                cube_no += 1
        assert cube_no == len(d_test.keys)

        # Groups and keys.
        assert d_test.keys[0].startswith('ger01_voxel_')
        assert d_test.group_list == ['fin', 'ger'], d_test.group_list
        assert [_parse_group(k) for k in d_test.keys[:1]] == ['ger']
        assert len(d_test.home_prior) == d_test.n_home


def test_core_survives_getitem_collate_and_subsampling():
    """core == (label == 1) after augmentation, sparse-wood drops, collate and subsampling."""
    payloads = make_payloads()
    ds = _Payload(payloads, augmentation=True)
    torch.manual_seed(3)
    samples = []
    for rep in range(40):
        for i in range(len(ds)):
            out = ds[i]
            assert out.core.dtype == torch.bool
            assert torch.equal(out.core, out.y >= 0.5), "core lost or moved by augmentation"
            if rep < 2:
                samples.append(out)

    # Sparse wood, forced: call it directly with a fixed drop range.
    for i in range(60):
        pos, refl, label, core = payloads[i % len(payloads)][:, :3], payloads[i % len(payloads)][:, 3], \
            payloads[i % len(payloads)][:, 4], payloads[i % len(payloads)][:, 5] > 0.5
        p2, r2, l2, c2 = sparse_wood_augmentation(pos, refl, label, drop_range=(0.6, 0.75), core=core)
        assert torch.equal(c2, l2 >= 0.5) and len(c2) == len(p2), "sparse wood broke core"

    # Full augmentation on mixed samples with core passed in.
    for i in range(80):
        pl = payloads[i % len(payloads)]
        core = pl[:, 5] > 0.5
        edge = torch.ones(len(pl))
        p2, r2, l2, c2 = augmentations(pl[:, :3], pl[:, 3], pl[:, 4], 'train', edge_scores=edge, core=core)
        assert torch.equal(c2, l2 >= 0.5)

    # Collate and subsampling with a small budget so both paths cut points.
    batch = point_budget_collate(samples[:8], target_points_per_batch=400)
    assert batch.pos.size(0) <= 400
    assert torch.equal(batch.core, batch.y >= 0.5), "collate lost core"
    small = _downsample_batch_to_point_budget(batch.clone(), 150)
    assert small.pos.size(0) == 150 and torch.equal(small.core, small.y >= 0.5), "subsample lost core"


def test_loss_ignores_margin_points():
    """Changing logits or labels of margin points changes no loss value and gives them zero gradient."""
    from src.trainer import _core_mask, _select_core
    from src.loss import FocalLoss, ReflectanceFPPenalty, SupConLoss

    g = torch.Generator().manual_seed(7)
    n = 240
    core = torch.rand(n, generator=g) > 0.35
    labels = (torch.rand(n, generator=g) > 0.5).float()
    edge = torch.rand(n, generator=g)
    refl = torch.rand(n, generator=g) * 2 - 1
    feats0 = torch.nn.functional.normalize(torch.randn(n, 16, generator=g), dim=1)
    logits0 = torch.randn(n, generator=g)
    batch = Data(core=core)
    mask = _core_mask(batch)

    focal = FocalLoss(gamma_max=2.0, label_smoothing=0.05, boundary_max=0.0)
    focal.set_epoch(5, 10)
    refl_fp = ReflectanceFPPenalty(weight=0.4)
    refl_fp.set_epoch(5, 10)
    supcon = SupConLoss(n_anchors=64, weight=0.1)
    supcon.set_epoch(5, 10)

    def total(logits, labs, feats):
        out_c, y_c, e_c, r_c = _select_core(mask, logits, labs, edge, refl)
        f_c = _select_core(mask, feats)[0]
        torch.manual_seed(11)  # SupCon samples anchors; keep it the same for both calls
        return (focal(out_c, y_c, edge_scores=e_c)
                + refl_fp(out_c, y_c, r_c)
                + supcon(f_c, (y_c >= 0.5), edge_scores=e_c))

    base = total(logits0.clone().requires_grad_(), labels, feats0)

    logits_changed = logits0.clone()
    logits_changed[~core] += 7.0
    labels_changed = labels.clone()
    labels_changed[~core] = 1.0 - labels_changed[~core]
    feats_changed = feats0.clone()
    feats_changed[~core] = torch.nn.functional.normalize(torch.randn(int((~core).sum()), 16), dim=1)
    changed = total(logits_changed, labels_changed, feats_changed)
    assert torch.allclose(base, changed, atol=1e-6), f"margin points changed the loss: {base} vs {changed}"

    lg = logits0.clone().requires_grad_()
    ft = feats0.clone().requires_grad_()
    total(lg, labels, ft).backward()
    assert lg.grad is not None and torch.all(lg.grad[~core] == 0), "margin logits got gradient"
    assert torch.any(lg.grad[core] != 0), "core logits got no gradient"
    assert torch.all(ft.grad[~core] == 0), "margin features got gradient"


def test_short_training_run_on_cpu():
    """Real train.py run in a temporary folder: 2 epochs, 3 steps each, eval file written."""
    try:
        import torch_scatter  # noqa: F401
    except ImportError:
        print("    skipped: torch_scatter is not installed in this environment")
        return
    src_ply = os.path.join(SRC_PLY_DIR, 'ger07.ply')
    if not os.path.isfile(src_ply):
        print(f"    skipped: {src_ply} not found")
        return

    from src.io import load_file

    os.makedirs(WORK, exist_ok=True)
    run = tempfile.mkdtemp(dir=WORK, prefix='run_')
    try:
        # Copy only what train.py needs, so checkpoints and models stay out of the repo.
        shutil.copy(os.path.join(REPO, 'train.py'), run)
        shutil.copytree(os.path.join(REPO, 'src'), os.path.join(run, 'src'),
                        ignore=shutil.ignore_patterns('__pycache__'))
        for sub in ('model', 'data/train', 'data/test', 'data/eval'):
            os.makedirs(os.path.join(run, sub), exist_ok=True)

        pts, _ = load_file(filename=src_ply, additional_headers=True, verbose=False)
        pts = pts.reset_index(drop=True)
        x0, y0 = float(pts['x'].min()), float(pts['y'].min())

        def piece(x_off, y_off, size=2.0):
            sel = pts[(pts['x'] >= x0 + x_off) & (pts['x'] < x0 + x_off + size)
                      & (pts['y'] >= y0 + y_off) & (pts['y'] < y0 + y_off + size)]
            cols = {c: sel[c].to_numpy(np.float32) for c in ('x', 'y', 'z')}
            refl = sel['reflectance'].to_numpy(np.float32)
            lab = sel['label'].to_numpy(np.float32)
            return cols['x'], cols['y'], cols['z'], refl, lab

        # Two 2 m pieces with both wood and leaf (PointCutMix needs both), and enough points.
        good = []
        for xo in (0.0, 2.0, 4.0, 6.0):
            for yo in (0.0, 2.0, 4.0, 6.0):
                lab = piece(xo, yo)[4]
                if len(lab) >= 20000 and 0.02 < lab.mean() < 0.95:
                    good.append((xo, yo))
        if len(good) < 3:
            print("    skipped: not enough mixed 2 m pieces in ger07.ply")
            return
        (ax, ay), (bx, by), (cx, cy) = good[0], good[1], good[-1]
        write_ply(os.path.join(run, 'data/train/ger07a.ply'), *piece(ax, ay))
        write_ply(os.path.join(run, 'data/train/fin98.ply'), *piece(bx, by))
        write_ply(os.path.join(run, 'data/test/ger08.ply'), *piece(cx, cy))
        write_ply(os.path.join(run, 'data/eval/ger08.ply'), *piece(cx, cy))

        # Run train.py through a small wrapper that applies the same torch.jit.script shim.
        wrapper = (
            "import sys, runpy, torch\n"
            "if not hasattr(torch.jit, 'script'):\n"
            "    torch.jit.script = lambda obj, *a, **k: obj\n"
            "sys.argv = ['train.py', '--region', 'global', '--model', 'tiny.pth', "
            "'--num-epochs', '2', '--epoch-steps', '3', '--eval-every', '2']\n"
            f"runpy.run_path({os.path.join(run, 'train.py')!r}, run_name='__main__')\n"
        )
        proc = subprocess.run([sys.executable, '-c', wrapper], cwd=run,
                              capture_output=True, text=True, timeout=1500)
        out = proc.stdout + proc.stderr
        assert proc.returncode == 0, f"train.py failed:\n{out[-3000:]}"
        recut_lines = [ln for ln in proc.stdout.splitlines() if ln.startswith('Recut (train)')]
        assert len(recut_lines) >= 2, "expected one recut line per epoch"
        print("    " + "\n    ".join(recut_lines))
        assert os.path.isfile(os.path.join(run, 'model', 'tiny.pth')), "model not saved"
        eval_ply = os.path.join(run, 'data/eval/visualisations/ger08_eval.ply')
        assert os.path.isfile(eval_ply), "eval file not written:\n" + "\n".join(proc.stdout.splitlines()[-25:])
        assert not os.path.exists(os.path.join(run, 'data/train/voxels_global')), "voxels were written"
    finally:
        shutil.rmtree(run, ignore_errors=True)


def test_val_no_reflectance_zeroes_reflectance_without_augmentation():
    """Mode 'val_no_reflectance' zeroes reflectance even with the augmentation switch off."""
    payloads = make_payloads(n_cubes=3)
    ds = _Payload(payloads, augmentation=False)
    ds.mode = 'val_no_reflectance'
    for i in range(len(ds)):
        out = ds[i]
        assert torch.all(out.reflectance == 0), "reflectance not zeroed"
    ds.mode = 'val_with_reflectance'
    for i in range(len(ds)):
        out = ds[i]
        ref = payloads[i][:, 3]
        assert torch.allclose(out.reflectance, ref), "reflectance changed in val_with_reflectance"


def test_spacing_and_cut_constants():
    """Cut sizes come from plot_stream's CORE and MARGIN; the 25 cm voxel follows the spacing."""
    from src.plot_stream import CORE, MARGIN
    from src.plot_dataset import _mixed_voxel_flags
    from src.dataset import create_test_loader
    from types import SimpleNamespace

    cube = np.zeros(2, dtype=np.int64)
    lab = np.array([0.0, 1.0], dtype=np.float32)
    # 2 cm: cells 0 and 12 are 24 cm apart, one 25 cm voxel -> both flagged mixed.
    assert _mixed_voxel_flags(np.array([[0, 0, 0], [12, 0, 0]]), lab, cube, 0.02).all()
    # 2 cm: cells 0 and 13 are 26 cm apart -> separate voxels, nothing mixed.
    assert not _mixed_voxel_flags(np.array([[0, 0, 0], [13, 0, 0]]), lab, cube, 0.02).any()
    # 4 cm: cells 0 and 7 are 28 cm apart -> separate voxels.
    assert not _mixed_voxel_flags(np.array([[0, 0, 0], [7, 0, 0]]), lab, cube, 0.04).any()
    # 4 cm: cells 0 and 6 are 24 cm apart -> same voxel.
    assert _mixed_voxel_flags(np.array([[0, 0, 0], [6, 0, 0]]), lab, cube, 0.04).all()

    with tempfile.TemporaryDirectory(dir=WORK if os.path.isdir(WORK) else None) as tmp:
        paths = make_synthetic_plots(tmp)
        d = PlotDataset(paths, mode='train', max_pts=32768, device='cpu', verbose=False, spacing=0.02)
        assert d.core == CORE and d.margin == MARGIN, "dataset must cut with plot_stream's CORE/MARGIN"
        args = SimpleNamespace(test_files=paths, max_pts=32768, augmentation=True, spacing=0.04,
                               denoise=False, max_points_per_batch=32768, min_points_per_batch=16000,
                               balance_mode='downsampling', packing_mode='balanced_bfd', batch_size=4)
        _, dt = create_test_loader(args, 'cpu')
        assert dt.spacing == 0.04 and dt.grid_size == 4.0, "test dataset ignored --spacing"


TESTS = [
    ('val_no_reflectance zeroes reflectance without augmentation', test_val_no_reflectance_zeroes_reflectance_without_augmentation),
    ('spacing follows args; CORE/MARGIN constants; 25 cm voxel', test_spacing_and_cut_constants),
    ('cutting: core once, box check, rows, homes, groups', test_cutting_core_margin_and_home),
    ('core survives getitem, collate and subsampling', test_core_survives_getitem_collate_and_subsampling),
    ('loss ignores margin points', test_loss_ignores_margin_points),
    ('short CPU training run (train.py, 2 epochs)', test_short_training_run_on_cpu),
]


def test_all():  # pytest entry points
    for _, fn in TESTS:
        fn()


if __name__ == '__main__':
    failed = 0
    for name, fn in TESTS:
        try:
            fn()
            print(f"{name}: OK")
        except Exception:
            failed += 1
            print(f"{name}: FAIL")
            traceback.print_exc()
    sys.exit(1 if failed else 0)
