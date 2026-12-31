"""Training checks with a small stand-in network: augmentation, sampler, batches, schedule,
accumulation, skipped batches, validation inputs, atomic saves, resume and eval outputs."""
import glob
import math
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch_scatter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.augment import augment_cube, mix_cubes
from src.data import Plots, Cubes, Sampler, iter_batches
from src.io import load_file, save_file
from src.model import PointsToWood, load_model
from src.trainer import Config, Trainer, schedule

WORK = tempfile.mkdtemp(prefix='p2w_training_')


def small_tree(name, seed):
    """A 3 m stem with branches inside a cloud of leaves, wood brighter than leaf, saved as a PLY."""
    rng = np.random.default_rng(seed)
    height = rng.uniform(0, 3, 30000)
    turn = rng.uniform(0, 2 * np.pi, 30000)
    parts = [np.column_stack([0.12 * np.cos(turn), 0.12 * np.sin(turn), height])]
    for _ in range(25):
        way = rng.normal(size=3)
        way[2] = abs(way[2]) * 0.5
        way /= np.linalg.norm(way)
        along = rng.uniform(0, 1.2, 800)[:, None]
        parts.append([0, 0, rng.uniform(1, 2.8)] + along * way + rng.normal(0, 0.006, (800, 3)))
    wood = np.concatenate(parts)
    leaf = rng.normal([0, 0, 2.2], [0.6, 0.6, 0.5], (50000, 3))
    xyz = np.concatenate([wood, leaf])
    label = np.r_[np.ones(len(wood)), np.zeros(len(leaf))]
    table = pd.DataFrame(xyz, columns=['x', 'y', 'z'])
    table['reflectance'] = rng.normal(-8 + 3 * label, 2)
    table['label'] = label
    path = os.path.join(WORK, name)
    save_file(path, table)
    return path


BOX_TRAIN = small_tree('train_tree.ply', 7)
BOX_TEST = small_tree('test_tree.ply', 8)


class StandIn(nn.Module):
    """Stand-in with the interface of PointsToWood: logits [N]; in training it sets self.contrast."""

    def __init__(self, width=16):
        super().__init__()
        self.body = nn.Linear(4, width)
        self.head = nn.Linear(width, 1)
        self.proj = nn.Sequential(nn.Linear(width, 32), nn.LayerNorm(32), nn.LeakyReLU(), nn.Linear(32, 32))
        self.layer_scale = nn.Parameter(torch.full((width,), 0.1))
        self.contrast = None
        self.poison = 0            # training forward calls that return NaN
        self.last_refl_absmax = None

    def forward(self, b):
        x = torch.cat([b.pos, b.reflectance[:, None]], 1)
        if not self.training:
            self.last_refl_absmax = float(b.reflectance.abs().max()) if len(b.reflectance) else 0.0
        h = torch.nn.functional.leaky_relu(self.body(x)) * self.layer_scale
        logits = self.head(h).squeeze(-1)
        if self.training:
            if self.poison > 0:
                self.poison -= 1
                logits = logits * float('nan')
            self.contrast = self._contrast(b, h)
        else:
            self.contrast = None
        return logits

    def parameter_groups(self, weight_decay):
        named = list(self.named_parameters())
        return [{'params': [p for _, p in named if p.ndim >= 2], 'weight_decay': weight_decay},
                {'params': [p for _, p in named if p.ndim < 2], 'weight_decay': 0.0}]

    def _contrast(self, b, h):
        """Three levels: points (5 cm neighbours), 3.2 cm and 5.2 cm voxels (8 neighbours)."""
        pos = b.pos.detach().cpu().numpy()
        batch = b.batch.cpu().numpy()
        levels = []
        for size in (None, 0.032, 0.052):
            if size is None:
                cen, inv, feats, wood = pos, None, h, b.y
            else:
                key = np.column_stack([batch, np.floor(pos / size).astype(np.int64)])
                _, inv_np = np.unique(key, axis=0, return_inverse=True)
                inv = torch.as_tensor(inv_np.reshape(-1), dtype=torch.long)
                n_cell = int(inv.max()) + 1
                feats = torch_scatter.scatter_mean(h, inv, dim=0, dim_size=n_cell)
                wood = torch_scatter.scatter_mean(b.y, inv, dim=0, dim_size=n_cell)
                cen = np.zeros((n_cell, 3))
                np.add.at(cen, inv_np.reshape(-1), pos)
                cen = cen / np.bincount(inv_np.reshape(-1), minlength=n_cell)[:, None]
                cen = cen.astype(np.float64)
            node_batch = batch if inv is None else np.zeros(len(feats), np.int64)
            if inv is not None:
                first = np.zeros(len(feats), np.int64)
                np.maximum.at(first, inv.numpy(), batch)  # cube of each cell
                node_batch = first
            pts = np.asarray(cen, np.float64).copy()
            pts[:, 0] += node_batch * 1000.0  # cubes never neighbour each other
            from scipy.spatial import cKDTree
            tree = cKDTree(pts)
            if size is None:
                d, idx = tree.query(pts, k=17, distance_upper_bound=0.05)
            else:
                d, idx = tree.query(pts, k=9)
            centre = np.repeat(np.arange(len(pts)), idx.shape[1])
            nbr = idx.reshape(-1)
            ok = (nbr < len(pts)) & (nbr != centre)
            edges = torch.as_tensor(np.stack([nbr[ok], centre[ok]]), dtype=torch.long)  # (neighbour, centre)
            z = torch.nn.functional.normalize(self.proj(feats), dim=1)
            levels.append((z, edges, wood))
        return levels


def _seeded_standin():
    torch.manual_seed(0)  # the same initial weights for every run compared
    return StandIn()


def _config(root, name, **kw):
    base = dict(name=name, root=root, epochs=2, points=4000, accumulate=3, lr=1e-3, width=16, wandb=False)
    base.update(kw)
    return Config(**base)


def _make_root(path, eval_too=False):
    for split, src in (('train', BOX_TRAIN), ('test', BOX_TEST)):
        os.makedirs(os.path.join(path, 'data', split), exist_ok=True)
        shutil.copy(src, os.path.join(path, 'data', split, os.path.basename(src)))
    os.makedirs(os.path.join(path, 'data', 'eval'), exist_ok=True)
    if eval_too:
        shutil.copy(BOX_TEST, os.path.join(path, 'data', 'eval', os.path.basename(BOX_TEST)))
    return str(path)


def _cubes(root, split='train', seed=0, capacity=32768):
    paths = sorted(glob.glob(os.path.join(root, 'data', split, '*.ply')))
    plots = Plots(paths, labelled=True)
    rng = np.random.default_rng(seed)
    return plots, Cubes(plots, rng.integers(0, 100, size=(len(plots), 3)), capacity)


# ---------------------------------------------------------------- augmentation

def test_constant_reflectance_stays_constant():
    g = torch.Generator().manual_seed(0)
    pos = torch.randn(300, 3, generator=g) * 0.3
    refl = torch.full((300,), 0.37)
    y = (torch.rand(300, generator=g) < 0.3).float()
    core = torch.ones(300, dtype=torch.bool)
    for seed in range(30):
        torch.manual_seed(seed)
        _, r, _, _ = augment_cube(pos, refl, y, core)
        assert float(r.max() - r.min()) < 1e-6


def test_reflectance_augmentation_ignores_labels():
    g = torch.Generator().manual_seed(1)
    pos = torch.randn(400, 3, generator=g) * 0.3
    refl = torch.rand(400, generator=g) * 2 - 1
    core = torch.ones(400, dtype=torch.bool)
    for seed in range(10):
        torch.manual_seed(seed)
        _, r_leaf, _, _ = augment_cube(pos, refl, torch.zeros(400), core)   # no wood: no sparse draw
        torch.manual_seed(seed)
        _, r_wood, _, _ = augment_cube(pos, refl, torch.ones(400), core)    # all wood: no sparse draw
        assert torch.equal(r_leaf, r_wood)


def test_mix_removes_leaf_points_in_wood_voxels_and_respects_limit():
    g = torch.Generator().manual_seed(2)
    leaf_pos = torch.rand(2000, 3, generator=g) - 0.5
    wood_pos = torch.rand(200, 3, generator=g) - 0.5
    leaf = (leaf_pos, torch.rand(2000, generator=g), torch.zeros(2000), torch.ones(2000, dtype=torch.bool))
    wood = (wood_pos, torch.rand(200, generator=g), torch.ones(200), torch.ones(200, dtype=torch.bool))
    out = mix_cubes(leaf, wood, limit=10 ** 6)
    assert out is not None
    pos, _, y, core = out
    assert len(pos) == len(y) == len(core)
    assert int(y.sum()) == 200
    assert len(pos) < 2200          # some leaf points were carved away
    big = (torch.rand(2000, 3, generator=g), torch.rand(2000, generator=g),
           torch.zeros(2000), torch.ones(2000, dtype=torch.bool))
    assert mix_cubes(big, wood, limit=2100) is None
    assert mix_cubes(big, wood, limit=2200) is not None


# ---------------------------------------------------------------- data

def test_core_points_lie_inside_the_cube_centre_frame(tmp_path):
    root = _make_root(tmp_path / 'a')
    _, cubes = _cubes(root)
    core = cubes.core.numpy()
    pos = cubes.pos.numpy()
    assert core.any()
    assert np.abs(pos[core]).max() <= 1.0 + 1e-4  # 2 m cubes: core within 1 m of the centre


def test_eval_batches_keep_every_point_once(tmp_path):
    root = _make_root(tmp_path / 'b')
    _, cubes = _cubes(root, 'train')
    total = 0
    for b in iter_batches(cubes, np.arange(len(cubes)), 40000, train=False):
        assert len(b.pos) <= 40000
        total += len(b.pos)
    assert total == int(cubes.starts[-1])


def test_sampler_follows_loss_weights_and_clips_them():
    class Fake:
        def __init__(self, home):
            self.home = np.asarray(home)

        def __len__(self):
            return len(self.home)

    cubes = Fake([0] * 1000 + [1] * 1000 + [2] * 1000)
    sampler = Sampler(3, draws=60000)
    sampler.memory = torch.tensor([10.0, 1.0, float('nan')], dtype=torch.float64)  # cell 0 very hard
    rng = np.random.default_rng(0)
    draws = sampler.draw(cubes, uniform=False, rng=rng)
    counts = np.bincount(cubes.home[draws], minlength=3) / 1000.0
    # mean of seen cells 5.5: weights clip(10/5.5, 1/3, 3)=1.82, clip(1/5.5)=0.333..., unseen 1
    w = np.array([1.82, 1 / 5.5 if (1 / 5.5) > 1 / 3 else 1 / 3, 1.0])
    expect = w / w.sum()
    got = counts / counts.sum()
    assert np.allclose(got, expect, atol=0.02), (got, expect)
    uniform = sampler.draw(cubes, uniform=True, rng=rng)
    counts_u = np.bincount(cubes.home[uniform], minlength=3) / 60000.0
    assert np.allclose(counts_u, [1 / 3] * 3, atol=0.02)


def test_schedule_runs_up_then_down_like_onecycle():
    lr = 1e-3
    assert abs(schedule(0.0, lr)[0] - lr / 25) < 1e-12
    assert abs(schedule(0.1, lr)[0] - lr) < 1e-12
    assert abs(schedule(1.0, lr)[0] - lr / 25 / 1e4) < 1e-15
    assert abs(schedule(0.1, lr)[1] - 0.85) < 1e-12 and abs(schedule(1.0, lr)[1] - 0.95) < 1e-12
    lrs = [schedule(p, lr)[0] for p in np.linspace(0, 1, 201)]
    assert all(b >= a for a, b in zip(lrs[:20], lrs[1:21]))  # rising over the warm-up
    assert all(b <= a for a, b in zip(lrs[20:], lrs[21:]))   # falling after it


def test_sampler_memory_update_is_a_running_mean():
    sampler = Sampler(2, draws=1)
    sampler.update(torch.tensor([2.0, 0.0], dtype=torch.float64), torch.tensor([2.0, 0.0], dtype=torch.float64))
    assert float(sampler.memory[0]) == 1.0 and math.isnan(float(sampler.memory[1]))
    sampler.update(torch.tensor([4.0, 0.0], dtype=torch.float64), torch.tensor([1.0, 0.0], dtype=torch.float64))
    assert abs(float(sampler.memory[0]) - (0.9 * 1.0 + 0.1 * 4.0)) < 1e-12


# ---------------------------------------------------------------- trainer

def test_schedule_steps_and_accumulation(tmp_path):
    root = _make_root(tmp_path / 'c')
    t = Trainer(_config(root, 'sched', epochs=2), StandIn())
    t.fit(stop_epoch=1)
    rows = open(os.path.join(root, 'results', 'sched', 'history.csv')).read().splitlines()
    batches = int(rows[1].split(',')[6])
    assert t.steps == math.ceil(batches / 3)
    assert t.epoch == 1
    assert float(t.sampler.memory[torch.isfinite(t.sampler.memory)].sum()) > 0


def test_non_finite_batches_are_skipped_and_counted(tmp_path):
    root = _make_root(tmp_path / 'd')
    model = StandIn()
    model.poison = 2
    t = Trainer(_config(root, 'skip', epochs=2, accumulate=1), model)
    t.fit(stop_epoch=1)
    assert t.skipped == 2
    assert torch.isfinite(torch.cat([p.detach().flatten() for p in t.model.parameters()])).all()
    assert torch.isfinite(torch.cat([p.detach().flatten() for p in t.average.parameters()])).all()


def test_more_than_twenty_bad_batches_in_a_row_stop_the_run(tmp_path):
    root = _make_root(tmp_path / 'e')
    model = StandIn()
    model.poison = 10 ** 6
    t = Trainer(_config(root, 'bad', epochs=2, accumulate=1), model)
    try:
        t.fit(stop_epoch=1)
    except RuntimeError as err:
        assert 'non-finite' in str(err)
    else:
        raise AssertionError("no error")


def test_validation_without_reflectance_uses_zero(tmp_path):
    root = _make_root(tmp_path / 'f')
    t = Trainer(_config(root, 'val'), StandIn())
    val = t.validate()
    assert t.average.last_refl_absmax == 0.0   # the last pass of validate() is the one without reflectance
    assert len(val['refl']['iou']) == len(val['plots']) == 1


def test_resume_gives_the_same_state_as_a_straight_run(tmp_path):
    root = _make_root(tmp_path / 'g')
    straight = Trainer(_config(root, 'straight', epochs=2), _seeded_standin())
    straight.fit()
    part = Trainer(_config(root, 'split', epochs=2), _seeded_standin())
    part.fit(stop_epoch=1)
    resumed = Trainer(_config(root, 'split', epochs=2), _seeded_standin(), resume=True)
    resumed.fit()
    a, b = straight._state(), resumed._state()
    assert a.keys() == b.keys()
    for key in ('model', 'live'):
        assert {k: v.shape for k, v in a[key].items()} == {k: v.shape for k, v in b[key].items()}
    assert a['epoch'] == b['epoch'] == 2
    assert a['steps'] == b['steps'] and a['draws'] == b['draws']
    assert straight.current_lr == resumed.current_lr
    assert straight.optimizer.param_groups[0]['lr'] == resumed.optimizer.param_groups[0]['lr']
    assert torch.allclose(a['memory'], b['memory'], atol=1e-6, equal_nan=True)  # nan: cells not drawn yet
    assert abs(a['best'] - b['best']) < 1e-9
    assert not glob.glob(os.path.join(root, 'model', '*.tmp'))


def test_eval_plots_are_predicted_at_the_last_epoch(tmp_path):
    root = _make_root(tmp_path / 'h', eval_too=True)
    t = Trainer(_config(root, 'evalrun', epochs=1), StandIn())
    t.fit()
    out = os.path.join(root, 'results', 'evalrun', 'test_tree-ptw.ply')
    assert os.path.getsize(out) > 0
    ckpt = torch.load(os.path.join(root, 'model', 'evalrun.pth'), weights_only=False)
    assert set(ckpt) == {'model', 'width'}


def test_real_network_trains_saves_and_predicts(tmp_path):
    """One epoch of the real network at its smallest width, then its own file loaded and used."""
    root = _make_root(tmp_path / 'i', eval_too=True)
    torch.manual_seed(0)
    trainer = Trainer(_config(root, 'real', epochs=1, points=16384, width=32), PointsToWood(32))
    before = [p.detach().clone() for p in trainer.model.parameters()]
    trainer.fit()
    moved = sum(bool((p != q).any()) for p, q in zip(trainer.model.parameters(), before))
    assert trainer.skipped == 0 and moved == len(before), f'only {moved} of {len(before)} weight sets learn'
    model = load_model(os.path.join(root, 'model', 'real.pth'), torch.device('cpu'))
    assert not model.training
    table = load_file(os.path.join(root, 'results', 'real', 'test_tree-ptw.ply'))
    assert len(table) == len(load_file(BOX_TEST)) and table['pwood'].between(0, 1).all()
