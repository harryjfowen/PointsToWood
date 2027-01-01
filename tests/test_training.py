"""Training checks with a small stand-in network: augmentation, sites and the sampler, batches, cubes,
schedule, accumulation, skipped batches, validation inputs, atomic saves, resume and eval outputs."""
import glob
import math
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import torch_scatter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import data as data_module
from src import trainer as trainer_module
from src.augment import augment_cube, mix_cubes
from src.data import CACHE_EXT, Plots, Cubes, Sampler, iter_batches, near_miss, _home_cells
from src.io import load_file, save_file
from src.model import PointsToWood, load_model
from src.stream import cut_cubes, SPACING
from src.trainer import Config, Trainer, auto_batch, auto_training_batch, schedule, _plot_files, _plots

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
BOX_VAL = small_tree('val_tree.ply', 8)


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
                inv = torch.as_tensor(inv_np.reshape(-1), dtype=torch.long, device=h.device)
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
                np.maximum.at(first, inv_np.reshape(-1), batch)  # cube of each cell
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
            edges = torch.as_tensor(np.stack([nbr[ok], centre[ok]]), dtype=torch.long, device=h.device)  # (neighbour, centre)
            z = torch.nn.functional.normalize(self.proj(feats), dim=1)
            levels.append((z, edges, wood))
        return levels


def _seeded_standin():
    torch.manual_seed(0)  # the same initial weights for every run compared
    return StandIn()


def _config(root, name, **kw):
    base = dict(name=name, root=root, epochs=2, cubes=8, points=4000, accumulate=3, lr=1e-3, width=16,
                wandb=False)
    base.update(kw)
    return Config(**base)


def _make_root(path, eval_too=False):
    for split, src in (('train', BOX_TRAIN), ('val', BOX_VAL)):
        os.makedirs(os.path.join(path, 'data', split), exist_ok=True)
        shutil.copy(src, os.path.join(path, 'data', split, os.path.basename(src)))
    os.makedirs(os.path.join(path, 'data', 'eval'), exist_ok=True)
    if eval_too:
        shutil.copy(BOX_VAL, os.path.join(path, 'data', 'eval', os.path.basename(BOX_VAL)))
    return str(path)


def _cubes(root, split='train', seed=0, capacity=32768):
    found = _plot_files(root, split)
    plots = Plots([p for p, _ in found], labelled=True, sites=[s for _, s in found])
    rng = np.random.default_rng(seed)
    return plots, Cubes(plots, rng.integers(0, 100, size=(len(plots), 3)), capacity)


def _all_cube_tensors(cubes):
    parts = [cubes.cube(i) for i in range(len(cubes))]
    return [torch.cat([p[k] for p in parts]) for k in range(4)]


# ---------------------------------------------------------------- augmentation

def test_constant_reflectance_stays_constant():
    g = torch.Generator().manual_seed(0)
    pos = torch.randn(300, 3, generator=g) * 0.3
    refl = torch.full((300,), 0.37)
    y = (torch.rand(300, generator=g) < 0.3).float()
    core = torch.ones(300, dtype=torch.bool)
    for seed in range(30):
        torch.manual_seed(seed)
        _, r, _, _, _ = augment_cube(pos, refl, y, core)
        assert float(r.max() - r.min()) < 1e-6


def test_reflectance_augmentation_ignores_labels():
    g = torch.Generator().manual_seed(1)
    pos = torch.randn(400, 3, generator=g) * 0.3
    refl = torch.rand(400, generator=g) * 2 - 1
    core = torch.ones(400, dtype=torch.bool)
    for seed in range(10):
        torch.manual_seed(seed)
        _, r_leaf, _, _, _ = augment_cube(pos, refl, torch.zeros(400), core)   # no wood: no sparse draw
        torch.manual_seed(seed)
        _, r_wood, _, _, _ = augment_cube(pos, refl, torch.ones(400), core)    # all wood: no sparse draw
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
    pos, _, _, core = _all_cube_tensors(cubes)
    core = core.numpy()
    assert core.any()
    assert np.abs(pos.numpy()[core]).max() <= 1.0 + 1e-4  # 2 m cubes: core within 1 m of the centre


def test_eval_batches_keep_every_point_once(tmp_path):
    root = _make_root(tmp_path / 'b')
    _, cubes = _cubes(root, 'train')
    total = 0
    for b in iter_batches(cubes, np.arange(len(cubes)), 40000, train=False):
        assert len(b.pos) <= 40000
        total += len(b.pos)
    assert total == int(cubes.sizes.sum())


def test_cube_matches_a_direct_cut(tmp_path):
    """cube(i) rebuilt from a fresh cut of the plot: same points, reflectance, labels, core flags, centre."""
    root = _make_root(tmp_path / 'direct')
    plots, cubes = _cubes(root, 'train', seed=3, capacity=4000)
    offset = np.random.default_rng(3).integers(0, 100, size=(len(plots), 3))[0]
    plot = plots.plots[0]
    point, ptr, is_core, box = cut_cubes(plot.cell, offset=tuple(int(v) for v in offset), capacity=4000)
    expected = []
    for j in range(len(ptr) - 1):
        s, e = ptr[j], ptr[j + 1]
        if is_core[s:e].any():
            centre = (box[j, 0::2] + box[j, 1::2]) / 2.0 * SPACING
            idx = point[s:e]
            expected.append((plot.xyz[idx] - centre, plot.refl[idx], plot.label[idx], is_core[s:e]))
    mine = np.flatnonzero(cubes.plot_index == 0)
    assert len(mine) == len(expected) > 0
    for i, (pos, refl, y, core) in zip(mine, expected):
        got = cubes.cube(i)
        assert np.array_equal(got[0].numpy(), pos.astype(np.float32))
        assert np.array_equal(got[1].numpy(), refl.astype(np.float32))
        assert np.array_equal(got[2].numpy(), y.astype(np.float32))
        assert np.array_equal(got[3].numpy(), core)
        assert int(cubes.sizes[i]) == len(pos)
    assert cubes.cuts[0].point.dtype == np.int32 and plot.home_inv.dtype == np.int32


def _fake_plots(home_site, n_sites):
    return SimpleNamespace(home_site=np.asarray(home_site, np.int32), n_home=len(home_site),
                           site_names=[str(i) for i in range(n_sites)])


class FakeCubes:
    """Cubes with only the fields the sampler and the batches read; `tensors` gives cube(i)."""

    def __init__(self, home, site, share=None, tensors=None):
        self.home = np.asarray(home, np.int64)
        self.site = np.asarray(site, np.int32)
        self.share = np.zeros(len(self.home)) if share is None else np.asarray(share, float)
        self.capacity = 10 ** 6
        self.plots = SimpleNamespace(site_names=[f'site{s}' for s in range(int(self.site.max()) + 1)])
        self.tensors = tensors

    def __len__(self):
        return len(self.home)

    def cube(self, i):
        return self.tensors[i]


def _fake_cubes(home, site):
    return FakeCubes(home, site)


def test_cubes_changed_too_much_are_not_held_against_their_place():
    g = torch.Generator().manual_seed(3)
    pos, refl = torch.randn(400, 3, generator=g), torch.rand(400, generator=g) * 2 - 1
    y, core, fair = (torch.rand(400, generator=g) < 0.3).float(), torch.ones(400, dtype=torch.bool), []
    for seed in range(400):
        torch.manual_seed(seed)
        _, r, label, _, ok = augment_cube(pos, refl, y, core)
        same = len(label) == 400 and float(r.max() - r.min()) > 0 and float(torch.corrcoef(torch.stack([r, refl]))[0, 1]) > 0
        assert ok == same
        fair.append(ok)
    assert 0.45 < np.mean(fair) < 0.67       # 0.8 keep their wood, 0.7 of these their reflectance


def test_sampler_gives_each_site_the_same_share_whatever_its_cube_count():
    # site 0: 1000 cubes in cells 0 and 1; site 1: 20 000 cubes in cell 2. Each gets half the draws.
    home = [0] * 500 + [1] * 500 + [2] * 20000
    site = [0] * 1000 + [1] * 20000
    cubes = _fake_cubes(home, site)
    sampler = Sampler(_fake_plots([0, 0, 1], 2), draws=60000)
    draws = sampler.draw(cubes, uniform=True, rng=np.random.default_rng(0))
    share = np.bincount(cubes.site[draws], minlength=2) / len(draws)
    assert np.allclose(share, [0.5, 0.5], atol=0.01), share


def test_near_miss_peaks_just_below_the_cut_and_ignores_confident_errors():
    chance = torch.linspace(0, 1, 101)
    score = near_miss(chance)
    assert abs(float(chance[score.argmax()]) - 0.4) < 1e-6 and abs(float(score.max()) - 1) < 1e-6
    assert float(score[1]) < 0.06 and float(score[99]) < 0.01 and float(score[35]) > 0.95


def test_sampler_weights_cubes_by_near_misses_within_a_site_and_clips_them():
    # site 0: four cells of 250 cubes; site 1: one cell of 1000 cubes (unseen, so weight 1 throughout)
    cubes = _fake_cubes([0] * 250 + [1] * 250 + [2] * 250 + [3] * 250 + [4] * 1000,
                        [0] * 1000 + [1] * 1000)
    sampler = Sampler(_fake_plots([0, 0, 0, 0, 1], 2), draws=200)
    # site 0 scores 0.9, 0.01, 0.01, 0.001: mean 0.23, so weights 3, 1/3, 1/3, 1/3.
    sampler.memory[0, :4] = torch.tensor([0.9, 0.01, 0.01, 0.001])
    sampler.memory[3, :4] = 0
    assert np.allclose(np.unique(sampler.weights(cubes)), [1 / 3, 1, 3])
    sampler.memory[3, 0] = data_module.PATIENCE     # cell 0 has been stuck: half of its extra share is left
    assert np.allclose(np.unique(sampler.weights(cubes)), [1 / 3, 1, 2])
    sampler.memory[3, 0] = 0
    rng = np.random.default_rng(0)
    draws = np.concatenate([sampler.draw(cubes, uniform=False, rng=rng) for _ in range(200)])
    in_site0 = draws[cubes.site[draws] == 0]
    assert len(in_site0) == 200 * 100
    assert abs(np.mean(cubes.home[in_site0] == 0) - 0.75) < 0.05    # 3 of 4, a little less without repeats


def test_no_cube_is_drawn_twice_unless_its_site_has_too_few():
    cubes = _fake_cubes([0] * 30 + [1] * 1000, [0] * 30 + [1] * 1000)
    sampler = Sampler(_fake_plots([0, 1], 2), draws=200)
    times = np.bincount(sampler.draw(cubes, uniform=False, rng=np.random.default_rng(0)), minlength=1030)
    assert times[:30].sum() == times[30:].sum() == 100
    assert set(times[:30]) == {3, 4} and times[30:].max() == 1


def test_places_that_never_improve_lose_their_extra_share():
    """Cell 0 keeps being half wrong (labels that cannot be learned), cell 1 starts the same and improves."""
    cubes = _fake_cubes([0] * 10 + [1] * 10 + [2] * 80, [0] * 100)
    sampler = Sampler(_fake_plots([0, 0, 0], 1), draws=10)
    history = []
    for epoch in range(40):
        error = torch.tensor([0.5, 0.5 * 0.985 ** epoch, 0.02], dtype=torch.float64)
        sampler.update(near_miss(1 - error), error, torch.ones(3, dtype=torch.float64))
        history.append(sampler.weights(cubes)[[0, 10, 99]])
    history = np.array(history)
    assert history[1, 0] > 1.3 and history[-1, 0] < 1.15, history[:, 0]
    assert history[25, 1] > history[25, 0] + 0.1, history[25]


def test_schedule_runs_up_then_down_like_onecycle():
    lr = 1e-3
    assert abs(schedule(0.0, lr)[0] - lr / 25) < 1e-12
    assert abs(schedule(0.1, lr)[0] - lr) < 1e-12
    assert abs(schedule(1.0, lr)[0] - lr / 25 / 1e4) < 1e-15
    assert abs(schedule(0.1, lr)[1] - 0.85) < 1e-12 and abs(schedule(1.0, lr)[1] - 0.95) < 1e-12
    lrs = [schedule(p, lr)[0] for p in np.linspace(0, 1, 201)]
    assert all(b >= a for a, b in zip(lrs[:20], lrs[1:21]))  # rising over the warm-up
    assert all(b <= a for a, b in zip(lrs[20:], lrs[21:]))   # falling after it


def test_sampler_memory_holds_running_means_the_lowest_error_and_the_epochs_since():
    sampler = Sampler(_fake_plots([0, 1], 2), draws=1)
    one = lambda v: torch.tensor([v, 0.0], dtype=torch.float64)
    sampler.update(one(1.6), one(1.0), one(2.0))
    assert sampler.memory[:, 0].tolist() == [0.8, 0.5, 0.5, 0] and torch.isnan(sampler.memory[:, 1]).all()
    sampler.update(one(0.4), one(0.5), one(1.0))    # no better
    sampler.update(one(0.4), one(0.5), one(1.0))
    assert np.allclose(sampler.memory[:, 0], [0.7 * (0.7 * 0.8 + 0.3 * 0.4) + 0.3 * 0.4, 0.5, 0.5, 2])
    sampler.update(one(0.4), one(0.1), one(1.0))    # better
    assert np.allclose(sampler.memory[1:, 0], [0.38, 0.38, 0])


# ---------------------------------------------------------------- trainer

def test_donors_come_from_the_same_site(monkeypatch):
    """Leaf cubes of three sites: A and B have wood donors of their own, C has none. Every point of a
    mixed cube must carry its own site's reflectance code, and site C's cubes are never mixed."""
    monkeypatch.setattr(data_module, 'MIX_PROB', 1.0)
    monkeypatch.setattr(data_module, 'augment_cube', lambda pos, refl, y, core: (pos, refl, y, core, True))
    g = torch.Generator().manual_seed(4)
    site_of, share, tensors = [], [], []

    def add(site, wood):
        n = 300
        pos = (torch.rand(n, 3, generator=g) - 0.5) * 0.8
        y = torch.ones(n) if wood else torch.zeros(n)
        tensors.append((pos, torch.full((n,), 100.0 * (site + 1)), y, torch.ones(n, dtype=torch.bool)))
        site_of.append(site)
        share.append(float(wood))

    for _ in range(6):
        add(0, False)
    add(0, True)
    for _ in range(6):
        add(1, False)
    add(1, True)
    for _ in range(6):
        add(2, False)
    cubes = FakeCubes(np.zeros(len(site_of), np.int64), site_of, share, tensors)
    order = np.arange(len(site_of))
    batch = next(iter_batches(cubes, order, 10 ** 9, train=True))
    mixed = 0
    for k, i in enumerate(order):
        codes = torch.unique(batch.reflectance[batch.batch == k]).tolist()
        assert codes == [100.0 * (site_of[i] + 1)], (i, codes)
        mixed += int((batch.batch == k).sum()) > 300
    assert mixed == 12  # every leaf cube of sites A and B, none of C
    assert int((batch.home < 0).sum()) == 12   # a mixed cube says nothing about its place


def test_nested_folders_and_links_are_found_and_duplicate_names_raise(tmp_path):
    root = str(tmp_path / 'nest')
    for sub in ('a', 'b/deep', 'c', 'd'):
        os.makedirs(os.path.join(root, 'data', 'train', sub))
    shutil.copy(BOX_TRAIN, os.path.join(root, 'data', 'train', 'top.ply'))
    shutil.copy(BOX_TRAIN, os.path.join(root, 'data', 'train', 'a', 'x.ply'))
    shutil.copy(BOX_TRAIN, os.path.join(root, 'data', 'train', 'b', 'deep', 'y.ply'))
    os.symlink(BOX_TRAIN, os.path.join(root, 'data', 'train', 'c', 'z.ply'))
    found = _plot_files(root, 'train')
    assert [(os.path.basename(p), s) for p, s in found] == \
        [('x.ply', 'a'), ('y.ply', 'b/deep'), ('z.ply', 'c'), ('top.ply', 'top')]
    plots = _plots(root, 'train')
    assert plots.site_names == ['a', 'b/deep', 'c', 'top']
    shutil.copy(BOX_TRAIN, os.path.join(root, 'data', 'train', 'd', 'x.ply'))
    with pytest.raises(ValueError, match='two plots named x'):
        _plot_files(root, 'train')


def test_validation_uses_the_same_capped_cubes_every_epoch(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer_module, 'VAL_CUBES', 2)
    root = _make_root(tmp_path / 'valcap')
    t = Trainer(_config(root, 'valcap', epochs=2), StandIn())
    counts = np.bincount(t.val_cubes.plot_index)
    assert counts.max() == 2 and len(t.val_cubes) == len(counts) * 2
    before = (t.val_cubes.sizes.copy(), t.val_cubes.home.copy(), t.val_cubes.local.copy())
    t.fit(stop_epoch=1)
    after = (t.val_cubes.sizes, t.val_cubes.home, t.val_cubes.local)
    assert all(np.array_equal(a, b) for a, b in zip(before, after))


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
    t = Trainer(_config(root, 'bad', epochs=2, accumulate=1, cubes=100), model)
    try:
        t.fit(stop_epoch=1)
    except RuntimeError as err:
        assert 'non-finite' in str(err)
    else:
        raise AssertionError("no error")


def test_resume_with_a_changed_plot_list_raises(tmp_path):
    root = _make_root(tmp_path / 'changed')
    extra = os.path.join(root, 'data', 'train', 'extra.ply')
    shutil.copy(BOX_TRAIN, extra)
    Trainer(_config(root, 'chg', epochs=2), StandIn()).fit(stop_epoch=1)
    os.remove(extra)
    with pytest.raises(ValueError, match='training plots'):
        Trainer(_config(root, 'chg', epochs=2), StandIn(), resume=True)


def test_validation_without_reflectance_uses_zero(tmp_path):
    root = _make_root(tmp_path / 'f')
    t = Trainer(_config(root, 'val'), StandIn())
    val = t.validate()
    assert t.average.last_refl_absmax == 0.0   # the last pass of validate() is the one without reflectance
    assert len(val['refl']['iou']) == len(val['plots']) == 1


def test_validation_metrics_and_tensorboard_logging(tmp_path):
    root = _make_root(tmp_path / 'metrics')
    t = Trainer(_config(root, 'metrics', epochs=1), StandIn())
    val = t.validate()
    for key in ('f1_refl', 'bal_acc_refl', 'f1_norefl', 'bal_acc_norefl', 'bnd_iou_refl', 'bnd_iou_norefl'):
        assert 0.0 <= val[key] <= 1.0
    for mode in ('refl', 'norefl'):
        r = val[mode]
        assert len(r['f1']) == len(r['bal_acc']) == len(r['bnd_iou']) == len(val['plots'])
        denom = r['prec'] + r['rec']
        expected_f1 = np.where(denom > 0, 2 * r['prec'] * r['rec'] / np.where(denom > 0, denom, 1.0), 0.0)
        assert np.allclose(r['f1'], expected_f1, atol=1e-6)
        assert np.all((r['bal_acc'] >= 0.0) & (r['bal_acc'] <= 1.0))
        assert np.all((r['bnd_iou'] >= 0.0) & (r['bnd_iou'] <= 1.0))
    assert len(t._val_boundary) > 0 and any(int(m.sum()) > 0 for m in t._val_boundary)
    cached_masks = list(t._val_boundary)
    assert val['f1_refl'] == pytest.approx(float(val['refl']['f1'].mean()))
    assert val['bal_acc_refl'] == pytest.approx(float(val['refl']['bal_acc'].mean()))
    assert val['bnd_iou_refl'] == pytest.approx(float(val['refl']['bnd_iou'].mean()))

    t.fit(stop_epoch=1)
    assert t._val_boundary == cached_masks   # 5 cm boundary masks cached once and reused
    assert t.writer is None
    rows = open(os.path.join(root, 'results', 'metrics', 'history.csv')).read().splitlines()
    header = rows[0].split(',')
    assert 'f1_refl' in header and 'bal_acc_refl' in header and 'bnd_iou_refl' in header
    try:
        import torch.utils.tensorboard  # noqa: F401
        has_tb = True
    except ImportError:
        has_tb = False
    if has_tb:
        events = glob.glob(os.path.join(root, 'results', 'metrics', 'tb', 'events.out.tfevents.*'))
        assert len(events) >= 1 and os.path.getsize(events[0]) > 0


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
    assert a['steps'] == b['steps'] and a['plots'] == b['plots'] and a['n_home'] == b['n_home']
    assert straight.current_lr == resumed.current_lr
    assert straight.optimizer.param_groups[0]['lr'] == resumed.optimizer.param_groups[0]['lr']
    assert torch.allclose(a['memory'], b['memory'], atol=1e-6, equal_nan=True)  # nan: cells not drawn yet
    assert abs(a['best'] - b['best']) < 1e-9
    assert not glob.glob(os.path.join(root, 'model', '*.tmp'))


def test_eval_plots_are_predicted_at_the_last_epoch(tmp_path):
    root = _make_root(tmp_path / 'h', eval_too=True)
    t = Trainer(_config(root, 'evalrun', epochs=1), StandIn())
    t.fit()
    out = os.path.join(root, 'results', 'evalrun', 'eval', 'val_tree-ptw.ply')
    assert os.path.getsize(out) > 0
    ckpt = torch.load(os.path.join(root, 'model', 'evalrun.pth'), weights_only=False)
    assert set(ckpt) == {'model', 'width'}


def test_real_network_trains_saves_and_predicts(tmp_path):
    """One epoch of the real network at its smallest width, then its own file loaded and used."""
    root = _make_root(tmp_path / 'i', eval_too=True)
    torch.manual_seed(0)
    trainer = Trainer(_config(root, 'real', epochs=1, cubes=30, points=16384, width=32), PointsToWood(32))
    before = [p.detach().clone() for p in trainer.model.parameters()]
    trainer.fit()
    moved = sum(bool((p != q).any()) for p, q in zip(trainer.model.parameters(), before))
    assert trainer.skipped == 0 and moved == len(before), f'only {moved} of {len(before)} weight sets learn'
    model = load_model(os.path.join(root, 'model', 'real.pth'), torch.device('cpu'))
    assert not model.training
    table = load_file(os.path.join(root, 'results', 'real', 'eval', 'val_tree-ptw.ply'))
    assert len(table) == len(load_file(BOX_VAL)) and table['pwood'].between(0, 1).all()


def test_auto_batch_sizes_to_vram_and_keeps_step_budget():
    assert auto_batch('cpu') == (32768, 8)
    assert auto_batch('cuda', vram_gb=8.0) == (32768, 8)
    assert auto_batch('cuda', vram_gb=16.0) == (81920, 3)
    assert auto_batch('cuda', vram_gb=22.0) == (114688, 2)
    assert auto_batch('cuda', vram_gb=80.0) == (262144, 1)
    assert auto_training_batch('cuda', vram_gb=8.0) == (32768, 8, True)
    assert auto_training_batch('cuda', vram_gb=16.0) == (32768, 8, False)
    assert auto_training_batch('cuda', vram_gb=22.5) == (65536, 4, False)
    assert auto_training_batch('cuda', vram_gb=40.0) == (114688, 2, False)
    assert auto_training_batch('cuda', vram_gb=80.0) == (229376, 1, False)


def test_score_cubes_preserves_sparse_twigs_and_skips_polluted_draws(tmp_path):
    """A crown cube with 98% easy leaves and 2% missed twigs must score higher than an already-right branch
    cube, and cubes with home == -1 (polluted augmentations/mix_cubes) must not touch sampler scores."""
    root = _make_root(tmp_path / 'twig')
    t = Trainer(_config(root, 'twig', epochs=1), StandIn())
    # Cube 0 (home=0): 19600 easy leaves (p_wood=0.02) + 400 missed twigs (p_wood=0.40)
    # Cube 1 (home=1): 1500 right wood (p_wood=0.90) + 1500 right leaf (p_wood=0.10)
    # Cube 2 (home=-1): polluted cube that must be ignored
    logit = lambda p: math.log(p / (1.0 - p))
    l0 = torch.cat([torch.full((19600,), logit(0.02)), torch.full((400,), logit(0.40))])
    y0 = torch.cat([torch.zeros(19600), torch.ones(400)])
    l1 = torch.cat([torch.full((1500,), logit(0.90)), torch.full((1500,), logit(0.10))])
    y1 = torch.cat([torch.ones(1500), torch.zeros(1500)])
    l2 = torch.zeros(200)
    y2 = torch.ones(200)
    batch = SimpleNamespace(
        y=torch.cat([y0, y1, y2]).to(t.device),
        core=torch.ones(len(y0) + len(y1) + len(y2), dtype=torch.bool, device=t.device),
        batch=torch.cat([torch.zeros(len(y0), dtype=torch.long),
                         torch.ones(len(y1), dtype=torch.long),
                         torch.full((len(y2),), 2, dtype=torch.long)]).to(t.device),
        home=torch.tensor([0, 1, -1], dtype=torch.long, device=t.device),
    )
    scores = torch.zeros(3, 3, dtype=torch.float64, device=t.device)
    t._score_cubes(torch.cat([l0, l1, l2]).to(t.device), batch, scores)
    s = scores.cpu()
    assert s[2, 0] == 1 and s[2, 1] == 1 and s[2, 2] == 0   # home=-1 ignored
    assert s[0, 0] > s[0, 1] * 2.0, s[0]                    # missed-twig cube scores much higher than solved branch


def test_fast_home_cells_and_ptw_cache_roundtrip(tmp_path):
    rng = np.random.default_rng(11)
    cell = rng.integers(-400, 600, size=(5000, 3), dtype=np.int32)
    got_home, got_inv = _home_cells(cell)
    ref_home, ref_inv = np.unique(cell // 100, axis=0, return_inverse=True)
    assert np.array_equal(got_home, ref_home) and np.array_equal(got_inv, ref_inv.reshape(-1))

    root = _make_root(tmp_path / 'cache')
    p1 = _plots(root, 'train')
    assert not p1.plots[0].from_cache
    ply = os.path.join(root, 'data', 'train', 'train_tree.ply')
    cache = os.path.splitext(ply)[0] + CACHE_EXT
    assert os.path.isfile(cache)
    p2 = _plots(root, 'train')
    assert p2.plots[0].from_cache and np.array_equal(p1.plots[0].cell, p2.plots[0].cell)
    assert np.array_equal(p1.plots[0].home_cells, p2.plots[0].home_cells)
    # Standalone cache works even without the raw .ply (used on ephemeral GCP VMs)
    os.remove(ply)
    p3 = _plots(root, 'train')
    assert p3.plots[0].from_cache and p3.plots[0].name == 'train_tree' and p3.n_home == p1.n_home
