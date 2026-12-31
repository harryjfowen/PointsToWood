"""Training data cut straight from PLY plots.

Each plot is read once and thinned to one brightest point per 2 cm cell. Every
recut cuts all plots into 1 m cubes with a 16 cm margin (see src/plot_stream.py).
Nothing is written to disk. Training recuts at a new random offset per plot every
epoch; validation, test and eval always use offset 0.

Points carry a core flag. Core points are the ones the loss and the scores count;
margin points are only context for the network.
"""
import os
import time

import numpy as np
import torch

from src.dataset import TrainingDataset, _parse_group
from src.plot_stream import read_plot, cut_cubes, CORE, MARGIN

CAP = 16384          # max points per cube (cut_cubes capacity)
MIN_POINTS = 64      # training cubes with fewer points are left out
SEED = 141190


def _mixed_voxel_flags(cell, label, cube, spacing):
    """True for points whose 25 cm voxel (inside their cube) holds both wood and leaf.

    Same rule as recompute_edge_scores, on the whole-number cells instead of float
    positions. The voxel grid is anchored at cell 0, not at the cube minimum,
    so voxel edges can differ slightly from the in-loader rule.
    """
    v = np.floor(cell * float(spacing) / 0.25).astype(np.int64)  # cells -> 25 cm voxels

    v -= v.min(axis=0)
    dims = v.max(axis=0).astype(np.int64) + 1
    key = ((cube * dims[0] + v[:, 0]) * dims[1] + v[:, 1]) * dims[2] + v[:, 2]
    _, inv = np.unique(key, return_inverse=True)
    inv = inv.reshape(-1)
    wood = np.bincount(inv, weights=(label > 0.5).astype(np.float64))
    total = np.bincount(inv)
    frac = wood / total
    mixed = (frac > 0) & (frac < 1)
    return mixed[inv]


class PlotDataset(TrainingDataset):
    """Cubes cut from PLY plots, held in memory.

    mode: 'train' (random offsets, filtered cubes, augmentation), or 'test' / 'eval'
    (offset 0, every cube kept). Train and test need a label column; eval gets zeros.
    """

    def __init__(self, ply_files, mode, max_pts, device, augmentation=False, spacing=0.02,
                 pointcutmix=False, pointcutmix_prob=0.25, exclude_prefixes=None, seed=SEED,
                 denoise=False, denoise_k=16, denoise_std=1.0, verbose=True):
        # Not calling TrainingDataset.__init__: it expects shard or voxel folders.
        # The attributes below are the ones the rest of the code reads.
        if not ply_files:
            raise ValueError("PlotDataset needs at least one .ply file")
        self.mode = mode
        self.device = device
        self.augmentation = augmentation
        self.reflectance_index = 3
        self.label_index = 4
        self.voxel_size = 0.25          # edge rule for the loss (metres)
        self.max_pts = 0 if max_pts <= 0 else max(int(max_pts), CAP)  # cubes never get subsampled
        self.pointcutmix = pointcutmix
        self.pointcutmix_prob = pointcutmix_prob
        self.pointcutmix_refl_dropout = 0.0
        self.density_aug = False
        self.density_aug_prob = 0.0
        self.density_aug_spacing_min = 0.01
        self.density_aug_spacing_max = 0.04
        self.drop_prob = 0.0  # set by the trainer for the training dataset only
        self.denoise = denoise
        self.denoise_k = denoise_k
        self.denoise_std = denoise_std
        self.difficulty_scores = None
        self._shard = None
        self._verbose = verbose
        self._printed_drop = False
        self._rng = np.random.default_rng(seed)

        self.spacing = float(spacing)
        self.grid_size = round(100.0 * self.spacing, 6)  # network cell size in cm (2.0 at 2 cm)
        self.core = CORE      # cells per 1 m cube, same constant as the prediction cutter
        self.margin = MARGIN  # cells of context per side, same constant as the prediction cutter

        excluded = set(exclude_prefixes or [])
        self._plots = []
        for path in ply_files:
            stem = os.path.splitext(os.path.basename(path))[0]
            if stem in excluded:
                continue
            t0 = time.time()
            p = read_plot(path, spacing=self.spacing, no_refl=False, threads=None)
            label = p['label']
            if label is None:
                if mode in ('train', 'test'):
                    raise ValueError(f"{path} has no label column; {mode} plots need labels")
                label = np.zeros(len(p['cell']), dtype=np.float32)
            self._plots.append(dict(stem=stem, cell=p['cell'], xyz=p['xyz'],
                                    refl=p['refl'], label=label))
            if verbose:
                print(f"Read {os.path.basename(path)}: {len(p['cell']):,} points "
                      f"in {time.time() - t0:.1f}s")
        if not self._plots:
            raise ValueError("PlotDataset: no plots left after excluding prefixes")

        # Home cells: occupied 1 m cells of the unshifted grid, per plot. Stable across recuts.
        total = 0
        for pl in self._plots:
            hc = pl['cell'].astype(np.int64) // self.core
            hc_min = hc.min(axis=0)
            hc = hc - hc_min
            dims = hc.max(axis=0) + 1
            key = (hc[:, 0] * dims[1] + hc[:, 1]) * dims[2] + hc[:, 2]
            uniq, inv = np.unique(key, return_inverse=True)
            pl['home_cells'] = np.stack([uniq // (dims[1] * dims[2]),
                                         (uniq // dims[2]) % dims[1],
                                         uniq % dims[2]], axis=1) + hc_min
            pl['home_inv'] = inv.reshape(-1).astype(np.int64)
            pl['home_offset'] = total
            total += len(uniq)
        self.n_home = total

        self.recut()

    # ------------------------------------------------------------------ cutting

    def draw_offsets(self):
        """Offsets for the next recut: random per plot in training, zeros otherwise."""
        if self.mode != 'train':
            return np.zeros((len(self._plots), 3), dtype=np.int64)
        return self._rng.integers(0, self.core, size=(len(self._plots), 3), dtype=np.int64)

    def recut(self, offsets=None):
        """Cut all plots again. offsets: [n_plots, 3] whole cells; None = draw_offsets()."""
        if offsets is None:
            offsets = self.draw_offsets()
        offsets = np.asarray(offsets, dtype=np.int64).reshape(len(self._plots), 3)
        if self.mode != 'train' and offsets.any():
            raise ValueError("offsets must be zero outside training (validation, test and eval)")
        self.last_offsets = offsets
        t0 = time.time()

        flat_parts, counts_all, ncore_all, wcore_all, ecore_all = [], [], [], [], []
        home_all, frac_all, keys_all = [], [], []
        for pl, off in zip(self._plots, offsets):
            point, ptr, is_core, box = cut_cubes(pl['cell'], offset=tuple(int(v) for v in off),
                                                 core=self.core, margin=self.margin, capacity=CAP)
            if len(point) == 0:
                continue
            counts = np.diff(ptr).astype(np.int64)
            C = len(counts)
            cube = np.repeat(np.arange(C, dtype=np.int64), counts)
            core = np.asarray(is_core, dtype=bool)
            lab = pl['label'][point]
            cell = pl['cell'][point].astype(np.int64)

            edge = _mixed_voxel_flags(cell, lab, cube, self.spacing)
            n_core = np.bincount(cube, weights=core, minlength=C)
            wood_core = np.bincount(cube, weights=((lab > 0.5) & core), minlength=C)
            edge_core = np.bincount(cube, weights=(edge & core), minlength=C)

            # Home cell: the unshifted 1 m cell that holds most core points of the cube.
            hinv = pl['home_inv'][point]
            ck = cube[core] * pl['home_cells'].shape[0] + hinv[core]
            uk, uc = np.unique(ck, return_counts=True)
            H = pl['home_cells'].shape[0]
            ucube, uhome = uk // H, uk % H
            order = np.lexsort((-uc, ucube))
            ucube, uhome = ucube[order], uhome[order]
            first = np.ones(len(ucube), dtype=bool)
            first[1:] = ucube[1:] != ucube[:-1]
            home_local = np.full(C, -1, dtype=np.int64)
            home_local[ucube[first]] = uhome[first]
            bad = np.flatnonzero(home_local < 0)  # cubes with no core point: nearest home cell to the core centre
            if len(bad):
                from scipy.spatial import cKDTree
                bx = np.asarray(box, dtype=np.float64)[bad]
                centres = (bx[:, 0::2] + bx[:, 1::2]) / 2.0
                home_centres = pl['home_cells'] * self.core + self.core / 2.0
                _, near = cKDTree(home_centres).query(centres)
                home_local[bad] = near

            flat = np.empty((len(point), 6), dtype=np.float32)
            flat[:, :3] = pl['xyz'][point]
            flat[:, 3] = pl['refl'][point]
            flat[:, 4] = lab
            flat[:, 5] = core
            flat_parts.append(flat)
            counts_all.append(counts)
            ncore_all.append(n_core)
            wcore_all.append(wood_core)
            ecore_all.append(edge_core)
            home_all.append(home_local + pl['home_offset'])
            frac_all.append(edge_core / np.maximum(n_core, 1))
            keys_all.extend(f"{pl['stem']}_voxel_{c}" for c in range(C))

        counts = np.concatenate(counts_all)
        n_core = np.concatenate(ncore_all)
        wood_core = np.concatenate(wcore_all)
        home_full = np.concatenate(home_all)
        frac_full = np.concatenate(frac_all)
        flat = np.concatenate(flat_parts)
        del flat_parts

        # Home prior: mean edge fraction of the cubes that sit in each home cell.
        cnt_home = np.bincount(home_full, minlength=self.n_home).astype(np.float64)
        sum_home = np.bincount(home_full, weights=frac_full, minlength=self.n_home)
        self.home_prior = np.where(cnt_home > 0, sum_home / np.maximum(cnt_home, 1), 0.0)

        if self.mode == 'train':
            keep = (counts >= MIN_POINTS) & (n_core >= 1)
            if self._verbose and not self._printed_drop:
                lost = int(n_core[~keep].sum())
                print(f"Training cubes: {int(keep.sum()):,} kept, {int((~keep).sum()):,} dropped "
                      f"(<{MIN_POINTS} points or no core); this loses {lost:,} core points "
                      f"({100.0 * lost / max(1, n_core.sum()):.2f}%)")
                self._printed_drop = True
        else:
            keep = np.ones(len(counts), dtype=bool)

        flat = flat[np.repeat(keep, counts)]
        counts = counts[keep]
        self._flat = torch.from_numpy(flat)
        self._starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)

        idx = np.flatnonzero(keep)
        self.keys = [keys_all[i] for i in idx]
        self.home = home_full[keep]
        self.edge_fractions = [float(v) for v in frac_full[keep]]
        self.labels = [int(v) for v in (wood_core[keep] > n_core[keep] / 2.0)]
        self.grid_sizes = [self.grid_size] * len(self.keys)

        self.groups = [_parse_group(k) for k in self.keys]
        self.group_list = sorted(set(self.groups))
        g2i = {g: i for i, g in enumerate(self.group_list)}
        self.group_indices = [g2i[g] for g in self.groups]

        half = (self.max_pts if self.max_pts > 0 else 50000) // 2
        self._eligible_leaf, self._eligible_wood = [], []
        self._indices_by_label = {0: [], 1: []}
        self._num_mix_slots = 0
        if self.pointcutmix and self.mode == 'train':
            for i, (lab, n) in enumerate(zip(self.labels, counts)):
                self._indices_by_label[lab].append(i)
                if n <= half:
                    (self._eligible_wood if lab == 1 else self._eligible_leaf).append(i)
            # Mix slots need one leaf-heavy and one wood-heavy cube; without both there are none.
            if self._eligible_leaf and self._eligible_wood:
                self._num_mix_slots = int(round(self.pointcutmix_prob * len(self.keys)))

        self.difficulty_scores = None
        if self._verbose:
            print(f"Recut ({self.mode}): {len(self.keys):,} cubes, {len(flat):,} points "
                  f"in {time.time() - t0:.2f}s")
        self.last_recut_seconds = time.time() - t0

    # ------------------------------------------------------------------ access

    def _load_by_index(self, index):
        """(tensor [n, 6]: x, y, z, reflectance, label, core; grid_size in cm)."""
        s, e = int(self._starts[index]), int(self._starts[index + 1])
        return self._flat[s:e].clone(), self.grid_size

    def _voxel_id(self, index):
        """Home cell of this cube: the id VoxelDifficultyTracker keeps its memory under."""
        return int(self.home[index])
