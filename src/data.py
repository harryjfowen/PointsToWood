"""Training cubes: 2 m cubes cut from PLY plots at a new random offset every epoch, loss-weighted
sampling of the cubes, and batches filled up to a point budget."""
import os
import queue
import threading

import numpy as np
import torch

from src.stream import read_plot, cut_cubes, CORE, SPACING
from src.augment import augment_cube, mix_cubes, MIX_PROB

MEMORY = 0.9                    # running mean of a home cell's loss
WEIGHT_MIN, WEIGHT_MAX = 1 / 3, 3.0
DONE = object()


class Plot:
    """One PLY plot in memory: thinned cells with xyz, reflectance and label, plus its 2 m home cells."""

    def __init__(self, path, labelled):
        p = read_plot(path, no_refl=False)
        label = p['label']
        if label is None:
            if labelled:
                raise ValueError(f"{path} has no label column; training and test plots need labels")
            label = np.zeros(len(p['cell']), np.float32)
        self.name = os.path.splitext(os.path.basename(path))[0]
        self.cell, self.xyz, self.refl, self.label = p['cell'], p['xyz'], p['refl'], label
        self.home_cells, home_inv = np.unique(self.cell // CORE, axis=0, return_inverse=True)
        self.home_inv = home_inv.reshape(-1)
        self.home_offset = 0  # set by Plots: first global id of this plot's home cells


class Plots:
    """All plots of one split. Home cells get global ids, so the sampler memory is one array."""

    def __init__(self, paths, labelled):
        self.plots = [Plot(path, labelled) for path in paths]
        total = 0
        for plot in self.plots:
            plot.home_offset = total
            total += len(plot.home_cells)
        self.n_home = total

    def __len__(self):
        return len(self.plots)


class Cubes:
    """All cubes of all plots at one cut, flat in memory: pos (m, relative to the cube centre),
    reflectance, label, core flag, and per cube its home cell and wood share. Each cube holds at most
    `capacity` points."""

    def __init__(self, plots, offsets, capacity):
        parts = {'pos': [], 'refl': [], 'y': [], 'core': []}
        sizes, homes = [], []
        for plot, offset in zip(plots.plots, offsets):
            point, ptr, is_core, box = cut_cubes(plot.cell, offset=tuple(int(v) for v in offset),
                                                 capacity=capacity)
            counts = np.diff(ptr).astype(np.int64)
            if len(counts) == 0:
                continue
            cube = np.repeat(np.arange(len(counts)), counts)
            core = np.asarray(is_core, bool)
            n_core = np.bincount(cube, weights=core, minlength=len(counts))
            # Home cell: the 2 m cell that holds most core points of the cube.
            key = cube[core] * len(plot.home_cells) + plot.home_inv[point[core]]
            uk, uc = np.unique(key, return_counts=True)
            ucube, uhome = uk // len(plot.home_cells), uk % len(plot.home_cells)
            order = np.lexsort((-uc, ucube))
            ucube, uhome = ucube[order], uhome[order]
            first = np.ones(len(ucube), bool)
            first[1:] = ucube[1:] != ucube[:-1]
            home = np.full(len(counts), -1, np.int64)
            home[ucube[first]] = uhome[first]
            keep = n_core >= 1                       # cubes without core points score nothing
            keep_pts = keep[cube]
            centre = (box[:, 0::2] + box[:, 1::2]) / 2.0 * SPACING
            pos = plot.xyz[point] - centre[cube]
            parts['pos'].append(pos[keep_pts].astype(np.float32))
            parts['refl'].append(plot.refl[point][keep_pts])
            parts['y'].append(plot.label[point][keep_pts].astype(np.float32))
            parts['core'].append(core[keep_pts])
            sizes.append(counts[keep])
            homes.append(home[keep] + plot.home_offset)
        if not sizes:
            raise ValueError("no cube with core points in this cut")
        self.pos = torch.from_numpy(np.concatenate(parts['pos']))
        self.refl = torch.from_numpy(np.concatenate(parts['refl']).astype(np.float32))
        self.y = torch.from_numpy(np.concatenate(parts['y']))
        self.core = torch.from_numpy(np.concatenate(parts['core']))
        self.capacity = capacity
        self.sizes = np.concatenate(sizes)
        self.starts = np.concatenate([[0], np.cumsum(self.sizes)])
        self.home = np.concatenate(homes)
        self.share = np.add.reduceat(self.y.numpy(), self.starts[:-1]) / self.sizes

    def __len__(self):
        return len(self.sizes)

    def cube(self, i):
        s, e = self.starts[i], self.starts[i + 1]
        return self.pos[s:e], self.refl[s:e], self.y[s:e], self.core[s:e]


class Batch:
    """Points of several cubes, as the network reads them. y and core are for training and scoring."""

    def __init__(self, pos, reflectance, batch, y, core, home):
        self.pos, self.reflectance, self.batch, self.y, self.core, self.home = \
            pos, reflectance, batch, y, core, home

    def to(self, device):
        cuda = device.type == 'cuda'
        return Batch(*(t.to(device, non_blocking=cuda) for t in
                       (self.pos, self.reflectance, self.batch, self.y, self.core, self.home)))

    def pin(self):
        return Batch(*(t.pin_memory() for t in
                       (self.pos, self.reflectance, self.batch, self.y, self.core, self.home)))


def _pack(cubes):
    """One batch from a list of (pos, refl, y, core, home) tuples."""
    sizes = torch.tensor([len(c[0]) for c in cubes])
    batch = torch.repeat_interleave(torch.arange(len(cubes)), sizes)
    return Batch(torch.cat([c[0] for c in cubes]), torch.cat([c[1] for c in cubes]),
                 batch, torch.cat([c[2] for c in cubes]), torch.cat([c[3] for c in cubes]),
                 torch.tensor([c[4] for c in cubes], dtype=torch.long))


def iter_batches(cubes, order, budget, train, pin=False):
    """Batches of the cubes in `order`, filled up to `budget` points. In training each cube is mixed
    (MIX_PROB, leaf-rich cubes only) and augmented on the way; validation takes them as they are."""
    donors = np.flatnonzero(cubes.share >= 0.5)
    cur, n = [], 0
    for i in order:
        pos, refl, y, core = cubes.cube(i)
        if train:
            if cubes.share[i] < 0.5 and len(donors) and torch.rand(()).item() < MIX_PROB:
                mixed = mix_cubes((pos, refl, y, core), cubes.cube(donors[torch.randint(len(donors), ()).item()]),
                                  cubes.capacity)
                if mixed is not None:
                    pos, refl, y, core = mixed
            pos, refl, y, core = augment_cube(pos, refl, y, core)
        if cur and n + len(pos) > budget:
            batch = _pack(cur)
            yield batch.pin() if pin else batch
            cur, n = [], 0
        cur.append((pos, refl, y, core, cubes.home[i]))
        n += len(pos)
    if cur:
        batch = _pack(cur)
        yield batch.pin() if pin else batch


class Sampler:
    """Draws cubes for an epoch. Each home cell keeps a running mean of its loss; a cube is drawn with
    weight clip(mean / mean over seen cells, 1/3, 3). Unseen cells weigh 1. Some epochs are uniform."""

    def __init__(self, n_home, draws):
        self.memory = torch.full((n_home,), float('nan'), dtype=torch.float64)
        self.draws = draws

    def draw(self, cubes, uniform, rng):
        n = len(cubes)
        if uniform or not torch.isfinite(self.memory).any():
            return rng.integers(0, n, size=self.draws)
        seen = torch.isfinite(self.memory)
        mean = self.memory[seen].mean().item()
        cell = self.memory.numpy()[cubes.home]
        w = np.where(np.isnan(cell), 1.0, np.clip(cell / mean, WEIGHT_MIN, WEIGHT_MAX))
        return rng.choice(n, size=self.draws, p=w / w.sum())

    def update(self, sums, counts):
        """sums, counts: per home cell, summed over this epoch's cubes (tensors)."""
        seen = counts > 0
        mean = sums[seen] / counts[seen]
        old = self.memory[seen]
        fresh = torch.isnan(old)
        self.memory[seen] = torch.where(fresh, mean, MEMORY * old + (1 - MEMORY) * mean)


def prefetch(batches, depth=4):
    """Runs the batch generator on a background thread, `depth` batches ahead."""
    q = queue.Queue(depth)

    def work():
        try:
            for item in batches:
                q.put(item)
            q.put(DONE)
        except BaseException as err:  # re-raised in the consumer
            q.put(err)

    threading.Thread(target=work, daemon=True).start()
    while True:
        item = q.get()
        if item is DONE:
            return
        if isinstance(item, BaseException):
            raise item
        yield item
