"""Training cubes: 2 m cubes cut from PLY plots at a new random offset every epoch, loss-weighted
sampling of the cubes within each site, and batches filled up to a point budget."""
import copy
import os
import queue
import threading

import numpy as np
import torch

from src.stream import read_plot, cut_cubes, CORE, SPACING
from src.augment import augment_cube, mix_cubes, paint, MIX_PROB

SYNTHETIC = 'boreal3d'          # the site whose plots get made-up reflectance in training
MEMORY = 0.9                    # running mean of a home cell's loss
WEIGHT_MIN, WEIGHT_MAX = 1 / 3, 3.0
DONE = object()


class Plot:
    """One PLY plot in memory: thinned cells with xyz, reflectance and label, plus its 2 m home cells."""

    def __init__(self, path, labelled, site):
        p = read_plot(path, no_refl=False)
        label = p['label']
        if label is None:
            if labelled:
                raise ValueError(f"{path} has no label column; training and validation plots need labels")
            label = np.zeros(len(p['cell']), np.float32)
        self.name = os.path.splitext(os.path.basename(path))[0]
        self.site = site
        self.cell, self.xyz, self.refl, self.label = p['cell'], p['xyz'], p['refl'], label
        self.bright = bool(self.refl.size and self.refl.min() < self.refl.max())
        self.home_cells, home_inv = np.unique(self.cell // CORE, axis=0, return_inverse=True)
        self.home_inv = home_inv.reshape(-1).astype(np.int32)
        self.home_offset = 0  # set by Plots: first global id of this plot's home cells


class Plots:
    """All plots of one split. Home cells get global ids, so the sampler memory is one array. `sites`
    names the site of each plot; by default every plot is a site of its own."""

    def __init__(self, paths, labelled, sites=None):
        sites = [os.path.splitext(os.path.basename(p))[0] for p in paths] if sites is None else list(sites)
        self.site_names = list(dict.fromkeys(sites))
        index = {name: i for i, name in enumerate(self.site_names)}
        self.plots = [Plot(path, labelled, index[site]) for path, site in zip(paths, sites)]
        counts = [len(plot.home_cells) for plot in self.plots]
        starts = np.cumsum([0] + counts)
        for plot, start in zip(self.plots, starts):
            plot.home_offset = int(start)
        self.n_home = int(starts[-1])
        self.home_plot = np.repeat(np.arange(len(self.plots)), counts)
        self.home_site = np.array([plot.site for plot in self.plots], np.int32)[self.home_plot]

    def __len__(self):
        return len(self.plots)


class _Cut:
    """The cubes of one plot at one cut: point indices into the plot (int32), cube borders, core flags
    and cube centres in metres."""

    def __init__(self, plot, point, ptr, core, centre):
        self.plot, self.point, self.ptr, self.core, self.centre = plot, point, ptr, core, centre


class Cubes:
    """The cubes of the plots at one cut. Nothing is copied from the plots: each plot keeps index
    arrays, and cube(i) builds one cube's tensors. Each cube holds at most `capacity` points. Per cube:
    size, home cell, wood share, site, plot reflectance flag (bright), and where its cut is."""

    FIELDS = ('sizes', 'home', 'share', 'site', 'bright', 'plot_index', 'cut', 'local')

    def __init__(self, plots, offsets, capacity):
        self.plots, self.capacity = plots, capacity
        self.cuts = []
        parts = {k: [] for k in self.FIELDS}
        for index, (plot, offset) in enumerate(zip(plots.plots, offsets)):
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
            if not keep.any():
                continue
            kept = keep[cube]
            local = np.cumsum(keep) - 1              # index of each kept cube within this plot's cut
            sizes = counts[keep]
            centre = (box[keep, 0::2] + box[keep, 1::2]) / 2.0 * SPACING
            share = np.bincount(local[cube[kept]], weights=plot.label[point[kept]],
                                minlength=len(sizes)) / sizes
            self.cuts.append(_Cut(plot, point[kept].astype(np.int32),
                                  np.concatenate([[0], np.cumsum(sizes)]), core[kept], centre))
            n = len(sizes)
            parts['sizes'].append(sizes)
            parts['home'].append(home[keep] + plot.home_offset)
            parts['share'].append(share)
            parts['site'].append(np.full(n, plot.site, np.int32))
            parts['bright'].append(np.full(n, plot.bright))
            parts['plot_index'].append(np.full(n, index, np.int32))
            parts['cut'].append(np.full(n, len(self.cuts) - 1, np.int32))
            parts['local'].append(np.arange(n, dtype=np.int32))
        if not parts['sizes']:
            raise ValueError("no cube with core points in this cut")
        for k in self.FIELDS:
            setattr(self, k, np.concatenate(parts[k]))

    def __len__(self):
        return len(self.sizes)

    def cube(self, i):
        cut = self.cuts[self.cut[i]]
        k = self.local[i]
        s, e = cut.ptr[k], cut.ptr[k + 1]
        point, plot = cut.point[s:e], cut.plot
        pos = (plot.xyz[point] - cut.centre[k]).astype(np.float32)
        return (torch.from_numpy(pos), torch.from_numpy(plot.refl[point].astype(np.float32)),
                torch.from_numpy(plot.label[point].astype(np.float32)), torch.from_numpy(cut.core[s:e]))

    def select(self, idx):
        """The cubes `idx` of these cubes, sharing the plots and cuts."""
        new = copy.copy(self)
        for k in self.FIELDS:
            setattr(new, k, getattr(self, k)[idx])
        return new

    def per_plot(self, limit, seed):
        """The same cubes with at most `limit` per plot, drawn with `seed`; a plot with fewer keeps all."""
        rng = np.random.default_rng(seed)
        keep = []
        for p in np.unique(self.plot_index):
            idx = np.flatnonzero(self.plot_index == p)
            if len(idx) > limit:
                idx = np.sort(rng.choice(idx, size=limit, replace=False))
            keep.append(idx)
        return self.select(np.concatenate(keep))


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
    """Batches of the cubes in `order`, filled up to `budget` points. In training each leaf-rich cube is
    mixed (MIX_PROB) and augmented on the way; validation takes them as they are."""
    donors = {s: np.flatnonzero((cubes.share >= 0.5) & (cubes.site == s)) for s in np.unique(cubes.site)}
    cur, n = [], 0
    for i in order:
        pos, refl, y, core = cubes.cube(i)
        if train:
            # The donor is from the same site: a plot with brightness mixed into one without would
            # mark the wood by its brightness alone.
            d = donors[cubes.site[i]]
            if cubes.share[i] < 0.5 and len(d) and torch.rand(()).item() < MIX_PROB:
                mixed = mix_cubes((pos, refl, y, core), cubes.cube(d[torch.randint(len(d), ()).item()]),
                                  cubes.capacity)
                if mixed is not None:
                    pos, refl, y, core = mixed
            if cubes.plots.site_names[cubes.site[i]] == SYNTHETIC:
                refl = paint(pos, y)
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
    """Draws cubes for an epoch. The draws are split equally between the sites in the cut. Within a site
    each home cell keeps a running mean of its loss, and a cube is drawn with weight
    clip(its cell's mean / mean over the site's seen cells, 1/3, 3). Unseen cells weigh 1. Some epochs
    are uniform within each site."""

    def __init__(self, plots, draws):
        self.home_site = plots.home_site
        self.n_sites = len(plots.site_names)
        self.memory = torch.full((plots.n_home,), float('nan'), dtype=torch.float64)
        self.draws = draws

    def draw(self, cubes, uniform, rng):
        mem = self.memory.numpy()
        seen = np.isfinite(mem)
        count = np.bincount(self.home_site[seen], minlength=self.n_sites)
        total = np.bincount(self.home_site[seen], weights=mem[seen], minlength=self.n_sites)
        site_mean = np.where(count > 0, total / np.maximum(count, 1), np.nan)
        cell = mem[cubes.home]
        if uniform:
            w = np.ones(len(cubes))
        else:
            w = np.where(np.isnan(cell), 1.0, np.clip(cell / site_mean[cubes.site], WEIGHT_MIN, WEIGHT_MAX))
        sites = np.unique(cubes.site)
        quota = np.full(len(sites), self.draws // len(sites))
        quota[rng.permutation(len(sites))[:self.draws % len(sites)]] += 1
        picks = []
        for s, q in zip(sites, quota):
            idx = np.flatnonzero(cubes.site == s)
            picks.append(rng.choice(idx, size=q, p=w[idx] / w[idx].sum()))
        return rng.permutation(np.concatenate(picks))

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
