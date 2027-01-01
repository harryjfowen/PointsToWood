"""Training cubes: 2 m cubes cut from PLY plots at a new random offset every epoch, loss-weighted
sampling of the cubes within each site, and batches filled up to a point budget."""
from concurrent.futures import ThreadPoolExecutor
import copy
import os
import queue
import threading
import time

import numpy as np
import torch

from src.stream import read_plot, cut_cubes, CORE, SPACING
from src.augment import augment_cube, mix_cubes, paint, MIX_PROB

CACHE_EXT = '.ptw.npz'
SYNTHETIC = 'boreal3d'          # the site whose plots get made-up reflectance in training
MEMORY = 0.7                    # running means of a home cell's scores
IMPROVED = 0.95                 # a home cell improves when its error falls below this share of its lowest
PATIENCE = 10                   # epochs seen without improving that halve a home cell's extra share
WEIGHT_MIN, WEIGHT_MAX = 1 / 3, 3.0
DONE = object()


def _plot_stem(path):
    name = os.path.basename(path)
    return name[:-len(CACHE_EXT)] if name.endswith(CACHE_EXT) else os.path.splitext(name)[0]


def _home_cells(cell):
    """Unique 2 m home cells (lexicographic order) and inverse index per point via 1D int64 keys."""
    if len(cell) == 0:
        return np.zeros((0, 3), np.int32), np.zeros(0, np.int32)
    hc = cell // CORE
    lo = hc.min(axis=0)
    d = (hc - lo).astype(np.int64)
    if int(d.max()) < (1 << 20):
        key = (d[:, 0] << 40) | (d[:, 1] << 20) | d[:, 2]
        uniq, inv = np.unique(key, return_inverse=True)
        home = np.column_stack([uniq >> 40, (uniq >> 20) & 0xFFFFF, uniq & 0xFFFFF]).astype(np.int32) + lo
        return home, inv.astype(np.int32)
    home, inv = np.unique(hc, axis=0, return_inverse=True)
    return home.astype(np.int32), inv.reshape(-1).astype(np.int32)


class Plot:
    """One plot in memory: thinned cells with xyz, reflectance and label, plus its 2 m home cells.
    Loads directly from a .ptw.npz cache when present and fresh; writes one beside each .ply on miss."""

    def __init__(self, path, labelled, site):
        self.name = _plot_stem(path)
        self.site = site
        self.from_cache = False
        cache = path if path.endswith(CACHE_EXT) else os.path.splitext(path)[0] + CACHE_EXT
        use_cache = path.endswith(CACHE_EXT) or (
            os.path.isfile(cache) and os.path.getmtime(cache) >= os.path.getmtime(os.path.realpath(path)))
        if use_cache:
            try:
                with np.load(cache) as z:
                    has_label = bool(z['has_label'])
                    if labelled and not has_label:
                        raise ValueError(f"{path} has no label column; training and validation plots need labels")
                    self.cell, self.xyz, self.refl, self.label = z['cell'], z['xyz'], z['refl'], z['label']
                    self.home_cells, self.home_inv = z['home_cells'], z['home_inv']
                self.from_cache = True
            except ValueError:
                raise
            except Exception:
                if path.endswith(CACHE_EXT):
                    raise
                use_cache = False
        if not use_cache:
            p = read_plot(path, no_refl=False)
            label = p['label']
            has_label = label is not None
            if not has_label:
                if labelled:
                    raise ValueError(f"{path} has no label column; training and validation plots need labels")
                label = np.zeros(len(p['cell']), np.float32)
            self.cell, self.xyz, self.refl, self.label = p['cell'], p['xyz'], p['refl'], label
            self.home_cells, self.home_inv = _home_cells(self.cell)
            tmp = f"{cache}.{os.getpid()}.{threading.get_ident()}.tmp.npz"
            try:
                np.savez(tmp, cell=self.cell, xyz=self.xyz, refl=self.refl, label=self.label,
                         home_cells=self.home_cells, home_inv=self.home_inv, has_label=np.bool_(has_label))
                os.replace(tmp, cache)
            except OSError:
                if os.path.exists(tmp):
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass
        self.bright = bool(self.refl.size and self.refl.min() < self.refl.max())
        self.home_offset = 0  # set by Plots: first global id of this plot's home cells


class Plots:
    """All plots of one split. Home cells get global ids, so the sampler memory is one array. `sites`
    names the site of each plot; by default every plot is a site of its own."""

    def __init__(self, paths, labelled, sites=None):
        t0 = time.time()
        sites = [_plot_stem(p) for p in paths] if sites is None else list(sites)
        self.site_names = list(dict.fromkeys(sites))
        index = {name: i for i, name in enumerate(self.site_names)}
        args = [(path, labelled, index[site]) for path, site in zip(paths, sites)]
        workers = min(len(args), 4)
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                self.plots = list(pool.map(lambda a: Plot(*a), args))
        else:
            self.plots = [Plot(*a) for a in args]
        if len(self.plots) >= 4:
            cached = sum(p.from_cache for p in self.plots)
            print(f"loaded {len(self.plots)} plots in {time.time() - t0:.1f}s ({cached} cached)", flush=True)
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


def _cut_one(index, plot, offset, capacity):
    """Cut one plot into cubes at `offset`; returns (_Cut, field dict) or None if empty."""
    point, ptr, is_core, box = cut_cubes(plot.cell, offset=tuple(int(v) for v in offset), capacity=capacity)
    counts = np.diff(ptr).astype(np.int64)
    if len(counts) == 0:
        return None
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
        return None
    kept = keep[cube]
    local = np.cumsum(keep) - 1              # index of each kept cube within this plot's cut
    sizes = counts[keep]
    centre = (box[keep, 0::2] + box[keep, 1::2]) / 2.0 * SPACING
    share = np.bincount(local[cube[kept]], weights=plot.label[point[kept]], minlength=len(sizes)) / sizes
    cut_obj = _Cut(plot, point[kept].astype(np.int32), np.concatenate([[0], np.cumsum(sizes)]), core[kept], centre)
    n = len(sizes)
    return cut_obj, {
        'sizes': sizes,
        'home': home[keep] + plot.home_offset,
        'share': share,
        'site': np.full(n, plot.site, np.int32),
        'bright': np.full(n, plot.bright),
        'plot_index': np.full(n, index, np.int32),
        'local': np.arange(n, dtype=np.int32),
    }


class Cubes:
    """The cubes of the plots at one cut. Nothing is copied from the plots: each plot keeps index
    arrays, and cube(i) builds one cube's tensors. Each cube holds at most `capacity` points. Per cube:
    size, home cell, wood share, site, plot reflectance flag (bright), and where its cut is."""

    FIELDS = ('sizes', 'home', 'share', 'site', 'bright', 'plot_index', 'cut', 'local')

    def __init__(self, plots, offsets, capacity):
        self.plots, self.capacity = plots, capacity
        self.cuts = []
        parts = {k: [] for k in self.FIELDS}
        jobs = [(index, plot, offset, capacity) for index, (plot, offset) in enumerate(zip(plots.plots, offsets))]
        workers = min(len(jobs), os.cpu_count() or 1, 12)
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(lambda j: _cut_one(*j), jobs))
        else:
            results = [_cut_one(*j) for j in jobs]
        for res in results:
            if res is None:
                continue
            cut_obj, fields = res
            cut_idx = len(self.cuts)
            self.cuts.append(cut_obj)
            for k, v in fields.items():
                parts[k].append(v)
            parts['cut'].append(np.full(len(fields['sizes']), cut_idx, np.int32))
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
        home = cubes.home[i]
        if train:
            # The donor is from the same site: a plot with brightness mixed into one without would
            # mark the wood by its brightness alone.
            d = donors[cubes.site[i]]
            if cubes.share[i] < 0.5 and len(d) and torch.rand(()).item() < MIX_PROB:
                mixed = mix_cubes((pos, refl, y, core), cubes.cube(d[torch.randint(len(d), ()).item()]),
                                  cubes.capacity)
                if mixed is not None:
                    pos, refl, y, core = mixed
                    home = -1
            if cubes.plots.site_names[cubes.site[i]] == SYNTHETIC:
                refl = paint(pos, y)
            pos, refl, y, core, fair = augment_cube(pos, refl, y, core)
            home = home if fair else -1     # -1: says nothing about its place, so the sampler skips it
        if cur and n + len(pos) > budget:
            batch = _pack(cur)
            yield batch.pin() if pin else batch
            cur, n = [], 0
        cur.append((pos, refl, y, core, home))
        n += len(pos)
    if cur:
        batch = _pack(cur)
        yield batch.pin() if pin else batch


def near_miss(chance):
    """How much a point deserves another look, from the probability given to its right answer: 1 at 0.4, where
    the network almost has it; little where it is right already; and little where it is confidently wrong,
    which is mostly a wrong label (0.05 at a probability of 0.01)."""
    return chance * (1 - chance) ** 1.5 / (0.4 * 0.6 ** 1.5)


class Sampler:
    """Draws the cubes of an epoch: the same number from every site, and no cube twice unless a site has too
    few. Within a site, places (2 m home cells) full of near misses are drawn up to three times as often as
    the average place, the others down to a third. A place that stops improving loses that extra share: its
    labels are probably wrong or cannot be told from the points.

    memory holds four rows per home cell: running mean of the near-miss score, running mean of the error
    (1 - probability of the right answer), the lowest error so far, and the epochs seen since it last fell."""

    def __init__(self, plots, draws):
        self.home_site = plots.home_site
        self.n_sites = len(plots.site_names)
        self.memory = torch.full((4, plots.n_home), float('nan'), dtype=torch.float64)
        self.draws = draws

    def weights(self, cubes):
        near, _, _, stuck = self.memory.numpy()
        seen = np.isfinite(near)
        count = np.bincount(self.home_site[seen], minlength=self.n_sites)
        total = np.bincount(self.home_site[seen], weights=near[seen], minlength=self.n_sites)
        site_mean = np.maximum(total / np.maximum(count, 1), 1e-12)
        w = np.clip(near / site_mean[self.home_site], WEIGHT_MIN, WEIGHT_MAX)
        w = np.where(w > 1, 1 + (w - 1) * 0.5 ** (stuck / PATIENCE), w)
        return np.where(seen, w, 1.0)[cubes.home]

    def draw(self, cubes, uniform, rng):
        w = np.ones(len(cubes)) if uniform else self.weights(cubes)
        sites = np.unique(cubes.site)
        quota = np.full(len(sites), self.draws // len(sites))
        quota[rng.permutation(len(sites))[:self.draws % len(sites)]] += 1
        picks = []
        for s, q in zip(sites, quota):
            idx = np.flatnonzero(cubes.site == s)
            picks += [idx] * (q // len(idx))    # a small site: every cube, as often as it goes
            picks.append(rng.choice(idx, size=q % len(idx), p=w[idx] / w[idx].sum(), replace=False))
        return rng.permutation(np.concatenate(picks))

    def update(self, near, error, counts):
        """Sums of both scores over this epoch's cubes, and the number of cubes, per home cell."""
        seen = counts > 0
        old = self.memory[:, seen]
        new = torch.stack([near[seen], error[seen]]) / counts[seen]
        fresh = torch.isnan(old[0])
        mean = torch.where(fresh, new, MEMORY * old[:2] + (1 - MEMORY) * new)
        better = fresh | (mean[1] < IMPROVED * old[2])
        self.memory[:, seen] = torch.stack([mean[0], mean[1], torch.where(better, mean[1], old[2]),
                                            torch.where(better, 0.0, old[3] + 1)])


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
