"""Sort a library of labelled plots into data/train, data/val and data/eval, one sub-folder per site.

    python split_library.py path/to/library

The library holds one PLY per plot and metadata.csv (columns: name, site, synthetic, whole, brightness).

Every block of forest is cut into three: a strip from one end for val, a strip from the other end for eval,
and all between them for train. So training, val and eval all see every forest. A few plots go to eval whole
(NEW): the strips show how well a known forest is learned, and only these show how the network does in a
forest it has never seen. Val picks the best epoch; eval chooses nothing.

    python split_library.py path/to/library --final

puts the eval strips and plots into train as well, for the model to release once the recipe is settled. It
cannot be tested fairly any more: its scores are those of the same recipe trained without --final.

Plots that are not cut are links to the library; the parts of the others are new files. A plot that was put
together from single trees is cut between its trees, so that no tree is in two parts. In a small plot one strip can be
all leaf or all trunk, so each plot is cut in the direction that gives both strips its usual share of wood.
"""
import argparse
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))

# Kept whole for eval: a Polish plot, a planted species of its own, a pine and a beech.
NEW = ['pol15', 'huashu_whz', 'ger04', 'ger09']
VAL = ['ger08']   # Germany has single trees, which are not cut: a spruce, its twigs buried in needles
STRIPS = {'val': 0.10, 'eval': 0.15}   # shares of every other block of forest
NEVER = ['spa01e']   # its labels follow brightness alone
# Synthetic plots repeat the same trees, so a few of each kind are enough. They only train.
SYNTHETIC = [f'bor{kind}{i}' for kind in ('Easy', 'Medium', 'TwoLayer') for i in (1, 2, 3, 4)]

CHUNK = 4_000_000   # points read at a time when a plot is cut


def choose(rows, final):
    """The split of every plot: 'train', 'val', 'eval', 'cut' or None (left out)."""
    split = {}
    for row in rows:
        name = row['name']
        if name in NEVER or (row['synthetic'] == 'True' and name not in SYNTHETIC):
            split[name] = None
        elif name in VAL:
            split[name] = 'val'
        elif name in NEW and not final:
            split[name] = 'eval'
        elif row['synthetic'] == 'True' or row['whole'] == 'single tree':
            split[name] = 'train'
        else:
            split[name] = 'cut'
    return split


def read_header(path):
    """Header lines of a binary PLY, its record type and the byte at which the points start."""
    from src.io import PLY_TYPES
    with open(path, 'rb') as f:
        lines = []
        while not lines or lines[-1].strip() != b'end_header':
            lines.append(f.readline())
            if not lines[-1]:
                sys.exit(f'{path}: no PLY header')
        start = f.tell()
    words = [line.split() for line in lines]
    if [b'format', b'binary_little_endian', b'1.0'] not in words:
        sys.exit(f'{path}: only binary little-endian PLY can be divided by trees')
    fields = [(w[2].decode(), '<' + PLY_TYPES[w[1].decode()]) for w in words if w[:1] == [b'property']]
    return lines, np.dtype(fields), start


def place_cut(x, y, size, wood, shares):
    """The direction of the cut and the two places along it where val ends and eval starts. Of 24 directions
    it takes the one where both parts are closest to the plot in their share of wood, and to the asked size.
    x, y, size and wood: position, number of points and of wood points of each tree, or of single points."""
    low, high = shares.get('val', 0), 1 - shares.get('eval', 0)
    best = None
    for angle in np.arange(24) * np.pi / 12:
        along = x * np.cos(angle) + y * np.sin(angle)
        order = np.argsort(along)
        before = (np.cumsum(size[order]) - size[order] / 2) / size.sum()
        n_val = max(1, int((before < low).sum())) if 'val' in shares else 0
        n_eval = max(1, int((before > high).sum())) if 'eval' in shares else 0
        parts = {'val': order[:n_val], 'eval': order[len(order) - n_eval:]}
        cost = 0
        for part, share in shares.items():
            mine = parts[part]
            got = (wood[mine].sum() + 1) / size[mine].sum() / ((wood.sum() + 1) / size.sum())
            cost += abs(np.log(got)) + abs(np.log(size[mine].sum() / size.sum() / share))
        if best is None or cost < best[0]:
            ends = np.concatenate([[-np.inf], along[order], [np.inf]])
            best = (cost, angle, (ends[n_val] + ends[n_val + 1]) / 2,
                    (ends[len(order) - n_eval] + ends[len(order) - n_eval + 1]) / 2)
    return best[1:]


def cut_plot(path, shares, by_trees, out):
    """Cut a plot twice, straight across, and write the parts to out['val'], out['eval'] and out['train'].
    by_trees: whole trees (column id) go to the side where their middle lies. Returns the share of the
    points in each part."""
    lines, dtype, start = read_header(path)
    points = np.memmap(path, dtype=dtype, mode='r', offset=start)
    chunks = [slice(i, i + CHUNK) for i in range(0, len(points), CHUNK)]

    if by_trees:
        trees = np.unique(np.concatenate([np.unique(points['id'][c]) for c in chunks]))
        if len(trees) < 10:
            print(f'  only {len(trees)} tree numbers in the id column: cut straight through the trees')
            by_trees = False
    if by_trees:
        sums = np.zeros((4, len(trees)))            # points, wood points, sum of x, sum of y
        for c in chunks:
            tree = np.searchsorted(trees, points['id'][c])
            for row, name in zip(sums, (None, 'label', 'x', 'y')):
                row += np.bincount(tree, minlength=len(trees),
                                   weights=None if name is None else points[name][c].astype(np.float64))
        size, wood, x, y = sums[0], sums[1], sums[2] / sums[0], sums[3] / sums[0]
    else:
        some = points[::1 + len(points) // 1_000_000]   # a sample is enough to place the cuts
        size, wood = np.ones(len(some)), some['label'].astype(np.float64)
        x, y = some['x'].astype(np.float64), some['y'].astype(np.float64)
    angle, val_end, eval_start = place_cut(x, y, size, wood, shares)

    def part_of(c):
        """For each point of a chunk: in val, in eval."""
        if by_trees:
            tree = np.searchsorted(trees, points['id'][c])
            along = (x * np.cos(angle) + y * np.sin(angle))[tree]
        else:
            along = points['x'][c].astype(np.float64) * np.cos(angle) + points['y'][c] * np.sin(angle)
        return along < val_end, along > eval_start

    files = {part: open(out[part] + '.part', 'wb') for part in ('train', *shares)}
    counts = dict.fromkeys(files, 0)
    for c in chunks:
        val, evaluation = part_of(c)
        for part, mine in (('train', ~val & ~evaluation), ('val', val), ('eval', evaluation)):
            counts[part] = counts.get(part, 0) + int(mine.sum())
    for part, f in files.items():
        for line in lines:
            f.write(b'element vertex %d\n' % counts[part] if line.startswith(b'element vertex') else line)
    for c in chunks:
        val, evaluation = part_of(c)
        for part, mine in (('train', ~val & ~evaluation), ('val', val), ('eval', evaluation)):
            if part in files:
                files[part].write(points[c][mine].tobytes())
    for part, f in files.items():
        f.close()
        os.replace(f.name, out[part])
    return {part: counts[part] / len(points) for part in files}


def main():
    ap = argparse.ArgumentParser(description='Sort a plot library into data/train, data/val and data/eval.')
    ap.add_argument('library', help='folder with the plots and metadata.csv')
    ap.add_argument('--out', default=os.path.join(ROOT, 'data'), help='where the three folders go (default data/)')
    ap.add_argument('--final', action='store_true', help='no eval: its plots train as well')
    args = ap.parse_args()
    shares = {part: share for part, share in STRIPS.items() if not (args.final and part == 'eval')}

    library = os.path.abspath(args.library)
    with open(os.path.join(library, 'metadata.csv'), newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    split = choose(rows, args.final)
    missing = [n for n in VAL + NEW if n not in split]
    missing += [n for n, s in split.items() if s and not os.path.isfile(os.path.join(library, n + '.ply'))]
    if missing:
        sys.exit('Not in the library: ' + ', '.join(missing))
    for part in ('train', 'val', 'eval'):
        folder = os.path.join(args.out, part)
        if os.path.isdir(folder) and os.listdir(folder):
            sys.exit(f'{folder} is not empty. Empty it first, so that old and new plots do not mix.')

    table = {}
    for row in rows:
        name, site, part = row['name'], row['site'], split[row['name']]
        if part is None:
            continue
        source = os.path.join(library, name + '.ply')
        path = {p: os.path.join(args.out, p, site, name + '.ply') for p in ('train', 'val', 'eval')}
        parts = ['train', *shares] if part == 'cut' else [part]
        for p in parts:
            os.makedirs(os.path.dirname(path[p]), exist_ok=True)
        cell = table.setdefault((site, 'no' if row['brightness'] == 'none' else 'yes'),
                                {'train': [], 'val': [], 'eval': []})
        if part == 'cut':
            print(f'cutting {name} ...', flush=True)
            by_trees = row['whole'] == 'plot rebuilt from single trees'
            for p, share in cut_plot(source, shares, by_trees, path).items():
                cell[p].append(f'{name} ({100 * share:.0f} %)')
        else:
            os.symlink(source, path[part])
            cell[part].append(name)

    print()
    for (site, bright), cell in sorted(table.items()):
        print(f'{site} (brightness: {bright})')
        for part, plots in cell.items():
            print(f"  {part:<6}{', '.join(plots) or '-'}")


if __name__ == '__main__':
    main()
