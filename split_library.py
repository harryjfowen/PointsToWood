"""Sort a library of labelled plots into data/train, data/val and data/eval, one sub-folder per site.

    python split_library.py path/to/library

The library holds one PLY per plot and metadata.csv (columns: name, site, synthetic, brightness).

eval   one whole plot from every real site, never learned from and never used to choose anything.
val    as little as possible, only to pick the best epoch: one tree, and some trees of large plots
       that were put together from single trees.
train  everything else.

    python split_library.py path/to/library --final

puts the eval plots and trees into train as well, for the model to release once the recipe is settled.
It cannot be tested fairly any more: its scores are those of the same recipe trained without --final.

Nothing is copied: the folders hold links to the library. Only the plots in TREES are divided, by whole
trees, and written as new files.
"""
import argparse
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))

# One whole plot per real site; two for Germany, whose plots are single trees (pine and beech).
EVAL = ['aus_oc', 'china02', 'evo5', 'fin18', 'ger04', 'ger09', 'huashu_whz', 'pol15', 'scholar', 'spa04']
VAL = ['ger08']   # spruce, twigs buried in needles
# Shares of the trees (column id) that are held out from plots built from single trees. Cameroon is the
# only plot of its site, so its eval part comes from it too.
TREES = {'cameroon_full': {'val': 0.1, 'eval': 0.2}, 'huashu_sjf': {'val': 0.15}, 'aus_dro': {'val': 0.1}}
NEVER = ['spa01e']   # its labels follow brightness alone
# Synthetic plots repeat the same trees, so a few of each kind are enough. They only train.
SYNTHETIC = [f'bor{kind}{i}' for kind in ('Easy', 'Medium', 'TwoLayer') for i in (1, 2, 3, 4)]

BLOCK = 4_000_000   # points copied at a time when a plot is divided by trees


def choose(rows, final):
    """The split of every plot: 'train', 'val', 'eval', 'trees' (divided) or None (left out)."""
    split = {}
    for row in rows:
        name = row['name']
        if name in NEVER or (row['synthetic'] == 'True' and name not in SYNTHETIC):
            split[name] = None
        else:
            split[name] = ('val' if name in VAL else 'eval' if name in EVAL and not final else
                           'trees' if name in TREES else 'train')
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


def tree_numbers(path):
    """The different values of the id column."""
    _, dtype, start = read_header(path)
    if 'id' not in dtype.names:
        sys.exit(f'{path}: no id column, so its trees cannot be told apart. Take it out of TREES.')
    points = np.memmap(path, dtype=dtype, mode='r', offset=start)
    trees = np.unique(np.concatenate([np.unique(points['id'][i:i + BLOCK]) for i in range(0, len(points), BLOCK)]))
    if len(trees) < 10:
        sys.exit(f'{path}: only {len(trees)} different values in the id column. Take it out of TREES.')
    return trees


def divide_by_trees(path, trees, shares, out):
    """Write the points of a fixed random choice of trees to out['val'] and out['eval'] in the given
    shares, and the rest to out['train']. Returns the number of trees in each part."""
    lines, dtype, start = read_header(path)
    points = np.memmap(path, dtype=dtype, mode='r', offset=start)
    blocks = [slice(i, i + BLOCK) for i in range(0, len(points), BLOCK)]
    left, parts = np.random.default_rng(0).permutation(trees), {}
    for part, share in shares.items():
        n = max(1, round(share * len(trees)))
        parts[part], left = left[:n], left[n:]
    parts['train'] = left
    for part, mine in parts.items():
        count = sum(int(np.isin(points['id'][b], mine).sum()) for b in blocks)
        with open(out[part] + '.part', 'wb') as f:
            for line in lines:
                f.write(b'element vertex %d\n' % count if line.startswith(b'element vertex') else line)
            for b in blocks:
                f.write(points[b][np.isin(points['id'][b], mine)].tobytes())
        os.replace(out[part] + '.part', out[part])
    return {part: len(mine) for part, mine in parts.items()}


def main():
    ap = argparse.ArgumentParser(description='Sort a plot library into data/train, data/val and data/eval.')
    ap.add_argument('library', help='folder with the plots and metadata.csv')
    ap.add_argument('--out', default=os.path.join(ROOT, 'data'), help='where the three folders go (default data/)')
    ap.add_argument('--final', action='store_true', help='no eval: its plots and trees train as well')
    args = ap.parse_args()
    shares = {name: {part: share for part, share in parts.items() if not (args.final and part == 'eval')}
              for name, parts in TREES.items()}

    library = os.path.abspath(args.library)
    with open(os.path.join(library, 'metadata.csv'), newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    split = choose(rows, args.final)
    missing = [n for n in VAL + EVAL + list(TREES) if n not in split]
    missing += [n for n, s in split.items() if s and not os.path.isfile(os.path.join(library, n + '.ply'))]
    if missing:
        sys.exit('Not in the library: ' + ', '.join(missing))
    for part in ('train', 'val', 'eval'):
        folder = os.path.join(args.out, part)
        if os.path.isdir(folder) and os.listdir(folder):
            sys.exit(f'{folder} is not empty. Empty it first, so that old and new plots do not mix.')

    trees = {name: tree_numbers(os.path.join(library, name + '.ply')) for name in TREES}

    table = {}
    for row in rows:
        name, site, part = row['name'], row['site'], split[row['name']]
        if part is None:
            continue
        source = os.path.join(library, name + '.ply')
        path = {p: os.path.join(args.out, p, site, name + '.ply') for p in ('train', 'val', 'eval')}
        parts = ['train', *shares[name]] if part == 'trees' else [part]
        for p in parts:
            os.makedirs(os.path.dirname(path[p]), exist_ok=True)
        cell = table.setdefault((site, 'no' if row['brightness'] == 'none' else 'yes'),
                                {'train': [], 'val': [], 'eval': []})
        if part == 'trees':
            print(f'dividing {name} by trees ...', flush=True)
            for p, n in divide_by_trees(source, trees[name], shares[name], path).items():
                cell[p].append(f'{name} ({n} trees)')
        else:
            os.symlink(source, path[part])
            cell[part].append(name)

    print(f"{'site':<10}{'brightness':<12}{'train':>6}   {'val':<24}eval")
    for (site, bright), cell in sorted(table.items()):
        print(f"{site:<10}{bright:<12}{len(cell['train']):>6}   {', '.join(cell['val']) or '-':<24}"
              f"{', '.join(cell['eval']) or '-'}")


if __name__ == '__main__':
    main()
