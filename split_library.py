"""Sort a library of labelled plots into data/train, data/val and data/eval, one sub-folder per site.

    python split_library.py path/to/library

The library holds one PLY per plot and metadata.csv (columns: name, site, synthetic, brightness, points).
Whole plots are held out, never parts of one, so that no tree is both learned and scored. Nothing is
copied: the folders hold links to the library. The one exception is TREES, plots that are the only one
of their site: some of their trees are held out, and the two parts are written as new files.
"""
import argparse
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))

# Chooses the best epoch. One plot of each kind of scan that decides the design.
VAL = ['fin04', 'pol24', 'ger08', 'evo3']
# Looked at and scored, never used to choose anything. Every real site of the library is here.
EVAL = ['fin18', 'pol15', 'spa04', 'evo5', 'ger04', 'ger09', 'huashu_whz', 'aus_oc', 'china02', 'scholar']
# Trees held out for eval from a site's only plot: plot -> share of its trees.
TREES = {'cameroon_full': 0.2}
# Not used: labels reversed.
NEVER = ['spa01e']
# Synthetic plots repeat the same trees, so a few of each kind are enough. They only train.
SYNTHETIC = [f'bor{kind}{i}' for kind in ('Easy', 'Medium', 'TwoLayer') for i in (1, 2, 3, 4)]

BLOCK = 4_000_000   # points copied at a time when a plot is divided by trees


def choose(rows):
    """The split of every plot: 'train', 'val', 'eval', 'trees' (divided) or None (left out)."""
    split = {}
    for row in rows:
        name = row['name']
        if name in NEVER:
            split[name] = None
        elif row['synthetic'] == 'True':
            split[name] = 'train' if name in SYNTHETIC else None
        else:
            split[name] = ('val' if name in VAL else 'eval' if name in EVAL else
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


def divide_by_trees(path, share, train_path, eval_path):
    """Write the points of a fixed random share of the trees (column id) to eval_path, the rest to
    train_path. Returns the number of trees in each."""
    lines, dtype, start = read_header(path)
    if 'id' not in dtype.names:
        sys.exit(f'{path}: no id column, so its trees cannot be told apart. Take it out of TREES.')
    points = np.memmap(path, dtype=dtype, mode='r', offset=start)
    blocks = [slice(i, i + BLOCK) for i in range(0, len(points), BLOCK)]
    trees = np.unique(np.concatenate([np.unique(points['id'][b]) for b in blocks]))
    if len(trees) < 5:
        sys.exit(f'{path}: only {len(trees)} different values in the id column. Take it out of TREES.')
    held = np.random.default_rng(0).permutation(trees)[:max(1, round(share * len(trees)))]
    for out, want in ((train_path, False), (eval_path, True)):
        count = sum(int((np.isin(points['id'][b], held) == want).sum()) for b in blocks)
        with open(out + '.part', 'wb') as f:
            for line in lines:
                f.write(b'element vertex %d\n' % count if line.startswith(b'element vertex') else line)
            for b in blocks:
                part = points[b]
                f.write(part[np.isin(part['id'], held) == want].tobytes())
        os.replace(out + '.part', out)
    return len(trees) - len(held), len(held)


def main():
    ap = argparse.ArgumentParser(description='Sort a plot library into data/train, data/val and data/eval.')
    ap.add_argument('library', help='folder with the plots and metadata.csv')
    ap.add_argument('--out', default=os.path.join(ROOT, 'data'), help='where the three folders go (default data/)')
    args = ap.parse_args()

    library = os.path.abspath(args.library)
    with open(os.path.join(library, 'metadata.csv'), newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    split = choose(rows)
    missing = [n for n in VAL + EVAL + list(TREES) if n not in split]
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
        for p in ('train', 'eval') if part == 'trees' else (part,):
            os.makedirs(os.path.dirname(path[p]), exist_ok=True)
        cell = table.setdefault((site, 'no' if row['brightness'] == 'none' else 'yes'),
                                {'train': [], 'val': [], 'eval': []})
        if part == 'trees':
            print(f'dividing {name} by trees ...', flush=True)
            n_train, n_eval = divide_by_trees(source, TREES[name], path['train'], path['eval'])
            cell['train'].append(f'{name} ({n_train} trees)')
            cell['eval'].append(f'{name} ({n_eval} trees)')
        else:
            os.symlink(source, path[part])
            cell[part].append(name)

    print(f"{'site':<10}{'brightness':<12}{'train':>6}{'val':>5}{'eval':>6}   held out")
    for (site, bright), cell in sorted(table.items()):
        print(f"{site:<10}{bright:<12}{len(cell['train']):>6}{len(cell['val']):>5}{len(cell['eval']):>6}   "
              + ', '.join(cell['val'] + cell['eval']))


if __name__ == '__main__':
    main()
