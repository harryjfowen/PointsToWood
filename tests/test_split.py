"""Tests of split_library.py on a small made-up library."""
import csv
import os
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import split_library as split
from src.io import load_file, save_file

TREE_PLOTS = ('aus_oc', 'aus_dro', 'aus_rc', 'cameroon_full', 'huashu_sjf', 'huashu_whz')
SITES = {'aus_oc': 'aus', 'aus_dro': 'aus', 'aus_rc': 'aus', 'china02': 'chi', 'china01': 'chi', 'evo5': 'evo',
         'evo3': 'evo', 'fin18': 'fin', 'fin27': 'fin', 'ger04': 'ger', 'ger08': 'ger', 'ger09': 'ger', 'ger07': 'ger',
         'huashu_whz': 'huashu', 'huashu_sjf': 'huashu', 'pol15': 'pol', 'pol24': 'pol', 'scholar': 'bl', 'larch': 'bl',
         'spa04': 'spa', 'spa06': 'spa', 'spa01e': 'spa', 'cameroon_full': 'cam'}


def _library(folder):
    os.makedirs(folder)
    rng = np.random.default_rng(0)
    names = list(SITES) + split.SYNTHETIC + ['borEasy30']
    with open(os.path.join(folder, 'metadata.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['name', 'synthetic', 'site', 'whole', 'brightness'])
        w.writerows([n, str(n.startswith('bor')), SITES.get(n, 'boreal3d'),
                     'plot rebuilt from single trees' if n in TREE_PLOTS else
                     'single tree' if n.startswith('ger') else 'plot', 'none'] for n in names)
    for n in names:
        tree = np.arange(4000) % 20
        points = pd.DataFrame(rng.normal(size=(4000, 3)), columns=list('xyz'))
        points['y'] += tree   # trees in a row, crowns overlapping
        points['label'], points['id'] = rng.integers(0, 2, 4000), tree
        save_file(os.path.join(folder, n + '.ply'), points)


def _run(library, out, *more):
    return subprocess.run([sys.executable, os.path.join(ROOT, 'split_library.py'), library, '--out', out, *more],
                          capture_output=True, text=True)


def test_split(tmp_path):
    library, out = str(tmp_path / 'library'), str(tmp_path / 'data')
    _library(library)
    done = _run(library, out)
    assert done.returncode == 0, done.stderr
    found = {part: {os.path.splitext(f)[0]: os.path.join(d, f) for d, _, files in os.walk(os.path.join(out, part))
                    for f in files} for part in ('train', 'val', 'eval')}

    # Every real site is in all three parts; whole plots are in one part only; the left-out ones in none.
    sites = {part: {os.path.basename(os.path.dirname(p)) for p in files.values()} for part, files in found.items()}
    assert sites['eval'] == sites['val'] == set(SITES.values())
    assert sites['train'] == set(SITES.values()) | {'boreal3d'}
    cut = [n for n in SITES if not n.startswith('ger') and n not in split.NEW + split.NEVER]
    for n in SITES:
        places = sum(n in files for files in found.values())
        assert places == (3 if n in cut else 0 if n in split.NEVER else 1), n
    assert all(n in found['eval'] for n in split.NEW)
    assert 'borEasy30' not in found['train'] and set(split.SYNTHETIC) <= set(found['train'])

    # Cut plots: every point kept exactly once, the shares as asked, val and eval at opposite ends, and no
    # tree in two parts where the plot was put together from single trees.
    for n in cut:
        parts = {part: load_file(found[part][n]) for part in found}
        whole = load_file(os.path.join(library, n + '.ply'))
        order = list('xyz')
        assert pd.concat(parts.values()).sort_values(order).reset_index(drop=True).equals(
            whole.sort_values(order).reset_index(drop=True))
        for part, share in split.STRIPS.items():
            assert abs(len(parts[part]) / len(whole) - share) < 0.06, (n, part)
        if n in TREE_PLOTS:
            trees = [set(p['id']) for p in parts.values()]
            assert sum(map(len, trees)) == len(set.union(*trees)) == 20
        else:   # val and eval lie at opposite ends: some direction has val, train and eval in this order
            ends = [{k: p['x'] * np.cos(a) + p['y'] * np.sin(a) for k, p in parts.items()}
                    for a in np.arange(24) * np.pi / 12]
            assert any(e['val'].max() <= e['train'].min() and e['train'].max() <= e['eval'].min() for e in ends)

    again = _run(library, out)
    assert again.returncode != 0 and 'not empty' in again.stderr

    # --final: nothing in eval; the plots that were whole in eval are treated like all the others.
    last = str(tmp_path / 'final')
    done = _run(library, last, '--final')
    assert done.returncode == 0, done.stderr
    plots = {part: {f for _, _, files in os.walk(os.path.join(last, part)) for f in files}
             for part in ('train', 'val', 'eval')}
    assert not plots['eval'] and plots['val'] == {n + '.ply' for n in [*found['val'], 'pol15', 'huashu_whz']}
    assert plots['train'] == {n + '.ply' for n in list(found['train']) + split.NEW}


def test_cut_is_turned_to_the_usual_share_of_wood():
    """A square plot with trunks along the two sides across x: a cut across y must be chosen."""
    rng = np.random.default_rng(1)
    x, y = rng.uniform(0, 10, (2, 20000))
    wood = ((x < 1) | (x > 9)).astype(float)
    angle, val_end, eval_start = split.place_cut(x, y, np.ones(20000), wood, split.STRIPS)
    along = x * np.cos(angle) + y * np.sin(angle)
    for mine, share in ((along < val_end, 0.10), (along > eval_start, 0.15)):
        assert abs(mine.mean() - share) < 0.01 and abs(wood[mine].mean() / wood.mean() - 1) < 0.2
