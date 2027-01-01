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

SITES = {'aus_oc': 'aus', 'aus_dro': 'aus', 'aus_rc': 'aus', 'china02': 'chi', 'china01': 'chi', 'evo5': 'evo',
         'evo1': 'evo', 'fin18': 'fin', 'fin04': 'fin', 'ger04': 'ger', 'ger08': 'ger', 'ger09': 'ger', 'ger07': 'ger',
         'huashu_whz': 'huashu', 'huashu_sjf': 'huashu', 'pol15': 'pol', 'pol24': 'pol', 'scholar': 'bl', 'larch': 'bl',
         'spa04': 'spa', 'spa01': 'spa', 'spa01e': 'spa', 'cameroon_full': 'cam'}


def _library(folder):
    os.makedirs(folder)
    rng = np.random.default_rng(0)
    names = list(SITES) + split.SYNTHETIC + ['borEasy30']
    with open(os.path.join(folder, 'metadata.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['name', 'synthetic', 'site', 'brightness'])
        w.writerows([n, str(n.startswith('bor')), SITES.get(n, 'boreal3d'), 'none'] for n in names)
    for n in names:
        points = pd.DataFrame(rng.normal(size=(400, 3)), columns=list('xyz'))
        points['label'], points['id'] = rng.integers(0, 2, 400), np.arange(400) % 20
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

    # Every real site is in eval and in train; whole plots are in one part only; the left-out ones in none.
    sites = {part: {os.path.basename(os.path.dirname(p)) for p in files.values()} for part, files in found.items()}
    assert sites['eval'] == set(SITES.values()) and sites['train'] == set(SITES.values()) | {'boreal3d'}
    for n in SITES:
        places = sum(n in files for files in found.values())
        assert places == (1 + len(split.TREES[n]) if n in split.TREES else 0 if n in split.NEVER else 1), n
    assert 'borEasy30' not in found['train'] and set(split.SYNTHETIC) <= set(found['train'])

    # Divided plots: no tree in two parts, every point kept exactly once.
    for n, shares in split.TREES.items():
        parts = [load_file(found[part][n]) for part in ['train', *shares]]
        trees = [set(p['id']) for p in parts]
        assert sum(map(len, trees)) == len(set.union(*trees)) == 20
        whole = load_file(os.path.join(library, n + '.ply'))
        order = list('xyz')
        assert pd.concat(parts).sort_values(order).reset_index(drop=True).equals(
            whole.sort_values(order).reset_index(drop=True))

    again = _run(library, out)
    assert again.returncode != 0 and 'not empty' in again.stderr

    # --final: nothing in eval, the same val, and all the rest in train.
    last = str(tmp_path / 'final')
    done = _run(library, last, '--final')
    assert done.returncode == 0, done.stderr
    plots = {part: {f for _, _, files in os.walk(os.path.join(last, part)) for f in files}
             for part in ('train', 'val', 'eval')}
    assert not plots['eval'] and plots['val'] == {n + '.ply' for n in found['val']}
    assert plots['train'] == {n + '.ply' for n in list(found['train']) + split.EVAL}
