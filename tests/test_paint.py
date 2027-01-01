"""Tests of the made-up reflectance of synthetic trees."""
import math
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.augment import paint
from src.data import SYNTHETIC, Cubes, Plots, iter_batches
from src.io import save_file


def _auc(a, b):
    b = b.sort()[0]
    return (torch.searchsorted(b, a).double().mean() / len(b)).item()


def test_paint():
    torch.manual_seed(0)
    pos = torch.rand(6000, 3) * 2 - 1
    label = (pos[:, 0] > 0.5).float()
    scores = []
    for _ in range(60):
        refl = paint(pos, label)
        assert refl.shape == label.shape and refl.dtype == torch.float32
        assert torch.isfinite(refl).all() and refl.abs().max() <= 1
        scores.append(_auc(refl[label > 0.5], refl[label < 0.5]))
    scores = torch.tensor(scores)
    # Wood is brighter on the whole, never cleanly so, and no two cubes are alike.
    assert 0.48 < scores.min() and scores.max() < 0.97 and 0.65 < scores.mean() < 0.85 and scores.std() > 0.04


def test_one_class():
    pos = torch.rand(500, 3)
    for label in (torch.zeros(500), torch.ones(500)):
        refl = paint(pos, label)
        assert torch.isfinite(refl).all() and refl.std() > 0.1
    assert math.isfinite(paint(pos[:1], torch.ones(1)).item())


def test_only_synthetic_training_cubes_are_painted(tmp_path):
    rng = np.random.default_rng(0)
    paths = []
    for name in ('synthetic', 'real'):
        points = pd.DataFrame(rng.uniform(0, 3, (20000, 3)), columns=list('xyz'))
        points['label'] = (points['x'] > 2).astype(int)
        paths.append(str(tmp_path / (name + '.ply')))
        save_file(paths[-1], points)
    plots = Plots(paths, labelled=True, sites=[SYNTHETIC, 'aus'])
    cubes = Cubes(plots, np.zeros((2, 3), np.int64), 32768)
    for train in (True, False):
        varied = {SYNTHETIC: False, 'aus': False}
        for i in np.repeat(np.arange(len(cubes)), 5):
            refl = next(iter_batches(cubes, [i], 10 ** 9, train=train)).reflectance
            varied[plots.site_names[cubes.site[i]]] |= bool(refl.max() > refl.min())
        assert varied == {SYNTHETIC: train, 'aus': False}
