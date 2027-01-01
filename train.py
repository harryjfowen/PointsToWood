"""Train PointsToWood on the plots in data/train and data/val (labelled) and data/eval (optional)."""
import argparse
import os

import torch

from src.model import PointsToWood
from src.trainer import Config, Trainer, SEED

ROOT = os.path.dirname(os.path.abspath(__file__))
WIDTH = 128


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--name', default='ptw3', help='run name: model/<name>.pth and results/<name>/')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--cubes', type=int, default=4000, help='cubes drawn per epoch')
    ap.add_argument('--points', type=int, default=32768, help='points per batch')
    ap.add_argument('--accumulate', type=int, default=8, help='batches per optimiser step')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--resume', action='store_true', help='continue from model/<name>-last.pth')
    ap.add_argument('--wandb', action='store_true')
    a = ap.parse_args()
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision('high')
    cfg = Config(name=a.name, root=ROOT, epochs=a.epochs, cubes=a.cubes, points=a.points, accumulate=a.accumulate,
                 lr=a.lr, width=WIDTH, wandb=a.wandb)
    Trainer(cfg, PointsToWood(WIDTH), resume=a.resume).fit()


if __name__ == '__main__':
    main()
