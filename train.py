"""Train PointsToWood on the plots in data/train and data/val (labelled) and data/eval (optional)."""
import argparse
import os

import torch

from src.model import PointsToWood
from src.trainer import Config, Trainer, SEED, TARGET_STEP_POINTS, auto_batch

ROOT = os.path.dirname(os.path.abspath(__file__))
WIDTH = 128


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--name', default='ptw3', help='run name: model/<name>.pth and results/<name>/')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--cubes', type=int, default=4000, help='cubes drawn per epoch')
    ap.add_argument('--points', type=int, default=None,
                    help='points per batch (default: auto-sized to ~68%% of GPU VRAM; cubes stay capped at 32768)')
    ap.add_argument('--accumulate', type=int, default=None,
                    help='batches per optimiser step (default: auto-scaled to keep ~262k points/step)')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--no-compile', action='store_true', help='disable torch.compile on residual Blocks')
    ap.add_argument('--resume', action='store_true', help='continue from model/<name>-last.pth')
    ap.add_argument('--wandb', action='store_true')
    a = ap.parse_args()
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    auto_pts, auto_acc = auto_batch(device)
    points = auto_pts if a.points is None else a.points
    accumulate = (auto_acc if a.points is None else max(1, round(TARGET_STEP_POINTS / points))) \
        if a.accumulate is None else a.accumulate
    use_compile = (not a.no_compile) and (device.type == 'cuda')
    print(f"device={device.type} points={points} accumulate={accumulate} "
          f"(~{points * accumulate:,} pts/step) compile={use_compile}", flush=True)
    cfg = Config(name=a.name, root=ROOT, epochs=a.epochs, cubes=a.cubes, points=points, accumulate=accumulate,
                 lr=a.lr, width=WIDTH, wandb=a.wandb, compile=use_compile)
    Trainer(cfg, PointsToWood(WIDTH), resume=a.resume).fit()


if __name__ == '__main__':
    main()
