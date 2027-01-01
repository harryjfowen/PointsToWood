"""Speed on this machine's GPU: neighbour search, then a training and a prediction step, plain and compiled.

    python tests/speed.py plot.ply          a plot with a label column

torch_cluster's searches are timed too if it is installed; nothing else needs it.
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.conv import LineConv
from src.data import Cubes, Plots, iter_batches
from src.loss import segmentation_loss
from src.model import CELL, RADIUS, RATIO, Block, Up, PointsToWood, grid_cells
from src.neighbours import neighbours
from src.stream import CAP, amp_for

WARM, TIMED = 10, 30


def clock(run, batches, device):
    """Mean milliseconds per call, after a warm-up."""
    for i in range(WARM):
        run(batches[i % len(batches)])
    if device.type == 'cuda':
        torch.cuda.synchronize()
    start = time.perf_counter()
    for i in range(TIMED):
        run(batches[i % len(batches)])
    if device.type == 'cuda':
        torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - start) / TIMED


def search_times(batches, device):
    try:
        from torch_cluster import knn, radius
    except ImportError:
        knn = radius = None
    for level in (1, 2, 3):
        cell = CELL * RATIO ** level
        sets = []
        for b in batches:
            pos, refl, batch = b.pos, b.reflectance, b.batch
            for l in range(1, level + 1):
                fine, fine_batch = pos, batch
                _, pos, refl, batch = grid_cells(pos, refl, batch, CELL * RATIO ** l)
            sets.append((pos, batch, fine, fine_batch))
        r = RADIUS * cell
        line = f"  {100 * cell:.1f} cm cells: warp {clock(lambda s: neighbours(*s, r), sets, device):7.2f} ms"
        if knn:
            line += f" | knn {clock(lambda s: knn(s[2], s[0], 96, s[3], s[1]), sets, device):7.2f} ms"
            line += f" | radius {clock(lambda s: radius(s[2], s[0], r, s[3], s[1], max_num_neighbors=96), sets, device):7.2f} ms"
        print(line, flush=True)


def step_times(batches, device, compiled, checkpointing=True):
    model = PointsToWood(checkpointing=checkpointing).to(device)
    if compiled:
        for module in model.modules():
            if isinstance(module, (Block, Up)):
                module.compile(dynamic=True)
            elif isinstance(module, LineConv):
                module.local.compile(dynamic=True)
                module.flash.compile(dynamic=True)
        for attr in ('fine', 'head', 'refine'):
            getattr(model, attr).compile(dynamic=True)
    on, dtype = amp_for(device)

    def train(b):
        with torch.autocast(device.type, dtype=dtype, enabled=on):
            logits = model(b)
        segmentation_loss(logits, b.y, b.core, b.batch, len(b.home), model.contrast)[0].backward()
        model.zero_grad(set_to_none=True)

    @torch.inference_mode()
    def predict(b):
        with torch.autocast(device.type, dtype=dtype, enabled=on):
            model(b)

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    model.train()
    training = clock(train, batches, device)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == 'cuda' else float('nan')
    model.eval()
    tag = f"{'compiled' if compiled else 'plain'} {'ckpt' if checkpointing else 'nockpt'}"
    print(f"  {tag:16s} training {training:7.1f} ms | "
          f"prediction {clock(predict, batches, device):7.1f} ms | peak memory {peak:.1f} GB", flush=True)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_float32_matmul_precision('high')
    plots = Plots([sys.argv[1]], labelled=True)
    cubes = Cubes(plots, np.zeros((1, 3), np.int64), CAP)
    batches = [b.to(device) for b in iter_batches(cubes, np.arange(len(cubes)), CAP, train=False)]
    batches = sorted(batches, key=lambda b: -len(b.pos))[:8]
    print(f"{torch.cuda.get_device_name() if device.type == 'cuda' else 'CPU'}, "
          f"{len(batches)} batches of about {len(batches[-1].pos):,} points")
    print('Neighbour search per batch')
    search_times(batches, device)
    print('One batch')
    step_times(batches, device, compiled=False, checkpointing=True)
    step_times(batches, device, compiled=True, checkpointing=True)
    step_times(batches, device, compiled=True, checkpointing=False)


if __name__ == '__main__':
    main()
