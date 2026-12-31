"""PointsToWood: wood/leaf segmentation of a whole plot. One file in, one file out.

    python predict.py plot.ply            -> plot-ptw.ply beside the input
"""
import argparse
import os
import sys

import torch

from src.predicter import load_inference_model
from src.plot_stream import predict_plot
from src.utils import configure_threads

REGIONS = ['eu', 'finland', 'poland', 'spain']


def _model_path(args):
    """Checkpoint path, with a clear message for a missing file or a Git LFS placeholder."""
    wdir = os.path.dirname(os.path.abspath(__file__))
    path = args.model if os.path.isfile(args.model) else os.path.join(wdir, 'model', args.model)
    if not os.path.isfile(path):
        sys.exit(f'Model file not found: {path}. Check --model or --region.')
    with open(path, 'rb') as f:
        head = f.read(64)
    if head.startswith(b'version https://git-lfs'):
        sys.exit(f'Model file {path} is a Git LFS placeholder: run "git lfs pull" in the repository.')
    return path


def main():
    p = argparse.ArgumentParser(description='PointsToWood: wood/leaf segmentation for a whole plot. '
                                            'One point cloud in, one "-ptw.ply" out.')
    p.add_argument('files', nargs='*', help='point cloud files (.ply, .las, .laz, .pcd)')
    p.add_argument('-p', '--point-cloud', nargs='+', default=[], help='point cloud files (same as positional)')
    p.add_argument('--model', default=None, help='checkpoint name in model/, or a path to a checkpoint')
    p.add_argument('--region', default=None, choices=REGIONS,
                   help='biome model: eu (default), finland, poland or spain')
    p.add_argument('--spacing', type=float, default=0.02, help='cell size in metres (default 0.02)')
    p.add_argument('--rotations', '--tta', dest='rotations', type=int, default=2,
                   help='rotations about z to average (default 2)')
    p.add_argument('--no-refl', action='store_true', help='ignore reflectance')
    p.add_argument('--is-wood', type=float, default=0.5, help='wood threshold on pwood (default 0.5)')
    p.add_argument('--points-per-batch', type=int, default=0,
                   help='points per network batch (0 = default, scaled for small models)')
    p.add_argument('--num-procs', type=int, default=-1, help='CPU threads (-1 = all)')
    args = p.parse_args()

    files = args.files + args.point_cloud
    if not files:
        p.error('give at least one point cloud file')
    for f in files:
        if not os.path.isfile(f):
            sys.exit(f'Point cloud file not found: {f}')

    if args.model is None:
        region = args.region or 'eu'
        args.model = 'h4mcc-eu.pth' if region == 'eu' else f'h4mcc-{region}.pth'
    _model_path(args)

    configure_threads(args.num_procs)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    args.wdir = os.path.dirname(os.path.abspath(__file__))
    args.batch_size = 0
    args.max_points_per_batch = 32768 if args.points_per_batch == 0 else args.points_per_batch
    print('Model')
    model = load_inference_model(args, device)
    ppb = args.max_points_per_batch

    for f in files:
        base = os.path.splitext(os.path.basename(f))[0] + '-ptw.ply'
        out = os.path.join(os.path.dirname(os.path.abspath(f)), base)
        st = predict_plot(f, out, model, device, spacing=args.spacing, rotations=args.rotations,
                          points_per_batch=ppb, no_refl=args.no_refl, is_wood=args.is_wood,
                          threads=args.num_procs if args.num_procs > 0 else None, info=print)
        total = st['read_s'] + st['net_s'] + st['write_s']
        print(f"{os.path.basename(f)}: {st['points']:,} points, {st['kept']:,} cells kept, "
              f"{st['skipped']:,} skipped, wood {100 * st['wood']:.1f}% of points")
        print(f"  read {st['read_s']:.2f} s | cut and network {st['net_s']:.2f} s | "
              f"write {st['write_s']:.2f} s | total {total:.2f} s | "
              f"{st['points'] / max(total, 1e-9):,.0f} points/s")
        print(f"  output {out}")


if __name__ == '__main__':
    main()
