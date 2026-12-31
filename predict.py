"""PointsToWood: wood/leaf segmentation of whole plots. Point clouds in, one "-ptw.ply" each out.

    python predict.py plot.ply [more.ply ...]
    python predict.py plot.ply --out results --threshold 0.4
"""
import argparse
import os
import sys

import torch

from src.model import load_model
from src.stream import predict_plot

ROOT = os.path.dirname(os.path.abspath(__file__))


def _model_path(name):
    """Checkpoint path, with a clear message for a missing file or a Git LFS placeholder."""
    cands = [name, os.path.join(ROOT, name)]
    path = next((c for c in cands if os.path.isfile(c)), None)
    if path is None:
        sys.exit(f'Model file not found: {cands[1]}. Check --model.')
    with open(path, 'rb') as f:
        head = f.read(64)
    if head.startswith(b'version https://git-lfs'):
        sys.exit(f'Model file {path} is a Git LFS placeholder: run "git lfs pull" in the repository.')
    return path


def main():
    p = argparse.ArgumentParser(description='PointsToWood: wood/leaf segmentation of whole plots.')
    p.add_argument('files', nargs='+', help='point cloud files (.ply, .las, .laz, .pcd)')
    p.add_argument('--model', default='model/ptw3.pth', help='checkpoint (default model/ptw3.pth)')
    p.add_argument('--out', default=None, help='folder for the results (default: beside each input)')
    p.add_argument('--points', type=int, default=32768, help='points per network batch (default 32768)')
    p.add_argument('--no-reflectance', action='store_true', help='ignore reflectance')
    p.add_argument('--threshold', type=float, default=0.5, help='wood threshold on pwood (default 0.5)')
    args = p.parse_args()

    for f in args.files:
        if not os.path.isfile(f):
            sys.exit(f'Point cloud file not found: {f}')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(_model_path(args.model), device)

    for f in args.files:
        out_dir = args.out or os.path.dirname(os.path.abspath(f))
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, os.path.splitext(os.path.basename(f))[0] + '-ptw.ply')
        st = predict_plot(f, out, model, device, points=args.points, no_refl=args.no_reflectance,
                          threshold=args.threshold, info=print)
        total = st['read_s'] + st['net_s'] + st['write_s']
        print(f"{os.path.basename(f)}: {st['points']:,} points, {st['kept']:,} cells kept, "
              f"{st['skipped']:,} skipped, wood {100 * st['wood']:.1f}% of points")
        print(f"  read {st['read_s']:.2f} s | cut and network {st['net_s']:.2f} s | "
              f"write {st['write_s']:.2f} s | total {total:.2f} s | "
              f"{st['points'] / max(total, 1e-9):,.0f} points/s")
        print(f"  output {out}")


if __name__ == '__main__':
    main()
