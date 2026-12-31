"""Exact neighbour search inside a fixed radius, on a NVIDIA Warp hash grid (GPU or CPU).

The grid's boxes are as wide as the radius, so only the boxes around a point are read. One pass
counts the neighbours of every point, a second pass writes them down: no limit, no padding.
"""
import torch
import warp as wp

wp.config.quiet = True
wp.init()

BOXES = 64      # boxes per axis; the grid wraps around, distances are always checked
_grids = {}     # one grid per device, its memory is reused


@wp.kernel
def _count(grid: wp.uint64, query: wp.array(dtype=wp.vec3), cube: wp.array(dtype=wp.int32),
           points: wp.array(dtype=wp.vec3), radius: float, found: wp.array(dtype=wp.int32)):
    i = wp.tid()
    n = wp.int32(0)
    for j in wp.hash_grid_query(grid, query[i], radius, cube[i]):
        if wp.length_sq(points[j] - query[i]) <= radius * radius:
            n += 1
    found[i] = n


@wp.kernel
def _write(grid: wp.uint64, query: wp.array(dtype=wp.vec3), cube: wp.array(dtype=wp.int32),
           points: wp.array(dtype=wp.vec3), radius: float, first: wp.array(dtype=wp.int32),
           col: wp.array(dtype=wp.int32), square: wp.array(dtype=wp.float32)):
    i = wp.tid()
    e = first[i]
    for j in wp.hash_grid_query(grid, query[i], radius, cube[i]):
        d = wp.length_sq(points[j] - query[i])
        if d <= radius * radius:
            col[e] = j
            square[e] = d
            e += 1


@torch.no_grad()
def neighbours(query, query_batch, points, points_batch, radius):
    """All points within radius of each query point, in the same cube.
    Returns edges sorted by query and distance: query index, point index, distance, rank (0 = nearest)."""
    device = wp.device_from_torch(points.device)
    # Warp has to work on PyTorch's own GPU stream, so that each sees the other's finished results.
    with wp.ScopedStream(wp.stream_from_torch(points.device) if device.is_cuda else None):
        if device.alias not in _grids:
            _grids[device.alias] = wp.HashGrid(BOXES, BOXES, BOXES, device=device)
        grid = _grids[device.alias]
        q = wp.from_torch(query.float().contiguous(), dtype=wp.vec3)
        p = wp.from_torch(points.float().contiguous(), dtype=wp.vec3)
        cube = wp.from_torch(query_batch.int())
        grid.build(p, radius, wp.from_torch(points_batch.int()))

        found = torch.empty(len(query), dtype=torch.int32, device=points.device)
        wp.launch(_count, len(query), [grid.id, q, cube, p, radius, wp.from_torch(found)], device=device)
        first = found.cumsum(0) - found
        row = torch.repeat_interleave(found.long())
        col = torch.empty(len(row), dtype=torch.int32, device=points.device)
        square = torch.empty(len(row), device=points.device)
        wp.launch(_write, len(query), [grid.id, q, cube, p, radius, wp.from_torch(first.int()),
                                       wp.from_torch(col), wp.from_torch(square)], device=device)
    by = (row << 32 | (square * (2 ** 31 / radius ** 2)).long()).argsort()      # by query, then distance
    rank = torch.arange(len(row), device=points.device) - first[row]
    return row, col.long()[by], square[by].sqrt(), rank
