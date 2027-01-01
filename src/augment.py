"""Training-only augmentation of one cube, the cube mix, and made-up reflectance for synthetic trees.
The augmentation of reflectance never reads labels; only paint does."""
import math

import torch

MIX_PROB = 0.15
CARVE = 0.02  # metres: leaf points sharing a voxel with inserted wood are removed


def _rotation(device):
    """Any yaw, pitch and roll up to 10 degrees."""
    u = torch.rand(3, device=device)
    yaw = u[0] * 2 * math.pi
    pitch, roll = (u[1:] * 2 - 1) * math.radians(10)
    cy, sy, cp, sp, cr, sr = torch.cos(yaw), torch.sin(yaw), torch.cos(pitch), torch.sin(pitch), \
        torch.cos(roll), torch.sin(roll)
    one, zero = torch.ones((), device=device), torch.zeros((), device=device)
    rz = torch.stack([cy, -sy, zero, sy, cy, zero, zero, zero, one]).view(3, 3)
    ry = torch.stack([cp, zero, sp, zero, one, zero, -sp, zero, cp]).view(3, 3)
    rx = torch.stack([one, zero, zero, zero, cr, -sr, zero, sr, cr]).view(3, 3)
    return rz @ ry @ rx


def _is_constant(refl):
    return bool(refl.numel() == 0 or (refl.max() - refl.min()) < 1e-8)


def _reflectance(refl, pos, return_clean=False):
    """Constant (20%), flipped (10%), squeezed contrast (10%) or untouched (60%); then the varying parts."""
    if _is_constant(refl):
        return (refl, True) if return_clean else refl
    u = torch.rand(()).item()
    clean = u >= 0.30
    if u < 0.20:
        out = torch.full_like(refl, float(torch.rand(()) * 2 - 1))
        return (out, False) if return_clean else out
    if u < 0.30:
        refl = -refl
    elif u < 0.40:
        refl = refl * (0.05 + 0.95 * torch.rand(()).item())
    if torch.rand(()).item() < 0.5:  # rank stretch: u = (r + 1) / 2 raised to exp(U(-0.5, 0.5))
        e = math.exp(torch.empty(()).uniform_(-0.5, 0.5).item())
        refl = ((refl + 1) * 0.5).clamp(0, 1).pow(e) * 2 - 1
    if torch.rand(()).item() < 0.3:  # drift: linear ramp across the cube, total change up to 0.3
        direction = torch.nn.functional.normalize(torch.randn(3), dim=0)
        proj = pos @ direction
        ramp = (proj - proj.min()) / (proj.max() - proj.min()).clamp(min=1e-8)
        refl = refl + torch.empty(()).uniform_(-0.3, 0.3).item() * ramp
    if torch.rand(()).item() < 0.3:  # speckle
        refl = refl + torch.randn_like(refl) * torch.empty(()).uniform_(0, 0.15).item()
    out = refl.clamp(-1, 1)
    return (out, clean) if return_clean else out


def _uniform(low, high):
    return torch.empty(()).uniform_(low, high).item()


def _texture(pos, length):
    """A smooth random field of mean 0 and variance 1 over the points, alike within about `length` metres."""
    waves = torch.randn(3, 64, device=pos.device) / length
    phase = torch.rand(64, device=pos.device) * 2 * math.pi
    return torch.cos(pos @ waves + phase).sum(1) / math.sqrt(32)


def paint(pos, label):
    """Reflectance for a cube of synthetic trees, which come without any, on the scale the network reads
    (rank within the plot, -1 to 1). Wood and leaf are two overlapping bell curves. All ranges are drawn
    anew per cube, and follow eleven real plots from Germany, Poland, Spain and Finland: how far wood lies
    above leaf, how wide each is, how much of the spread is noise from one return to the next, how far the
    rest reaches, and how much wood fades where leaves surround it."""
    wood = label > 0.5
    voxel = torch.unique(torch.floor(pos / 0.06).long(), dim=0, return_inverse=True)[1]
    n = int(voxel.max()) + 1
    leaves = (torch.bincount(voxel[~wood], minlength=n) / torch.bincount(voxel, minlength=n))[voxel]
    gap = _uniform(0.1, 1.8)
    width = {True: _uniform(1.0, 1.4), False: _uniform(0.8, 0.95)}
    noise = {True: _uniform(0.35, 0.7), False: _uniform(0.5, 0.8)}   # share of the variance
    value = torch.empty_like(pos[:, 0])
    for kind, mine in ((True, wood), (False, ~wood)):
        smooth = _texture(pos[mine], _uniform(0.03, 0.10))
        value[mine] = width[kind] * (math.sqrt(noise[kind]) * torch.randn_like(smooth)
                                     + math.sqrt(1 - noise[kind]) * smooth)
    value = value + wood * gap * (1 - _uniform(0, 0.8) * leaves)
    share = _uniform(0.1, 0.4)   # wood in the plot this cube would come from
    rank = (share * torch.special.ndtr((value - gap) / width[True])
            + (1 - share) * torch.special.ndtr(value / width[False]))
    return rank * 2 - 1


def augment_cube_with_flag(pos, refl, y, core):
    """Turn, scale, jitter, sparse wood and reflectance for one cube. Also returns `clean` (False if
    sparse wood drop or constant/flipped reflectance degraded this view for sampler memory)."""
    pos = pos @ _rotation(pos.device).T
    if torch.rand(()).item() < 0.3:
        pos = pos * torch.empty(()).uniform_(0.9, 1.1).item()
    if torch.rand(()).item() < 0.15:
        pos = pos + torch.randn_like(pos) * torch.empty(()).uniform_(0.001, 0.006).item()
    wood = y > 0.5
    n_wood = int(wood.sum())
    dropped = False
    if 0 < n_wood < len(y) and torch.rand(()).item() < 0.2:
        drop = torch.empty(()).uniform_(0.40, 0.75).item()
        wood_idx = torch.nonzero(wood)[:, 0]
        gone = wood_idx[torch.randperm(n_wood)[:int(n_wood * drop)]]
        keep = torch.ones(len(y), dtype=torch.bool)
        keep[gone] = False
        pos, refl, y, core = pos[keep], refl[keep], y[keep], core[keep]
        dropped = True
    refl, clean_refl = _reflectance(refl, pos, return_clean=True)
    return pos, refl, y, core, (clean_refl and not dropped)


def augment_cube(pos, refl, y, core):
    """Turn, scale, jitter, sparse wood and reflectance for one cube. Returns new tensors."""
    return augment_cube_with_flag(pos, refl, y, core)[:4]


def mix_cubes(leaf, wood, limit):
    """The whole wood cube (all its points, both classes) moved centre to centre into a leaf-rich cube;
    leaf points in the voxels the wood occupies are removed (the carve of src/pointcutmix.py).
    Each argument is (pos, refl, y, core). Returns None when the result has more than `limit` points."""
    lp, lr, ly, lc = leaf
    wp, wr, wy, wc = wood
    wp = wp - wp.mean(0) + lp.mean(0)
    n_leaf = len(lp)
    voxels = torch.floor(torch.cat([lp, wp]) / CARVE).long()
    uniq, inv = torch.unique(voxels, dim=0, return_inverse=True)
    wood_voxel = torch.zeros(len(uniq), dtype=torch.bool)
    wood_voxel[inv[n_leaf:]] = True
    keep = ~wood_voxel[inv[:n_leaf]]
    pos = torch.cat([lp[keep], wp])
    if len(pos) > limit:
        return None
    return (pos, torch.cat([lr[keep], wr]), torch.cat([ly[keep], wy]), torch.cat([lc[keep], wc]))
