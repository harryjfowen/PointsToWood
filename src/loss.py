"""Training loss: BCE, per-cube Lovasz overlap for wood, and a contrastive boundary term."""
import torch
import torch.nn.functional as F
import torch_scatter

CONTRAST_WEIGHT = 0.1
CONTRAST_LEVEL_WEIGHTS = (1.5, 0.75, 0.75)  # emphasize 2 cm point level where fine twigs stay unmixed
OVERLAP_FLOOR = 32.0  # wood points at which a cube reaches half weight in per-cube Lovasz
TEMPERATURE = 0.1
_MASKED = -1e4  # finite stand-in for -inf: exp() of it is 0 and no gradient turns into NaN


def _lovasz_grad(gt_sorted):
    """Gradient of the Lovasz extension of the Jaccard loss (Berman et al. 2018, algorithm 1)."""
    gts = gt_sorted.sum()
    inter = gts - gt_sorted.cumsum(0)
    union = gts + (1.0 - gt_sorted).cumsum(0)
    jac = 1.0 - inter / union
    jac[1:] = jac[1:] - jac[:-1]
    return jac


def overlap_loss(p, y, cube=None, n_cubes=None):
    """1 - IoU of the wood class, as the Lovasz extension over sorted point errors.
    When `cube` is given, computes Lovasz per cube weighted by G / (G + OVERLAP_FLOOR) so thin-twig
    cubes are not swamped by trunk cubes in the same batch, while stray noise points stay damped."""
    if p.numel() == 0:
        return p.sum() * 0.0
    errors = (y - p).abs()
    if cube is None:
        order = torch.argsort(errors.detach(), descending=True)
        grad = _lovasz_grad(y[order])
        value = torch.dot(errors[order], grad)
        return torch.where(y.sum() > 0, value, p.sum() * 0.0)
    m = int(cube.max()) + 1 if n_cubes is None else n_cubes
    order = torch.argsort(cube.double() * 4.0 - errors.detach().double())  # by cube, then error descending
    es, ys, cs = errors[order], y[order], cube[order]
    gts = torch_scatter.scatter_add(ys, cs, dim=0, dim_size=m)
    cnt = torch_scatter.scatter_add(torch.ones_like(ys), cs, dim=0, dim_size=m).long()
    starts = cnt.cumsum(0) - cnt
    cy = ys.cumsum(0)
    prev = torch.where(starts > 0, cy[(starts - 1).clamp(min=0)], torch.zeros_like(gts))
    y_cum = cy - prev[cs]
    k_cum = torch.arange(1, len(ys) + 1, device=ys.device, dtype=ys.dtype) - starts[cs].to(ys.dtype)
    jac = 1.0 - (gts[cs] - y_cum) / (gts[cs] + k_cum - y_cum).clamp(min=1.0)
    grad = torch.where(k_cum == 1, jac, jac - F.pad(jac[:-1], (1, 0)))
    per_cube = torch_scatter.scatter_add(es * grad, cs, dim=0, dim_size=m)
    w = gts / (gts + OVERLAP_FLOOR)
    return torch.where(w.sum() > 0, (w * per_cube).sum() / w.sum().clamp(min=1e-12), p.sum() * 0.0)


def _contrast_level(z, edges, wood):
    """Contrastive boundary loss on one level. z [M, d] normalised, edges [2, E] = (neighbour, centre),
    wood [M] share of wood. The anchor is the centre; only pure nodes take part. Wood and leaf boundary
    anchors are averaged 50/50 when both exist so dense foliage does not drown out thin twigs."""
    nbr, anc = edges
    pure = (wood == 0) | (wood == 1)
    keep = pure[nbr] & pure[anc]
    nbr, anc = nbr[keep], anc[keep]
    if anc.numel() == 0:
        return z.sum() * 0.0
    anchors, a = torch.unique(anc, return_inverse=True)
    n = anchors.numel()
    same = (wood[anc] > 0.5) == (wood[nbr] > 0.5)
    sim = (z[anc] * z[nbr]).sum(-1) / TEMPERATURE
    all_lse = torch_scatter.scatter_logsumexp(sim, a, dim=0, dim_size=n)
    own_lse = torch_scatter.scatter_logsumexp(torch.where(same, sim, sim.new_full((), _MASKED)), a,
                                              dim=0, dim_size=n)
    n_own = torch_scatter.scatter_add(same.float(), a, dim=0, dim_size=n)
    n_other = torch_scatter.scatter_add((~same).float(), a, dim=0, dim_size=n)
    ok = (n_own > 0) & (n_other > 0)
    if not bool(ok.any()):
        return z.sum() * 0.0
    loss = all_lse - own_lse
    ok_w = ok & (wood[anchors] > 0.5)
    ok_l = ok & (wood[anchors] <= 0.5)
    if bool(ok_w.any() and ok_l.any()):
        return 0.5 * (loss[ok_w].mean() + loss[ok_l].mean())
    return loss[ok].mean()


def segmentation_loss(logits, y, core, contrast, batch=None, n_cubes=None):
    """total = bce + overlap + 0.1 * contrast, bce and overlap on core points. Runs in fp32."""
    with torch.autocast(device_type=logits.device.type, enabled=False):
        logits = logits.float()
        y = y.float()
        lc, yc = logits[core], y[core]
        bce = F.binary_cross_entropy_with_logits(lc, yc)
        cube = None if batch is None else batch[core]
        overlap = overlap_loss(torch.sigmoid(lc), yc, cube=cube, n_cubes=n_cubes)
        con = logits.sum() * 0.0
        levels = contrast or []
        weights = CONTRAST_LEVEL_WEIGHTS if len(levels) == len(CONTRAST_LEVEL_WEIGHTS) else (1.0,) * len(levels)
        for weight, (z, edges, wood) in zip(weights, levels):
            con = con + weight * _contrast_level(z.float(), edges, wood.float())
        total = bce + overlap + CONTRAST_WEIGHT * con
    return total, {'bce': bce.detach(), 'overlap': overlap.detach(), 'contrast': con.detach()}
