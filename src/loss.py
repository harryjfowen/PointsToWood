"""Training loss: BCE, Lovasz overlap of the wood in each cube, and a contrastive boundary term."""
import torch
import torch.nn.functional as F
import torch_scatter

CONTRAST_WEIGHT = 0.1
LEVEL_WEIGHTS = (1.5, 0.75, 0.75)  # of the contrast: most at the 2 cm points, where twigs are not mixed with leaf
FEW_WOOD = 32       # wood points at which a cube has half its say in the overlap loss
TEMPERATURE = 0.1
_MASKED = -1e4  # finite stand-in for -inf: exp() of it is 0 and no gradient turns into NaN


def overlap_loss(p, y, cube, n):
    """1 - IoU of the wood in each of the n cubes, as the Lovasz extension over their sorted point errors
    (Berman et al. 2018), averaged over the cubes. Taken over a whole batch instead, a cube with a few twigs
    would count for nothing beside one with a trunk. A cube with G wood points weighs G / (G + FEW_WOOD), so
    a few stray labels weigh little and a cube without wood nothing; there the cross entropy does the work."""
    errors = (y - p).abs()
    order = torch.argsort(errors.detach(), descending=True)
    order = order[torch.argsort(cube[order], stable=True)]      # cube by cube, largest error first
    errors, wood, cube = errors[order], y[order], cube[order]
    total = torch_scatter.scatter_add(wood, cube, dim=0, dim_size=n)
    size = torch_scatter.scatter_add(torch.ones_like(wood), cube, dim=0, dim_size=n)
    wood_so_far = wood.cumsum(0) - (total.cumsum(0) - total)[cube]
    leaf_so_far = (1 - wood).cumsum(0) - ((size - total).cumsum(0) - (size - total))[cube]
    jaccard = 1 - (total[cube] - wood_so_far) / (total[cube] + leaf_so_far).clamp(min=1)
    first = torch.ones_like(cube, dtype=torch.bool)
    first[1:] = cube[1:] != cube[:-1]
    step = jaccard - torch.where(first, 0.0, jaccard.roll(1))
    per_cube = torch_scatter.scatter_add(errors * step, cube, dim=0, dim_size=n)
    weight = total / (total + FEW_WOOD)
    return (weight * per_cube).sum() / weight.sum().clamp(min=1)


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


def segmentation_loss(logits, y, core, cube, n, contrast):
    """total = bce + overlap + 0.1 * contrast, bce and overlap on core points. cube: the cube (0 to n - 1)
    of each point. Runs in fp32."""
    with torch.autocast(device_type=logits.device.type, enabled=False):
        logits = logits.float()
        y = y.float()
        lc, yc = logits[core], y[core]
        bce = F.binary_cross_entropy_with_logits(lc, yc)
        overlap = overlap_loss(torch.sigmoid(lc), yc, cube[core], n)
        con = logits.sum() * 0.0
        for weight, (z, edges, wood) in zip(LEVEL_WEIGHTS, contrast or []):
            con = con + weight * _contrast_level(z.float(), edges, wood.float())
        total = bce + overlap + CONTRAST_WEIGHT * con
    return total, {'bce': bce.detach(), 'overlap': overlap.detach(), 'contrast': con.detach()}
