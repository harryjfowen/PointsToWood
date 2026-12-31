"""Training loss: BCE, Lovasz overlap for wood, and a contrastive boundary term."""
import torch
import torch.nn.functional as F
import torch_scatter

CONTRAST_WEIGHT = 0.1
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


def overlap_loss(p, y):
    """1 - IoU of the wood class, as the Lovasz extension over sorted point errors. Zero without wood."""
    errors = (y - p).abs()
    order = torch.argsort(errors.detach(), descending=True)
    grad = _lovasz_grad(y[order])
    value = torch.dot(errors[order], grad)
    return torch.where(y.sum() > 0, value, p.sum() * 0.0)


def _contrast_level(z, edges, wood):
    """Contrastive boundary loss on one level. z [M, d] normalised, edges [2, E] = (neighbour, centre),
    wood [M] share of wood. The anchor is the centre; only pure nodes take part."""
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
    return (all_lse - own_lse)[ok].mean()


def segmentation_loss(logits, y, core, contrast):
    """total = bce + overlap + 0.1 * contrast, bce and overlap on core points. Runs in fp32."""
    with torch.autocast(device_type=logits.device.type, enabled=False):
        logits = logits.float()
        y = y.float()
        lc, yc = logits[core], y[core]
        bce = F.binary_cross_entropy_with_logits(lc, yc)
        overlap = overlap_loss(torch.sigmoid(lc), yc)
        con = logits.sum() * 0.0
        for z, edges, wood in contrast or []:
            con = con + _contrast_level(z.float(), edges, wood.float())
        total = bce + overlap + CONTRAST_WEIGHT * con
    return total, {'bce': bce.detach(), 'overlap': overlap.detach(), 'contrast': con.detach()}
