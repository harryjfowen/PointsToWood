"""Loss checks: Lovasz overlap against 1 - IoU, and the contrastive term against a plain double loop."""
import math

import torch

from src.loss import (overlap_loss, segmentation_loss, _contrast_level, CONTRAST_WEIGHT, FEW_WOOD, LEVEL_WEIGHTS,
                      TEMPERATURE)


def _rng(seed):
    return torch.Generator().manual_seed(seed)


def _one(p, y):
    """The overlap loss of a single cube without the weight for few wood points."""
    wood = y.sum()
    share = wood / (wood + FEW_WOOD)
    return overlap_loss(p, y, torch.zeros(len(y), dtype=torch.long), 1) / share.clamp(min=1e-9)


def test_overlap_hard_predictions_equal_one_minus_iou():
    g = _rng(0)
    checked = 0
    for _ in range(40):
        n = 150
        y = (torch.rand(n, generator=g) < 0.4).float()
        p = (torch.rand(n, generator=g) < 0.5).float()
        if y.sum() == 0:
            continue
        iou = ((p * y).sum() / ((p + y) > 0).float().sum())
        assert abs(float(_one(p, y)) - float(1 - iou)) < 1e-5
        checked += 1
    assert checked > 30


def test_overlap_gradient_is_finite_and_nonzero():
    g = _rng(1)
    logits = torch.randn(500, generator=g, requires_grad=True)
    y = (torch.rand(500, generator=g) < 0.3).float()
    loss = _one(torch.sigmoid(logits), y)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


def test_overlap_without_wood_is_exactly_zero_with_a_graph():
    p = torch.rand(100, requires_grad=True)
    loss = _one(p, torch.zeros(100))
    assert float(loss.detach()) == 0.0
    loss.backward()
    assert p.grad is not None and float(p.grad.abs().sum()) == 0.0


def test_overlap_does_not_depend_on_point_order():
    g = _rng(2)
    p = torch.rand(300, generator=g)
    y = (torch.rand(300, generator=g) < 0.35).float()
    perm = torch.randperm(300, generator=g)
    assert abs(float(_one(p, y)) - float(_one(p[perm], y[perm]))) < 1e-6


def test_overlap_of_a_batch_is_the_weighted_mean_over_its_cubes():
    g = _rng(7)
    sizes, wood_share = [400, 3000, 250, 700], [0.5, 0.3, 0.0, 0.004]
    p, y, cube, expect, weights = [], [], [], 0.0, 0.0
    for c, (n, share) in enumerate(zip(sizes, wood_share)):
        pc, yc = torch.rand(n, generator=g), (torch.rand(n, generator=g) < share).float()
        w = float(yc.sum() / (yc.sum() + FEW_WOOD))
        expect, weights = expect + w * float(_one(pc, yc)) if w else expect, weights + w
        p.append(pc), y.append(yc), cube.append(torch.full((n,), c))
    p, y, cube = torch.cat(p), torch.cat(y), torch.cat(cube)
    perm = torch.randperm(len(p), generator=g)
    assert abs(float(overlap_loss(p[perm], y[perm], cube[perm], 4)) - expect / weights) < 1e-5


def test_stray_wood_labels_alone_count_for_little():
    y = torch.zeros(20000)
    y[[5, 9]] = 1
    loss = overlap_loss(torch.full((20000,), 0.02), y, torch.arange(20000) // 10000, 2)
    assert 0 < float(loss) < 0.1


def test_twigs_keep_their_say_beside_a_trunk():
    """120 missed twig points: their gradient must not shrink because a trunk shares the batch."""
    def twig_gradient(with_trunk):
        y = torch.cat([torch.ones(120), torch.zeros(4000), torch.ones(3500 * with_trunk)])
        logits = torch.cat([torch.full((120,), -1.0), torch.full((4000,), -4.0), torch.full((3500 * with_trunk,), 4.0)])
        logits.requires_grad_()
        cube = (torch.arange(len(y)) >= 4120).long()
        overlap_loss(torch.sigmoid(logits), y, cube, 2).backward()
        return float(logits.grad[:120].abs().mean())
    assert twig_gradient(1) > 0.4 * twig_gradient(0)


def _double_loop(z, edges, wood):
    """Reference: the contrastive boundary loss written as plain loops, in float64 (50/50 wood/leaf anchors)."""
    z, wood = z.double(), wood.double()
    pure = [float(w) in (0.0, 1.0) for w in wood]
    nbrs = {}
    for nb, anc in edges.t().tolist():  # rows are (neighbour, centre)
        if pure[nb] and pure[anc]:
            nbrs.setdefault(anc, []).append(nb)
    wood_losses, leaf_losses = [], []
    for i, js in nbrs.items():
        own = [j for j in js if (wood[j] > 0.5) == (wood[i] > 0.5)]
        other = [j for j in js if (wood[j] > 0.5) != (wood[i] > 0.5)]
        if not own or not other:
            continue
        num = sum(math.exp(float(z[i] @ z[j]) / TEMPERATURE) for j in own)
        den = sum(math.exp(float(z[i] @ z[j]) / TEMPERATURE) for j in js)
        (wood_losses if wood[i] > 0.5 else leaf_losses).append(-math.log(num / den))
    if wood_losses and leaf_losses:
        return 0.5 * (sum(wood_losses) / len(wood_losses) + sum(leaf_losses) / len(leaf_losses))
    both = wood_losses + leaf_losses
    return sum(both) / len(both) if both else 0.0


def test_contrast_matches_double_loop_on_random_data():
    g = _rng(3)
    for trial in range(5):
        n = 60
        z = torch.nn.functional.normalize(torch.randn(n, 32, generator=g), dim=1)
        mix = torch.rand(n, generator=g)
        wood = torch.where(mix < 0.6, (torch.rand(n, generator=g) < 0.5).float(),
                           torch.where(mix < 0.8, torch.full((n,), 0.5), torch.rand(n, generator=g)))
        edges = torch.randint(0, n, (2, 400), generator=g)  # asymmetric: (neighbour, centre)
        edges = edges[:, edges[0] != edges[1]]
        got = float(_contrast_level(z, edges, wood))
        ref = _double_loop(z, edges, wood)
        assert abs(got - ref) < 1e-5 * max(1.0, abs(ref)), (trial, got, ref)


def test_contrast_anchor_is_the_second_row():
    # Centre 0 has one wood and one leaf neighbour, neighbours 1 and 2 are leaves with no neighbours of their own.
    # Only row 1 of the graph makes 0 the anchor; swapped rows would make 1 and 2 anchors with no other class.
    g = _rng(6)
    z = torch.nn.functional.normalize(torch.randn(3, 32, generator=g), dim=1)
    wood = torch.tensor([0.0, 1.0, 0.0])
    edges = torch.tensor([[1, 2], [0, 0]])  # (neighbour, centre): 1 and 2 are neighbours of centre 0
    got = float(_contrast_level(z, edges, wood))
    ref = _double_loop(z, edges, wood)
    assert abs(got - ref) < 1e-6 and ref > 0
    swapped = float(_contrast_level(z, edges.flip(0), wood))
    assert swapped == 0.0  # each of 1 and 2 would have only leaf (0) or nothing as neighbours


def test_contrast_is_zero_without_an_anchor():
    g = _rng(4)
    z = torch.nn.functional.normalize(torch.randn(20, 32, generator=g), dim=1).requires_grad_()
    edges = torch.randint(0, 20, (2, 80), generator=g)
    wood = torch.ones(20)  # every neighbour is wood: no anchor has an other-class neighbour
    loss = _contrast_level(z, edges, wood)
    assert float(loss.detach()) == 0.0
    loss.backward()
    assert torch.isfinite(z.grad).all()


def test_segmentation_loss_sums_terms_and_runs_in_fp32():
    g = _rng(5)
    logits = torch.randn(200, generator=g)
    y = (torch.rand(200, generator=g) < 0.3).float()
    core = torch.rand(200, generator=g) < 0.8
    cube = (torch.arange(200) >= 90).long()
    total, parts = segmentation_loss(logits.half(), y, core, cube, 2, None)
    assert total.dtype == torch.float32
    assert abs(float(total) - float(parts['bce'] + parts['overlap'])) < 1e-6
    z = torch.nn.functional.normalize(torch.randn(200, 32, generator=g), dim=1)
    edges = torch.randint(0, 200, (2, 600), generator=g)
    wood = y.clone()
    total2, parts2 = segmentation_loss(logits, y, core, cube, 2, [(z, edges, wood)])
    expect = parts2['bce'] + parts2['overlap'] + CONTRAST_WEIGHT * parts2['contrast']
    assert abs(float(total2) - float(expect)) < 1e-6


def test_segmentation_loss_weights_three_contrast_levels():
    g = _rng(8)
    logits = torch.randn(120, generator=g)
    y = (torch.rand(120, generator=g) < 0.3).float()
    core = torch.ones(120, dtype=torch.bool)
    z = torch.nn.functional.normalize(torch.randn(120, 32, generator=g), dim=1)
    edges = torch.randint(0, 120, (2, 400), generator=g)
    edges = edges[:, edges[0] != edges[1]]
    c_single = float(_contrast_level(z, edges, y))
    _, parts = segmentation_loss(logits, y, core, torch.zeros(120, dtype=torch.long), 1, [(z, edges, y)] * 3)
    assert abs(float(parts['contrast']) - sum(LEVEL_WEIGHTS) * c_single) < 1e-5
