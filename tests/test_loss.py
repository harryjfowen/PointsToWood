"""Loss checks: Lovasz overlap against 1 - IoU, and the contrastive term against a plain double loop."""
import math

import torch

from src.loss import (overlap_loss, segmentation_loss, _contrast_level,
                      CONTRAST_WEIGHT, CONTRAST_LEVEL_WEIGHTS, OVERLAP_FLOOR, TEMPERATURE)


def _rng(seed):
    return torch.Generator().manual_seed(seed)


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
        assert abs(float(overlap_loss(p, y)) - float(1 - iou)) < 1e-5
        checked += 1
    assert checked > 30


def test_overlap_gradient_is_finite_and_nonzero():
    g = _rng(1)
    logits = torch.randn(500, generator=g, requires_grad=True)
    y = (torch.rand(500, generator=g) < 0.3).float()
    loss = overlap_loss(torch.sigmoid(logits), y)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


def test_overlap_without_wood_is_exactly_zero_with_a_graph():
    p = torch.rand(100, requires_grad=True)
    loss = overlap_loss(p, torch.zeros(100))
    assert float(loss.detach()) == 0.0
    loss.backward()
    assert p.grad is not None and float(p.grad.abs().sum()) == 0.0


def test_overlap_does_not_depend_on_point_order():
    g = _rng(2)
    p = torch.rand(300, generator=g)
    y = (torch.rand(300, generator=g) < 0.35).float()
    perm = torch.randperm(300, generator=g)
    assert abs(float(overlap_loss(p, y)) - float(overlap_loss(p[perm], y[perm]))) < 1e-6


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
    total, parts = segmentation_loss(logits.half(), y, core, None)
    assert total.dtype == torch.float32
    assert abs(float(total) - float(parts['bce'] + parts['overlap'])) < 1e-6
    z = torch.nn.functional.normalize(torch.randn(200, 32, generator=g), dim=1)
    edges = torch.randint(0, 200, (2, 600), generator=g)
    wood = y.clone()
    total2, parts2 = segmentation_loss(logits, y, core, [(z, edges, wood)])
    expect = parts2['bce'] + parts2['overlap'] + CONTRAST_WEIGHT * parts2['contrast']
    assert abs(float(total2) - float(expect)) < 1e-6


def test_per_cube_overlap_matches_weighted_manual_and_protects_twig_cubes():
    g = _rng(7)
    # Cube 0: big trunk (300 wood), Cube 1: sparse twig (40 wood in 500 leaf), Cube 2: pure leaf (0 wood)
    y0 = torch.cat([torch.ones(300), torch.zeros(100)])
    y1 = torch.cat([torch.ones(40), torch.zeros(500)])
    y2 = torch.zeros(200)
    p0 = torch.rand(len(y0), generator=g)
    p1 = torch.rand(len(y1), generator=g)
    p2 = torch.rand(len(y2), generator=g)
    p = torch.cat([p0, p1, p2])
    y = torch.cat([y0, y1, y2])
    cube = torch.cat([torch.zeros(len(y0), dtype=torch.long),
                      torch.ones(len(y1), dtype=torch.long),
                      torch.full((len(y2),), 2, dtype=torch.long)])
    got = float(overlap_loss(p, y, cube=cube, n_cubes=3))
    w0 = 300.0 / (300.0 + OVERLAP_FLOOR)
    w1 = 40.0 / (40.0 + OVERLAP_FLOOR)
    ref = (w0 * float(overlap_loss(p0, y0)) + w1 * float(overlap_loss(p1, y1))) / (w0 + w1)
    assert abs(got - ref) < 1e-5, (got, ref)
    # Order-invariant across shuffled points
    perm = torch.randperm(len(p), generator=g)
    assert abs(got - float(overlap_loss(p[perm], y[perm], cube=cube[perm], n_cubes=3))) < 1e-5
    # Pure-leaf batch returns 0 with valid gradient
    p_leaf = torch.rand(100, requires_grad=True)
    loss_leaf = overlap_loss(p_leaf, torch.zeros(100), cube=torch.zeros(100, dtype=torch.long), n_cubes=2)
    assert float(loss_leaf.detach()) == 0.0
    loss_leaf.backward()
    assert p_leaf.grad is not None and float(p_leaf.grad.abs().sum()) == 0.0


def test_segmentation_loss_weights_three_contrast_levels():
    g = _rng(8)
    logits = torch.randn(120, generator=g)
    y = (torch.rand(120, generator=g) < 0.3).float()
    core = torch.ones(120, dtype=torch.bool)
    z = torch.nn.functional.normalize(torch.randn(120, 32, generator=g), dim=1)
    edges = torch.randint(0, 120, (2, 400), generator=g)
    edges = edges[:, edges[0] != edges[1]]
    c_single = float(_contrast_level(z, edges, y))
    _, parts = segmentation_loss(logits, y, core, [(z, edges, y)] * 3)
    assert abs(float(parts['contrast']) - sum(CONTRAST_LEVEL_WEIGHTS) * c_single) < 1e-5
