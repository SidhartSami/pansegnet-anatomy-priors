"""CPU unit tests for the partial-label loss (run on the server in the pansegnet env, CUDA hidden). Tests compare against nnU-Net's own
DC_and_CE_loss so 'unchanged baseline supervision' is checked against the real implementation, not a re-derivation."""
import numpy as np
import torch
import torch.nn.functional as F

from nnunet.training.loss_functions.deep_supervision import MultipleOutputLoss2
from nnunet.training.loss_functions.dice_loss import DC_and_CE_loss, get_tp_fp_fn_tn
from nnunet.training.loss_functions.partial_label_loss import (PartialLabelDCandCE, class_names_from_dataset_json,
                                                               validity_from_keys)
from nnunet.utilities.nd_softmax import softmax_helper

torch.manual_seed(0)
B, C, SHAPE = 2, 5, (8, 10, 6)


def baseline():
    return DC_and_CE_loss({'batch_dice': True, 'smooth': 1e-5, 'do_bg': False}, {})


def make(seed=0, invalid_labels_to_zero=None):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(B, C, *SHAPE, generator=g) * 1.5).requires_grad_(True)
    y = torch.zeros(B, 1, *SHAPE)
    r = torch.rand(B, 1, *SHAPE, generator=g)
    for k in range(1, C):  # every class present in every sample, roughly 10% of voxels each
        y[(r > 0.1 * (k - 1) + 0.0) & (r <= 0.1 * k)] = k
    if invalid_labels_to_zero is not None:
        for b, ks in invalid_labels_to_zero.items():
            for k in ks:
                y[b][y[b] == k] = 0
    return x, y


def validity(inv):
    v = torch.ones(B, C, dtype=torch.bool)
    for b, ks in inv.items():
        for k in ks:
            v[b, k] = False
    return v


def test_equals_nnunet_loss_when_all_valid():
    x, y = make()
    ref = baseline()(x, y)
    ref.backward()
    g_ref = x.grad.clone()
    x2 = x.detach().clone().requires_grad_(True)
    ours = PartialLabelDCandCE()(x2, y)
    ours.backward()
    assert abs(float(ref) - float(ours)) < 1e-5, (float(ref), float(ours))
    assert torch.allclose(g_ref, x2.grad, atol=1e-6)


def test_invalid_organ_probability_mass_is_free():
    inv = {0: [3]}
    x, y = make(1, invalid_labels_to_zero=inv)
    v = validity(inv)
    loss = PartialLabelDCandCE()
    base_val = float(loss.terms(x, y, v)['total'])
    # move probability between background and the invalid organ in sample 0, keeping logsumexp(bg, organ) fixed
    x2 = x.detach().clone()
    m = torch.logsumexp(torch.stack([x2[0, 0], x2[0, 3]]), dim=0)
    f = torch.rand_like(m) * 0.9 + 0.05
    x2[0, 0], x2[0, 3] = m + torch.log(f), m + torch.log(1 - f)
    moved = float(loss.terms(x2, y, v)['total'])
    assert abs(base_val - moved) < 1e-5, (base_val, moved)
    # the ordinary loss (which would treat the organ as background) does change substantially
    assert abs(float(baseline()(x, y)) - float(baseline()(x2, y))) > 1e-3


def test_invalid_organ_gets_no_suppression_gradient():
    inv = {0: [3]}
    x, y = make(2, invalid_labels_to_zero=inv)
    v = validity(inv)
    bg = (y[0, 0] == 0)
    x = x.detach().clone()
    x[0, 3][bg] += 6.0  # network confidently 'sees' the invalid organ where the target says background
    x.requires_grad_(True)
    ce = PartialLabelDCandCE().terms(x, y, v)['ce']
    ce.backward()
    g_ours = x.grad[0, 3][bg].abs().sum()
    x2 = x.detach().clone().requires_grad_(True)
    F.cross_entropy(x2, y[:, 0].long()).backward()
    g_base = x2.grad[0, 3][bg].abs().sum()
    assert float(g_ours) < 0.1 * float(g_base), (float(g_ours), float(g_base))


def test_dice_excludes_class_invalid_everywhere():
    inv = {0: [4], 1: [4]}
    x, y = make(3, invalid_labels_to_zero=inv)
    v = validity(inv)
    t = PartialLabelDCandCE().terms(x, y, v)
    assert not bool(t['included'][4]) and bool(t['included'][1:4].all())
    p = softmax_helper(x)
    tp, fp, fn, _ = get_tp_fp_fn_tn(p, y, [0, 2, 3, 4], None, False)
    dc = (2 * tp + 1e-5) / (2 * tp + fp + fn + 1e-5 + 1e-8)
    expected = -dc[1:4].mean()
    assert abs(float(expected) - float(t['dice_loss'])) < 1e-6, (float(expected), float(t['dice_loss']))


def test_pancreas_supervision_unchanged_by_invalid_organs():
    inv = {0: [2, 3], 1: [4]}
    x, y_full = make(4)
    y_part = y_full.clone()
    for b, ks in inv.items():
        for k in ks:
            y_part[b][y_part[b] == k] = 0
    loss = PartialLabelDCandCE()
    a = loss.terms(x, y_full, torch.ones(B, C, dtype=torch.bool))
    b_ = loss.terms(x, y_part, validity(inv))
    assert torch.allclose(a['dice_per_class'][1], b_['dice_per_class'][1], atol=1e-7)  # pancreas Dice term identical
    pan = (y_full[:, 0] == 1)
    assert torch.allclose(a['nll'][pan], b_['nll'][pan], atol=1e-6)  # CE at pancreas voxels identical
    assert bool((y_part[:, 0][pan] == 1).all())  # the pancreas voxels themselves are untouched


def test_binary_equivalence_when_all_organs_invalid():
    inv = {0: [2, 3, 4], 1: [2, 3, 4]}
    x, y = make(5, invalid_labels_to_zero=inv)
    v = validity(inv)
    x_bin = torch.stack([torch.logsumexp(x[:, [0, 2, 3, 4]], dim=1), x[:, 1]], dim=1).detach().clone().requires_grad_(True)
    ref = baseline()(x_bin, y)
    ref.backward()
    xo = x.detach().clone().requires_grad_(True)
    ours = PartialLabelDCandCE()(xo, y) if False else PartialLabelDCandCE().terms(xo, y, v)['total']
    ours.backward()
    assert abs(float(ref) - float(ours)) < 1e-5, (float(ref), float(ours))
    # gradient w.r.t. the pancreas logit equals the baseline binary problem's gradient
    assert torch.allclose(x_bin.grad[:, 1], xo.grad[:, 1], atol=1e-6)


def test_deep_supervision_wrapper_matches_manual_sum():
    inv = {0: [3]}
    shapes = [(8, 10, 6), (4, 5, 3), (2, 2, 1)]
    weights = [1.0, 0.5, 0.25]
    xs, ys = [], []
    for i, s in enumerate(shapes):
        g = torch.Generator().manual_seed(10 + i)
        xs.append(torch.randn(B, C, *s, generator=g))
        yy = torch.randint(0, C, (B, 1, *s), generator=g).float()
        yy[0][yy[0] == 3] = 0
        ys.append(yy)
    loss = PartialLabelDCandCE()
    loss.set_validity(validity(inv))
    wrapped = MultipleOutputLoss2(loss, weights)
    manual = sum(w * float(loss(x, y)) for w, x, y in zip(weights, xs, ys))
    assert abs(float(wrapped(xs, ys)) - manual) < 1e-5


def test_validity_from_keys_and_errors():
    ds = {'labels': {'0': 'background', '1': 'pancreas', '2': 'liver', '3': 'spleen'}}
    names = class_names_from_dataset_json(ds)
    vj = {'A': {'liver': True, 'spleen': False}, 'B': {'liver': False, 'spleen': True}}
    v = validity_from_keys(['A', 'B'], vj, names)
    assert v.tolist() == [[True, True, True, False], [True, True, False, True]]
    for bad_keys, bad_json in [(['Z'], vj), (['A'], {'A': {'liver': True}})]:
        try:
            validity_from_keys(bad_keys, bad_json, names)
            raise AssertionError('should have raised')
        except KeyError:
            pass


def test_label_of_invalid_organ_in_target_is_rejected():
    inv = {0: [3]}
    x, y = make(6)  # y still contains class 3 in sample 0
    try:
        PartialLabelDCandCE().terms(x, y, validity(inv))
        raise AssertionError('should have raised')
    except AssertionError as e:
        assert 'invalid organ' in str(e)


def test_pancreas_must_stay_valid():
    v = torch.ones(B, C, dtype=torch.bool)
    v[0, 1] = False
    x, y = make(7)
    try:
        PartialLabelDCandCE().terms(x, y, v)
        raise AssertionError('should have raised')
    except AssertionError as e:
        assert 'pancreas' in str(e)


def test_numerical_stability_with_large_logits():
    inv = {0: [3]}
    x, y = make(8, invalid_labels_to_zero=inv)
    x = (x.detach() * 40).requires_grad_(True)
    t = PartialLabelDCandCE().terms(x, y, validity(inv))['total']
    t.backward()
    assert torch.isfinite(t) and torch.isfinite(x.grad).all()
