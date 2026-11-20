"""Partial-label (marginal) Dice + cross-entropy loss and sampling helpers for the anatomy-prior arm (nnU-Net v1 / PanSegNet).

NEW module: it does not modify any existing nnU-Net or PanSegNet file. Install by copying to
  PANSegNet/src/nnunet/training/loss_functions/partial_label_loss.py

Why: in Task211 an organ that failed QC in a case is NOT written as background (voxels stay 0) and is recorded in validity.json.
Teaching those voxels as 'absent' would be wrong, so for each (sample, organ) pair flagged invalid the organ is MERGED INTO BACKGROUND
(marginal likelihood, Shi et al. 2021 style):
  * cross-entropy: a voxel labelled 0 is scored with -log( p_bg + sum_{invalid organs} p_organ )   (moving probability mass between
    background and an invalid organ costs nothing); voxels labelled with a valid class are scored as usual;
  * Dice: an invalid organ is excluded from the class mean for that sample (batch-summed tp/fp/fn use valid samples only).
With every organ valid (and aux_dice_weight None) the loss equals nnU-Net's DC_and_CE_loss exactly (same formulas, smooth 1e-5, classes 1.. only), for both
batch and per-sample Dice. With aux_dice_weight = lambda the pancreas Dice term keeps its binary-baseline weight and the organs add lambda * their mean Dice.
Class 1 (pancreas, always valid) therefore keeps exactly the baseline supervision.
"""
import numpy as np
import torch
from torch import nn


class PartialLabelDCandCE(nn.Module):
    def __init__(self, batch_dice=False, smooth=1e-5, weight_ce=1.0, weight_dice=1.0, aux_dice_weight=None):
        """batch_dice: MUST equal the trainer's setting. nnU-Net's get_default_configuration gives batch_dice = False for 3d_fullres (per-sample Dice averaged over
        the batch), which is what the PanSegNet baseline was trained with.
        aux_dice_weight: None = uniform mean over all valid foreground classes (identical to nnU-Net when every organ is valid; the pancreas then carries only 1/(C-1) of the
        Dice term). A number lambda = Dice term -(dice_pancreas + lambda * mean dice of the valid organ classes): the pancreas term keeps exactly its binary-baseline weight."""
        super().__init__()
        self.batch_dice = bool(batch_dice)
        self.smooth = smooth
        self.weight_ce = weight_ce
        self.weight_dice = weight_dice
        self.aux_dice_weight = aux_dice_weight
        self.validity = None  # bool tensor [B, C]; None = everything valid
        self.phase = 'train'  # set by the trainer ('train' / 'val') so that logged components are not mixed
        self._acc = {}

    def set_validity(self, validity):
        self.validity = validity

    def terms(self, x, y, validity=None):
        """x: logits [B,C,...]; y: labels [B,1,...] or [B,...]. Returns a dict with the loss and its components."""
        x = x.float()
        B, C = x.shape[:2]
        if y.dim() == x.dim():
            assert y.shape[1] == 1
            y = y[:, 0]
        y = y.long()
        v = validity if validity is not None else self.validity
        if v is None:
            v = torch.ones(B, C, dtype=torch.bool)
        v = v.to(x.device)
        assert v.shape == (B, C), (v.shape, (B, C))
        assert bool(v[:, :2].all()), 'background and the pancreas (class 1) must always be valid'
        # a voxel carrying the label of an organ declared invalid for its sample is a data error, never silently accepted
        lab_valid = v.long().gather(1, y.reshape(B, -1)).reshape(y.shape) > 0
        assert bool(lab_valid.all()), 'label of an invalid organ present in the target'
        sp = (1,) * (x.dim() - 2)
        # ---- cross-entropy (marginal) ----
        merge_bg = ~v  # invalid organs are merged into background
        merge_bg = merge_bg.clone()
        merge_bg[:, 0] = True
        lse_all = torch.logsumexp(x, dim=1)
        lse_bg = torch.logsumexp(x.masked_fill(~merge_bg.reshape(B, C, *sp), float('-inf')), dim=1)
        picked = x.gather(1, y.unsqueeze(1)).squeeze(1)
        nll = lse_all - torch.where(y == 0, lse_bg, picked)
        ce = nll.mean()
        # ---- soft Dice on classes 1.. (same formula as nnU-Net SoftDiceLoss, do_bg False), invalid (sample, organ) pairs excluded ----
        p = torch.softmax(x, dim=1)
        onehot = torch.zeros_like(p).scatter_(1, y.unsqueeze(1), 1.0)
        w = v.to(p.dtype).reshape(B, C, *sp)
        spatial = list(range(2, x.dim()))
        axes = ([0] if self.batch_dice else []) + spatial
        tp = (p * onehot * w).sum(axes)
        fp = (p * (1 - onehot) * w).sum(axes)
        fn = ((1 - p) * onehot * w).sum(axes)
        dice = (2 * tp + self.smooth) / (2 * tp + fp + fn + self.smooth + 1e-8)  # [C] (batch Dice) or [B, C] (per-sample Dice)
        if self.batch_dice:
            included = (v.sum(0) > 0)  # a class is averaged only if at least one sample in the batch has it valid
            included[0] = False
            dice_pc = dice
            d_panc = dice[1]
            organs = included.clone()
            organs[:2] = False
            d_org = dice[organs].mean() if bool(organs.any()) else dice.new_zeros(())
            uniform = dice[included].mean()
        else:
            wm = v.to(dice.dtype).clone()
            wm[:, 0] = 0
            included = wm.sum(0) > 0
            dice_pc = (dice * wm).sum(0) / wm.sum(0).clamp(min=1)
            d_panc = dice[:, 1].mean()
            wo = wm[:, 2:]
            d_org = (dice[:, 2:] * wo).sum() / wo.sum() if bool(wo.sum() > 0) else dice.new_zeros(())
            uniform = (dice * wm).sum() / wm.sum()
        dice_loss = -uniform if self.aux_dice_weight is None else -(d_panc + float(self.aux_dice_weight) * d_org)
        total = self.weight_ce * ce + self.weight_dice * dice_loss
        return dict(total=total, ce=ce, dice_loss=dice_loss, dice_per_class=dice_pc.detach(), included=included, nll=nll.detach(),
                    dice_pancreas=d_panc.detach(), dice_organs=d_org.detach())

    def forward(self, x, y):
        t = self.terms(x, y)
        self._log(t, x)
        return t['total']

    def _log(self, t, x):
        """Accumulate the loss components per (phase, resolution) so that the pancreas and auxiliary terms can be reported separately."""
        key = (self.phase, tuple(int(d) for d in x.shape[2:]))
        a = self._acc.setdefault(key, dict(n=0, total=0.0, ce=0.0, dice_loss=0.0, pancreas_dice=0.0, organ_dice=0.0))
        a['n'] += 1
        a['total'] += float(t['total'])
        a['ce'] += float(t['ce'])
        a['dice_loss'] += float(t['dice_loss'])
        a['pancreas_dice'] += float(t['dice_pancreas'])
        a['organ_dice'] += float(t['dice_organs'])

    def pop_components(self):
        """Mean of each logged component since the last call, per phase and resolution; resets the accumulators.
        pancreas_term = -pancreas Dice (weight 1); aux_term = -aux_dice_weight x organ Dice (None when uniform averaging is used)."""
        out = {}
        for (phase, shape), a in self._acc.items():
            n = max(a['n'], 1)
            rec = dict(n_calls=a['n'], total=a['total'] / n, ce=a['ce'] / n, dice_loss=a['dice_loss'] / n, pancreas_dice=a['pancreas_dice'] / n,
                       organ_dice=a['organ_dice'] / n, pancreas_term=-a['pancreas_dice'] / n,
                       aux_term=None if self.aux_dice_weight is None else -float(self.aux_dice_weight) * a['organ_dice'] / n)
            out.setdefault(phase, {})['x'.join(str(d) for d in shape)] = rec
        self._acc = {}
        return out


def class_names_from_dataset_json(ds):
    """Index -> name list from an nnU-Net dataset.json ('labels': {'0': 'background', '1': 'pancreas', ...})."""
    labels = ds['labels']
    return [labels[str(i)] for i in range(len(labels))]


def validity_from_keys(keys, validity_json, class_names):
    """[B, C] bool validity for a batch of case keys. A missing case or organ is an ERROR, never defaulted to valid or invalid."""
    out = torch.ones(len(keys), len(class_names), dtype=torch.bool)
    for b, k in enumerate(keys):
        if k not in validity_json:
            raise KeyError(f'case {k!r} missing from validity.json')
        for c, name in enumerate(class_names):
            if c < 2:
                continue
            if name not in validity_json[k]:
                raise KeyError(f'organ {name!r} missing for case {k!r} in validity.json')
            out[b, c] = bool(validity_json[k][name])
    return out


def restrict_class_locations(dataset, keep=(1,), load_pickle=None):
    """Keep only the listed classes in every case's 'class_locations', IN PLACE, so nnU-Net v1's forced-foreground sampler
    (which draws a random foreground CLASS, then a random voxel of it) always centres patches on the pancreas.
    Raises if a case has no voxels of a kept class (never silently falls back)."""
    for case, entry in dataset.items():
        if 'properties' not in entry:
            assert load_pickle is not None, 'properties not loaded and no loader given'
            entry['properties'] = load_pickle(entry['properties_file'])
        cl = entry['properties']['class_locations']
        kept = {k: cl[k] for k in cl if k in keep}
        if not any(len(kept[k]) for k in kept):
            raise RuntimeError(f'case {case} has no voxels of classes {keep}')
        entry['properties']['class_locations'] = kept
    return dataset
