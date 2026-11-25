"""Arm C: PanSegNet with conventional domain randomisation (real images only, binary pancreas task, Task210).
Identical to the baseline trainer in every respect (architecture, plans, loss, sampling, schedule, optimiser, final-epoch checkpoint) EXCEPT that four intensity/resolution augmentations are added to the
TRAINING pipeline (the experiment plan arm C; Ouyang et al. 2020 random convolution, Thaler et al. 2021, SynthSeg-style randomisation of contrast and resolution):
  1. random monotone intensity remapping (p 0.5)            2. smooth multiplicative bias field (p 0.5)
  3. through-plane Gaussian blur along z, sigma 0.5-1.5 voxels (p 0.4)   4. random 3x3x3 convolution mixed with the original (p 0.5)
Only the 'data' key is touched (labels never). Validation data is not augmented (the validation generator is nnU-Net's unchanged one). The baseline augmentation code is reused by an ASSERTED source patch
(one insertion line), so nothing else in the pipeline changes. Seed from DOMRAND_SEED (default 12345); DOMRAND_SMOKE=1 runs 1 epoch of 20 iterations.
"""
import inspect
import json
import os
import random

import numpy as np
import torch
from batchgenerators.transforms.abstract_transforms import AbstractTransform
from batchgenerators.utilities.file_and_folder_operations import join, maybe_mkdir_p
from scipy import ndimage as ndi

import nnunet.training.data_augmentation.data_augmentation_moreDA as moreDA
import nnunet.training.network_training.nnTransUNetTrainerV2 as parent_module
from nnunet.training.network_training.nnTransUNetTrainerV2 import nnTransUNetTrainerV2


def _restandardise(new, old):
    """Return `new` with the mean and standard deviation of `old` (keeps the z-scored scale that the network was normalised to)."""
    s_new = new.std()
    if s_new < 1e-6:
        return old
    return (new - new.mean()) / s_new * old.std() + old.mean()


class RandomMonotoneIntensityRemap(AbstractTransform):
    def __init__(self, p_per_sample=0.5, n_knots=6, data_key='data'):
        self.p, self.n_knots, self.key = p_per_sample, n_knots, data_key

    def __call__(self, **data_dict):
        d = data_dict[self.key]
        for b in range(d.shape[0]):
            if np.random.uniform() >= self.p:
                continue
            for c in range(d.shape[1]):
                x = d[b, c]
                # knots in VALUE space (quantile knots collapse when a large part of the patch is constant zero padding and would silently skip the transform)
                lo, hi = np.percentile(x, [1, 99])
                xk = np.unique(np.concatenate([[x.min()], np.linspace(lo, hi, self.n_knots - 2), [x.max()]]))
                if len(xk) < 3:
                    continue
                inc = np.random.uniform(0.3, 1.7, len(xk) - 1) * np.diff(xk)  # positive increments => monotone curve
                yk = np.concatenate([[xk[0]], xk[0] + np.cumsum(inc)])
                d[b, c] = _restandardise(np.interp(x, xk, yk).astype(x.dtype), x)
        data_dict[self.key] = d
        return data_dict


class RandomBiasField(AbstractTransform):
    def __init__(self, p_per_sample=0.5, grid=(3, 5, 5), sigma=(0.1, 0.4), shift=2.0, data_key='data'):
        self.p, self.grid, self.sigma, self.shift, self.key = p_per_sample, grid, sigma, shift, data_key

    def __call__(self, **data_dict):
        d = data_dict[self.key]
        for b in range(d.shape[0]):
            if np.random.uniform() >= self.p:
                continue
            small = np.random.normal(0, np.random.uniform(*self.sigma), self.grid)
            f = ndi.zoom(small, [t / g for t, g in zip(d.shape[2:], self.grid)], order=1)
            f = np.exp(f[:d.shape[2], :d.shape[3], :d.shape[4]]).astype(d.dtype)
            for c in range(d.shape[1]):
                d[b, c] = (d[b, c] + self.shift) * f - self.shift  # approximate raw-intensity multiplication of a z-scored image
        data_dict[self.key] = d
        return data_dict


class ThroughPlaneBlur(AbstractTransform):
    def __init__(self, p_per_sample=0.4, sigma=(0.5, 1.5), data_key='data'):
        self.p, self.sigma, self.key = p_per_sample, sigma, data_key

    def __call__(self, **data_dict):
        d = data_dict[self.key]
        for b in range(d.shape[0]):
            if np.random.uniform() >= self.p:
                continue
            s = np.random.uniform(*self.sigma)
            for c in range(d.shape[1]):
                d[b, c] = ndi.gaussian_filter1d(d[b, c], s, axis=0, mode='nearest')
        data_dict[self.key] = d
        return data_dict


class RandomConvolution(AbstractTransform):
    def __init__(self, p_per_sample=0.5, data_key='data'):
        self.p, self.key = p_per_sample, data_key

    def __call__(self, **data_dict):
        d = data_dict[self.key]
        for b in range(d.shape[0]):
            if np.random.uniform() >= self.p:
                continue
            k = np.random.normal(0, 1, (3, 3, 3)).astype(np.float32)
            k /= max(np.abs(k).sum(), 1e-6)
            a = np.random.uniform(0.0, 1.0)
            for c in range(d.shape[1]):
                x = d[b, c]
                d[b, c] = _restandardise(a * x + (1 - a) * ndi.convolve(x, k, mode='nearest'), x)
        data_dict[self.key] = d
        return data_dict


def extra_transforms():
    return [RandomMonotoneIntensityRemap(0.5), RandomBiasField(0.5), ThroughPlaneBlur(0.4), RandomConvolution(0.5)]


def _build_patched_moreDA():
    src = inspect.getsource(moreDA.get_moreDA_augmentation)
    marker = "    tr_transforms.append(GaussianNoiseTransform(p_per_sample=0.1))\n"
    assert src.count(marker) == 1, 'baseline augmentation source changed: refusing to patch'
    patched = src.replace(marker, "    for _t in extra_transforms():\n        tr_transforms.append(_t)\n" + marker)
    ns = dict(moreDA.__dict__)
    ns['extra_transforms'] = extra_transforms
    exec(compile(patched, '<domrand_moreDA>', 'exec'), ns)
    return ns['get_moreDA_augmentation']


class nnTransUNetTrainerV2_DomRand(nnTransUNetTrainerV2):
    def __init__(self, plans_file, fold, output_folder=None, dataset_directory=None, batch_dice=False, stage=None,
                 unpack_data=True, deterministic=True, fp16=False):
        super().__init__(plans_file, fold, output_folder, dataset_directory, batch_dice, stage, unpack_data, deterministic, fp16)
        self.dr_seed = int(os.environ.get('DOMRAND_SEED', '12345'))
        random.seed(self.dr_seed)
        np.random.seed(self.dr_seed)
        torch.manual_seed(self.dr_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.dr_seed)
        self.dr_smoke = os.environ.get('DOMRAND_SMOKE') == '1'
        if self.dr_smoke:
            self.max_num_epochs, self.num_batches_per_epoch, self.num_val_batches_per_epoch = 1, 20, 5

    def initialize(self, training=True, force_load_plans=False):
        original = parent_module.get_moreDA_augmentation
        parent_module.get_moreDA_augmentation = _build_patched_moreDA()  # only for the duration of this call; restored below
        try:
            super().initialize(training, force_load_plans)
        finally:
            parent_module.get_moreDA_augmentation = original
        if training:
            train, val = set(self.dataset_tr.keys()), set(self.dataset_val.keys())
            assert len(train) == 250 and len(val) == 63 and not (train & val)
            assert not any(k.startswith(('AHN', 'MCA', 'NWU')) for k in train | val)
            eff = dict(trainer=type(self).__name__, seed=self.dr_seed, smoke=self.dr_smoke, max_num_epochs=int(self.max_num_epochs),
                       num_batches_per_epoch=int(self.num_batches_per_epoch), initial_lr=float(self.initial_lr), batch_dice=bool(self.batch_dice),
                       extra_augmentations=[type(t).__name__ + ' p=' + str(getattr(t, 'p', None)) for t in extra_transforms()],
                       n_train=len(train), n_val=len(val), output_folder=self.output_folder)
            maybe_mkdir_p(self.output_folder)
            with open(join(self.output_folder, 'domrand_config_effective.json'), 'w') as f:
                json.dump(eff, f, indent=1)
            self.print_to_log_file('DOMRAND effective config: ' + json.dumps(eff))
