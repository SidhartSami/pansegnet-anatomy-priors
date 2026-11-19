"""CPU tests for pancreas-centred foreground sampling and key plumbing, using nnU-Net's REAL DataLoader3D and augmentation pipeline on
a small synthetic dataset (nothing from the real data is read)."""
import os
import pickle
import tempfile
from collections import OrderedDict

os.environ['nnUNet_n_proc_DA'] = '1'
import numpy as np
import torch

from nnunet.training.dataloading.dataset_loading import DataLoader3D
from nnunet.training.loss_functions.deep_supervision import MultipleOutputLoss2
from nnunet.training.loss_functions.partial_label_loss import (PartialLabelDCandCE, class_names_from_dataset_json,
                                                               restrict_class_locations)

SHAPE = (96, 96, 48)
PATCH = (32, 32, 16)
CORNERS = [(14, 14, 8), (80, 14, 8), (14, 80, 8), (80, 80, 8), (47, 47, 40)]  # centre of each organ blob (far apart)


def sphere(shape, c, r):
    g = np.indices(shape)
    return ((g[0] - c[0]) ** 2 + (g[1] - c[1]) ** 2 + (g[2] - c[2]) ** 2) <= r * r


def build(folder, n_cases=6, organs=(2, 3, 4, 5), seed=0):
    rng = np.random.RandomState(seed)
    ds = OrderedDict()
    for i in range(n_cases):
        seg = np.zeros(SHAPE, np.float32)
        pc = (int(rng.randint(30, 66)), int(rng.randint(30, 66)), int(rng.randint(14, 34)))
        seg[sphere(SHAPE, pc, 5)] = 1
        for k, c in zip(organs, CORNERS):
            seg[sphere(SHAPE, c, 5) & (seg == 0)] = k
        img = rng.rand(*SHAPE).astype(np.float32)
        name = f'case{i}'
        np.save(os.path.join(folder, name + '.npy'), np.stack([img, seg]))
        loc = {int(k): np.argwhere(seg == k) for k in np.unique(seg) if k > 0}
        props = {'class_locations': loc}
        pickle.dump(props, open(os.path.join(folder, name + '.pkl'), 'wb'))
        ds[name] = OrderedDict(data_file=os.path.join(folder, name + '.npz'), properties_file=os.path.join(folder, name + '.pkl'),
                               properties=props)
    return ds


def loader(ds, bs=2):
    return DataLoader3D(ds, PATCH, PATCH, bs, oversample_foreground_percent=1.0)


def pancreas_fraction(dl, n=250):
    got = 0
    tot = 0
    for _ in range(n):
        b = dl.generate_train_batch()
        for j in range(b['seg'].shape[0]):
            got += int((b['seg'][j, 0] == 1).any())
            tot += 1
    return got / tot


def test_unrestricted_sampling_dilutes_pancreas_patches():
    with tempfile.TemporaryDirectory() as d:
        ds = build(d)
        np.random.seed(0)
        frac = pancreas_fraction(loader(ds))
    assert frac < 0.4, frac  # with 4 organ classes the pancreas is chosen about 1 time in 5


def test_restriction_centres_every_forced_patch_on_pancreas():
    with tempfile.TemporaryDirectory() as d:
        ds = build(d)
        restrict_class_locations(ds, keep=(1,))
        np.random.seed(0)
        frac = pancreas_fraction(loader(ds))
    assert frac > 0.97, frac


def test_restriction_is_identity_on_pancreas_only_data():
    with tempfile.TemporaryDirectory() as d:
        ds = build(d, organs=())
        np.random.seed(1)
        a = [loader(ds).generate_train_batch()['seg'] for _ in range(1)]
        np.random.seed(1)
        la = loader(ds)
        ref = [la.generate_train_batch()['seg'] for _ in range(15)]
        restrict_class_locations(ds, keep=(1,))
        np.random.seed(1)
        lb = loader(ds)
        out = [lb.generate_train_batch()['seg'] for _ in range(15)]
    assert all(np.array_equal(r, o) for r, o in zip(ref, out))  # same RNG -> identical patches: baseline behaviour preserved


def test_restriction_raises_without_pancreas_voxels():
    with tempfile.TemporaryDirectory() as d:
        ds = build(d)
        first = next(iter(ds))
        ds[first]['properties']['class_locations'].pop(1)
        try:
            restrict_class_locations(ds, keep=(1,))
            raise AssertionError('should have raised')
        except RuntimeError:
            pass


def test_dataloader_returns_case_keys():
    with tempfile.TemporaryDirectory() as d:
        ds = build(d)
        b = loader(ds).generate_train_batch()
    assert len(b['keys']) == 2 and all(k in ds for k in b['keys'])


def test_keys_survive_the_real_augmentation_pipeline():
    from nnunet.training.data_augmentation.data_augmentation_moreDA import get_moreDA_augmentation
    from nnunet.training.data_augmentation.default_data_augmentation import default_3D_augmentation_params
    with tempfile.TemporaryDirectory() as d:
        ds = build(d)
        params = dict(default_3D_augmentation_params)
        params['patch_size_for_spatialtransform'] = PATCH
        gen = None
        try:
            gen, _ = get_moreDA_augmentation(loader(ds), loader(ds), PATCH, params, deep_supervision_scales=[[1, 1, 1], [0.5, 0.5, 0.5]],
                                             pin_memory=False, use_nondetMultiThreadedAugmenter=False)
            b = next(gen)
        finally:
            if gen is not None and hasattr(gen, '_finish'):
                gen._finish()
    assert 'keys' in b and len(b['keys']) == 2 and all(k in ds for k in b['keys'])
    assert isinstance(b['target'], list) and len(b['target']) == 2 and b['data'].shape[0] == 2


def test_validity_tap_sets_validity_and_leaves_batch_unchanged():
    from nnunet.training.network_training.nnTransUNetTrainerV2_AnatPrior import _ValidityTap, nnTransUNetTrainerV2_AnatPrior as T
    t = object.__new__(T)  # bare instance: __init__ (which needs plans and GPU-side setup) is deliberately skipped
    t.loss = MultipleOutputLoss2(PartialLabelDCandCE(), [1.0, 0.5])
    t._class_names = class_names_from_dataset_json({'labels': {'0': 'background', '1': 'pancreas', '2': 'liver'}})
    t._validity_json = {'a': {'liver': True}, 'b': {'liver': False}}
    batch = {'data': torch.zeros(2, 1, 4, 4, 4), 'target': [torch.zeros(2, 1, 4, 4, 4)], 'keys': ['a', 'b']}
    tapped = next(_ValidityTap(iter([batch]), t))
    assert tapped is batch  # yielded unchanged
    assert t.loss.loss.validity.tolist() == [[True, True, True], [True, True, False]]
