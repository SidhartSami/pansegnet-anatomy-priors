"""CPU tests for the F3 synthetic library and loader integration (server, pansegnet env, GPU hidden). Reads only fold-0 TRAINING cases.
Needs a small test library built with: build_synth_library.py v1|v21 --k 2 --limit 4 --out /raid2/sidhart/pansegnet/f3_library_test"""
import glob
import json
import os
import pickle
import sys
import tempfile
from collections import OrderedDict

import numpy as np

sys.path.insert(0, '/raid2/sidhart/pansegnet/f3')
sys.path.insert(0, '/raid2/sidhart/pansegnet/render')
import build_synth_library as B  # noqa: E402
from nnunet.training.dataloading.dataset_loading import DataLoader3D  # noqa: E402
from nnunet.training.network_training.nnTransUNetTrainerV2_F3 import (load_library, mixed_key_list, read_config)  # noqa: E402

TEST_LIB = '/raid2/sidhart/pansegnet/f3_library_test'
CASES = ['MCF_0013', 'NYU_0001']  # fold-0 training cases (one per centre)
SPLIT = pickle.load(open(f'{B.P}/preprocessed/Task210_PancreasT1MRI/splits_final.pkl', 'rb'))[0]
TRAIN, VAL = set(SPLIT['train']), set(SPLIT['val'])


def libs():
    return {r: f'{TEST_LIB}/{r}/nnUNetData_plans_v2.1_stage0' for r in ('v1', 'v21')}


def test_cases_used_are_training_cases():
    assert all(c in TRAIN and c not in VAL for c in CASES)


def test_axis_order_and_crop_box_match_nnunet_cropped_data():
    import nibabel as nib
    for c in CASES:
        img = np.asarray(nib.load(f'{B.T210}/imagesTr/{c}_0000.nii.gz').dataobj).astype(np.float32)
        cropped = np.load(f'{B.CROPPED}/{c}.npz')['data']
        props = pickle.load(open(f'{B.CROPPED}/{c}.pkl', 'rb'))
        sl = tuple(slice(b[0], b[1]) for b in props['crop_bbox'])
        assert np.array_equal(np.transpose(img, (2, 1, 0))[sl], cropped[0]), c


def test_my_preprocessing_reproduces_nnunet_preprocessed_real_data():
    import nibabel as nib
    for c in CASES:
        img = np.asarray(nib.load(f'{B.T210}/imagesTr/{c}_0000.nii.gz').dataobj).astype(np.float32)
        data, seg = B.preprocess_volume(c, img)
        real = np.load(f'{B.REAL}/{c}.npy', mmap_mode='r')
        assert data.shape[1:] == real.shape[1:]
        assert np.abs(data[0] - real[0]).max() < 1e-3, np.abs(data[0] - real[0]).max()  # same resampling and z-score as nnU-Net's own run
        assert np.array_equal(seg, np.asarray(real[-1:]))


def test_library_items_are_aligned_with_real_labels_and_not_trivial():
    for r, root in libs().items():
        m = json.load(open(f'{root}/manifest.json'))
        assert m['fold0_train_only'] and len(m['entries']) >= 8
        for e in m['entries']:
            x = np.load(f'{root}/{e["key"]}.npy')
            real = np.load(f'{B.REAL}/{e["case"]}.npy', mmap_mode='r')
            assert x.dtype == np.float16 and x.shape == real.shape
            assert np.array_equal(x[-1].astype(np.float32), np.asarray(real[-1]))  # label channel identical to the real label
            img, seg = x[0].astype(np.float32), x[-1]
            assert np.isfinite(img).all() and abs(img.mean()) < 0.2 and 0.7 < img.std() < 1.3  # per-case z-score
            assert abs(img[seg == 1].mean() - img[seg == 0].mean()) > 0.3  # the pancreas is distinguishable from its surroundings
            assert e['case'] in TRAIN and e['case'] not in VAL and not e['case'].startswith(B.EXTERNAL_PREFIXES)


def test_library_build_is_reproducible():
    with tempfile.TemporaryDirectory() as d:
        B.BANK = B.PriorBank([])
        e1 = B.build_case((CASES[0], 'v1', [0], d))
        a = np.load(f'{d}/{e1[0]["key"]}.npy')
        e2 = B.build_case((CASES[0], 'v1', [0], d))
        b = np.load(f'{d}/{e2[0]["key"]}.npy')
        assert a.tobytes() == b.tobytes()
        e3 = B.build_case((CASES[0], 'v1', [1], d))
        assert np.abs(np.load(f'{d}/{e3[0]["key"]}.npy').astype(np.float32)[0] - a.astype(np.float32)[0]).mean() > 1e-3  # different draw differs


def test_loader_reads_synthetic_and_real_items_with_the_standard_dataloader():
    plans = pickle.load(open(f'{B.P}/preprocessed/Task210_PancreasT1MRI/nnUNetPlansv2.1_plans_3D.pkl', 'rb'))
    patch = tuple(int(x) for x in plans['plans_per_stage'][0]['patch_size'])
    real_ds = OrderedDict()
    for c in CASES:
        real_ds[c] = OrderedDict(data_file=f'{B.REAL}/{c}.npz', properties_file=f'{B.REAL}/{c}.pkl', properties=pickle.load(open(f'{B.REAL}/{c}.pkl', 'rb')))
    for r, root in libs().items():
        lib, man = load_library(root, TRAIN, VAL)
        both = OrderedDict(list(real_ds.items()) + list(lib.items()))
        dl = DataLoader3D(both, patch, patch, 2, oversample_foreground_percent=1.0, pad_mode='constant', memmap_mode='r')
        dl.list_of_keys = mixed_key_list(list(real_ds.keys()), list(lib.keys()), 0.5)
        np.random.seed(0)
        syn = 0
        tot = 0
        for _ in range(40):
            b = dl.generate_train_batch()
            assert b['data'].dtype == np.float32 and b['data'].shape == (2, 1, *patch) and np.isfinite(b['data']).all()
            for j, k in enumerate(b['keys']):
                tot += 1
                syn += '__' in k
                assert (b['seg'][j, 0] == 1).any(), k  # forced-foreground patches are pancreas-centred for real and synthetic items alike
        assert 0.3 < syn / tot < 0.7, syn / tot


def test_mixed_key_list_proportions():
    real, synth = [f'r{i}' for i in range(250)], [f's{i}' for i in range(1000)]
    for p in (0.25, 0.5, 0.75):
        L = mixed_key_list(real, synth, p)
        frac = np.mean([k.startswith('s') for k in L])
        assert abs(frac - p) < 0.02, (p, frac)


def test_training_fold_only_guard_rejects_validation_and_external_cases():
    for bad in (sorted(VAL)[0], 'NWU_0001', 'AHN_0003', 'MCA_0007'):
        with tempfile.TemporaryDirectory() as d:
            np.save(f'{d}/{bad}__v1_k0.npy', np.zeros((2, 2, 2, 2), np.float16))
            pickle.dump({}, open(f'{d}/{bad}__v1_k0.pkl', 'wb'))
            json.dump({'entries': [{'key': f'{bad}__v1_k0', 'case': bad}]}, open(f'{d}/manifest.json', 'w'))
            try:
                load_library(d, TRAIN, VAL)
                raise RuntimeError('guard did not fire for ' + bad)
            except AssertionError:
                pass


def test_config_validation_and_arm_comparability():
    cfgdir = os.environ.get('F3_CONFIG_DIR', '/raid2/sidhart/pansegnet/f3/configs')
    files = sorted(glob.glob(f'{cfgdir}/f3_*.json'))
    assert len(files) >= 4, files
    cfgs = {os.path.basename(f): json.load(open(f)) for f in files}
    shared = ['seed', 'epochs', 'iters_per_epoch', 'val_iters_per_epoch', 'batch_log_limit']
    first = next(iter(cfgs.values()))
    for n, c in cfgs.items():
        assert all(c[k] == first[k] for k in shared), n  # arms differ only in mode / renderer / p / library
        assert c['mode'] in ('real', 'synth', 'mixed')
    old = os.environ.get('F3_CONFIG')
    try:
        for bad in ({**first, 'mode': 'nonsense'}, {**first, 'mode': 'mixed', 'renderer': 'v1', 'p': 1.5}, {**first, 'epochs': 0}):
            with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f:
                json.dump(bad, f)
            os.environ['F3_CONFIG'] = f.name
            try:
                read_config()
                raise RuntimeError('invalid config accepted')
            except AssertionError:
                pass
    finally:
        if old is None:
            os.environ.pop('F3_CONFIG', None)
        else:
            os.environ['F3_CONFIG'] = old
