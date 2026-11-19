"""Build a SYNTHETIC LIBRARY in nnU-Net v1 preprocessed format for F3 (CPU only; no GPU, no training).

For each fold-0 TRAINING case (250) and each draw k, a synthetic T1 volume is rendered from the case's Task211 label map and body outline with the chosen renderer, then pushed through
the SAME nnU-Net preprocessing as the real data (same crop box, same resampling to the Task210 target spacing, same per-case z-score), and stored as float16 [image, label] .npy plus the
real case's properties (class_locations). The label channel is the real case's own preprocessed label and every item is asserted to be identical to it (alignment check).
Access rules: only fold-0 training cases are read; validation and external-centre cases are rejected. Output: <out>/<renderer>/nnUNetData_plans_v2.1_stage0/{key.npy,key.pkl} + manifest.json.
Usage: python build_synth_library.py <v1|v21> [--k 4] [--workers 4] [--limit N] [--out /raid2/sidhart/pansegnet/f3_library]
Run in the pansegnet env, CPU only (CUDA_VISIBLE_DEVICES empty)."""
import argparse
import hashlib
import json
import os
import pickle
import sys
import time
import zlib
from multiprocessing import get_context

import nibabel as nib
import numpy as np

sys.path.insert(0, '/raid2/sidhart/pansegnet/render')
from label_to_t1_renderer import PriorBank, derive_body_mask, render
from nnunet.preprocessing.preprocessing import GenericPreprocessor

R = '/raid2/sidhart/pansegnet'
P = f'{R}/nnunet_train'
T210 = f'{P}/raw/nnUNet_raw_data/Task210_PancreasT1MRI'
T211 = f'{P}/raw/nnUNet_raw_data/Task211_PancreasT1MRI_AnatPrior'
CROPPED = f'{P}/raw/nnUNet_cropped_data/Task210_PancreasT1MRI'
REAL = f'{P}/preprocessed/Task210_PancreasT1MRI/nnUNetData_plans_v2.1_stage0'
PLANS = pickle.load(open(f'{P}/preprocessed/Task210_PancreasT1MRI/nnUNetPlansv2.1_plans_3D.pkl', 'rb'))
TARGET_SPACING = np.array(PLANS['plans_per_stage'][0]['current_spacing'])
EXTERNAL_PREFIXES = ('AHN', 'MCA', 'NWU')
RENDERER_MODE = {'v1': 'calibrated_v1', 'v21': 'v2_1'}
OFFSET = {'v1': 11, 'v21': 21}
BANK = None


def preprocessor():
    return GenericPreprocessor(PLANS['normalization_schemes'], PLANS['use_mask_for_norm'], PLANS['transpose_forward'],
                               PLANS['dataset_properties']['intensityproperties'])


def preprocess_volume(case, vol_xyz):
    """vol_xyz: image on the ORIGINAL grid in nibabel order (x, y, z). Returns (preprocessed image float32 [1,...], preprocessed label [1,...])
    using the real case's crop box and label, exactly like nnU-Net's GenericPreprocessor._run_internal (identity transpose_forward)."""
    all_data = np.load(f'{CROPPED}/{case}.npz')['data']  # (C+1, z, y, x) as read by SimpleITK; last channel = label
    props = pickle.load(open(f'{CROPPED}/{case}.pkl', 'rb'))
    data, seg = all_data[:-1].copy(), all_data[-1:].copy()
    sl = tuple(slice(b[0], b[1]) for b in props['crop_bbox'])
    data[0] = np.transpose(vol_xyz, (2, 1, 0))[sl]
    assert PLANS['transpose_forward'] == [0, 1, 2]
    data, seg, _ = preprocessor().resample_and_normalize(data, TARGET_SPACING, props, seg, None)
    return data.astype(np.float32), seg


def load_case(case):
    im = nib.load(f'{T210}/imagesTr/{case}_0000.nii.gz')
    img = np.asarray(im.dataobj).astype(np.float32)
    lab = np.asarray(nib.load(f'{T211}/labelsTr/{case}.nii.gz').dataobj).astype(np.int16)
    return img, lab, derive_body_mask(img), tuple(float(z) for z in im.header.get_zooms()[:3])


def seed_for(case, k, renderer):
    return 10000 * k + zlib.crc32(case.encode()) % 100000 + OFFSET[renderer]


def build_case(args):
    case, renderer, ks, out = args
    img, lab, body, sp = load_case(case)
    real = np.load(f'{REAL}/{case}.npy', mmap_mode='r')
    props_real = pickle.load(open(f'{REAL}/{case}.pkl', 'rb'))
    entries = []
    for k in ks:
        key = f'{case}__{renderer}_k{k}'
        seed = seed_for(case, k, renderer)
        t0 = time.time()
        syn = render(lab, body, sp, np.random.default_rng(seed), mode=RENDERER_MODE[renderer], bank=BANK, exclude_case=case)
        data, seg = preprocess_volume(case, syn)
        assert data.shape[1:] == real.shape[1:], (data.shape, real.shape)
        assert np.array_equal(seg, np.asarray(real[-1:])), f'{key}: label differs from the real preprocessed label'  # exact alignment
        np.save(f'{out}/{key}.npy', np.vstack((data, seg)).astype(np.float16))
        props = dict(props_real)
        props['synthetic'] = dict(case=case, renderer=renderer, k=k, seed=seed)
        pickle.dump(props, open(f'{out}/{key}.pkl', 'wb'))
        entries.append(dict(key=key, case=case, k=k, seed=seed, renderer=renderer, seconds=round(time.time() - t0, 2),
                            image_mean=float(data.mean()), image_std=float(data.std())))
    return entries


def real_stats_task(case):
    from f1_realism import real_stats  # noqa: E402  (uses Task210 images + Task211 labels)
    return real_stats(case)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('renderer', choices=['v1', 'v21'])
    ap.add_argument('--k', type=int, default=4)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--out', default=f'{R}/f3_library')
    a = ap.parse_args()
    sp = pickle.load(open(f'{P}/preprocessed/Task210_PancreasT1MRI/splits_final.pkl', 'rb'))[0]
    train, val = sorted(sp['train']), set(sp['val'])
    assert len(train) == 250 and not (set(train) & val)
    assert not any(c.startswith(EXTERNAL_PREFIXES) for c in train)
    cases = train[:a.limit] if a.limit else train
    if a.limit:  # centre-mixed small subset for tests
        mcf = [c for c in train if c.startswith('MCF')][:a.limit // 2 + a.limit % 2]
        nyu = [c for c in train if c.startswith('NYU')][:a.limit // 2]
        cases = mcf + nyu
    out = f'{a.out}/{a.renderer}/nnUNetData_plans_v2.1_stage0'
    os.makedirs(out, exist_ok=True)
    global BANK
    BANK = PriorBank([])
    if a.renderer == 'v21':
        os.makedirs(f'{R}/f3_library', exist_ok=True)
        bank_pkl = f'{R}/f3_library/bank_stats_train250.pkl'  # shared by the test and the full builds (fold-0 training cases only)
        ctx = get_context('fork')
        if os.path.exists(bank_pkl):
            stats = pickle.load(open(bank_pkl, 'rb'))
        else:
            sys.path.insert(0, '/raid2/sidhart/pansegnet/render')
            with ctx.Pool(a.workers) as pool:
                stats = pool.map(real_stats_task, train)
            pickle.dump(stats, open(bank_pkl, 'wb'))
        BANK = PriorBank(stats)
        corr = json.load(open(f'{R}/f1_realism/v2_1_organ_correction.json'))
        BANK.organ_correction = corr
    tasks = [(c, a.renderer, list(range(a.k)), out) for c in cases]
    t0 = time.time()
    with get_context('fork').Pool(a.workers) as pool:
        res = pool.map(build_case, tasks)
    entries = [e for r in res for e in r]
    cfg_hash = hashlib.md5(json.dumps(dict(renderer=a.renderer, k=a.k, corr=getattr(BANK, 'organ_correction', {})), sort_keys=True).encode()).hexdigest()
    manifest = dict(renderer=a.renderer, renderer_mode=RENDERER_MODE[a.renderer], k_per_case=a.k, n_entries=len(entries), cases=len(cases),
                    fold0_train_only=True, target_spacing=TARGET_SPACING.tolist(), dtype='float16 [image, label]', config_hash=cfg_hash,
                    organ_correction=getattr(BANK, 'organ_correction', {}), bank_cases=len(BANK.stats), build_seconds=round(time.time() - t0, 1), entries=entries)
    json.dump(manifest, open(f'{out}/manifest.json', 'w'), indent=1)
    print(f'LIBRARY_DONE {a.renderer}: {len(entries)} volumes from {len(cases)} cases in {time.time() - t0:.0f}s -> {out}', flush=True)


if __name__ == '__main__':
    main()
