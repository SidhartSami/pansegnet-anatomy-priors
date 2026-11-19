"""F1 visual comparison (training-fold cases of the evaluation half B only). Renders each case with the requested modes (seed 0), draws an
overview slice and two zooms (kidney, unlabelled tissue / body wall). Also prints the contrast-ordering fractions from the saved F1 stats.
Usage: python f1_montage.py <out_png_prefix> <mode> [<mode> ...]   (modes: unconstrained calibrated_v1 v2 v2_1)"""
import json
import os
import pickle
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f1_realism import OUT, load_case
from label_to_t1_renderer import ORGANS, PriorBank, inplane_edt, render

prefix = sys.argv[1]
modes = sys.argv[2:]
st = pickle.load(open(f'{OUT}/stats.pkl', 'rb'))
bank = PriorBank(st['bank'])
if os.path.exists(f'{OUT}/v2_1_organ_correction.json'):
    bank.organ_correction = json.load(open(f'{OUT}/v2_1_organ_correction.json'))
B = st['B']
T210 = '/raid2/sidhart/pansegnet/nnunet_train/raw/nnUNet_raw_data/Task210_PancreasT1MRI'
code = lambda c: ''.join(nib.aff2axcodes(nib.load(f'{T210}/imagesTr/{c}_0000.nii.gz').affine))
nyu = [c for c in B if c.startswith('NYU')][0]
ras = [c for c in B if c.startswith('MCF') and code(c) == 'RAS']
lps = [c for c in B if c.startswith('MCF') and code(c) == 'LPS'][0]
cases = [nyu] + ras[:1] + [lps]
print('cases', cases, '(third = repaired LPS-header case)')
cols = ['real'] + modes
fig, ax = plt.subplots(len(cases), len(cols), figsize=(3.1 * len(cols), 3.0 * len(cases)))
fig2, ax2 = plt.subplots(len(cases), 2 * len(cols), figsize=(2.2 * 2 * len(cols), 2.4 * len(cases)))
KL = 2 + ORGANS.index('kidney_left')
for r, c in enumerate(cases):
    img, lab, body, sp = load_case(c)
    ref = np.percentile(img[body], 99.5)
    views = {'real': img / ref}
    for m in modes:
        views[m] = render(lab, body, sp, np.random.default_rng(0), mode=('v2' if m.startswith('v2') else m), bank=bank, exclude_case=c) if m != 'v2_1' else \
            render(lab, body, sp, np.random.default_rng(0), mode='v2_1', bank=bank, exclude_case=c)
    z = int(np.argwhere(lab == 1)[:, 2].mean())
    w = np.argwhere(body[:, :, z])
    x0, x1, y0, y1 = w[:, 0].min(), w[:, 0].max(), w[:, 1].min(), w[:, 1].max()
    kz = int(np.argwhere(lab == KL)[:, 2].mean()) if (lab == KL).any() else z
    kc = ndi.center_of_mass(lab[:, :, kz] == KL) if (lab[:, :, kz] == KL).any() else (img.shape[0] // 2, img.shape[1] // 2)
    d_org = inplane_edt(~(lab > 0), sp)
    sub = (body & (d_org > 0))[:, :, z]
    far = np.unravel_index(np.argmax(np.where(ndi.binary_erosion(body[:, :, z], iterations=6), d_org[:, :, z], 0)), sub.shape)
    for k, name in enumerate(cols):
        im = views[name]
        ax[r, k].imshow(np.rot90(im[:, :, z][x0:x1, y0:y1]), cmap='gray', vmin=0, vmax=1.05)
        ax[r, k].set_title(f'{c} {name}', fontsize=7)
        ax[r, k].axis('off')
        a = ax2[r, 2 * k]
        h = 22
        xs, ys = int(kc[0]), int(kc[1])
        a.imshow(np.rot90(im[:, :, kz][max(0, xs - h):xs + h, max(0, ys - h):ys + h]), cmap='gray', vmin=0, vmax=1.05)
        a.set_title(f'{name}: kidney', fontsize=6)
        a.axis('off')
        a = ax2[r, 2 * k + 1]
        h = 32
        a.imshow(np.rot90(im[:, :, z][max(0, far[0] - h):far[0] + h, max(0, far[1] - h):far[1] + h]), cmap='gray', vmin=0, vmax=1.05)
        a.set_title(f'{name}: tissue', fontsize=6)
        a.axis('off')
fig.tight_layout()
fig.savefig(f'{prefix}_overview.png', dpi=55)
fig2.tight_layout()
fig2.savefig(f'{prefix}_zoom.png', dpi=55)
# contrast-ordering fractions from the saved F1 statistics (all evaluation cases)
real = [s for s in st['real_B']]
ok = lambda s, a, b: (s['organ_mean'].get(a, np.nan) > s['organ_mean'].get(b, np.nan)) if np.isfinite(s['organ_mean'].get(a, np.nan)) and np.isfinite(s['organ_mean'].get(b, np.nan)) else None
for label, A, Bn in [('pancreas > liver', 'pancreas', 'liver'), ('pancreas > spleen', 'pancreas', 'spleen'), ('pancreas > small_bowel', 'pancreas', 'small_bowel')]:
    out = {}
    v = [ok(s, A, Bn) for s in real]
    v = [x for x in v if x is not None]
    out['real'] = f'{np.mean(v):.2f} (n={len(v)})'
    for m in ['unconstrained', 'calibrated_v1', 'v2', 'v2_1']:
        sy = [s for s in st['synth'] if s['mode'] == m]
        if sy:
            v = [x for x in (ok(s, A, Bn) for s in sy) if x is not None]
            out[m] = f'{np.mean(v):.2f} (n={len(v)})'
    print(label, out)
print('MONTAGE_DONE')
