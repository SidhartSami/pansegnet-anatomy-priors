"""Phase 4 FEASIBILITY PROTOTYPE (CPU only, no training, no GPU): SynthSeg-style rendering of T1-like images from label maps.

Label map = ground-truth pancreas + reliable TotalSegmentator organs (+ 'body' and 'air' classes) of fold-0 TRAINING cases only
(validation and external cases are never used). Two contrast models are rendered and compared:
  unconstrained : every class mean drawn independently from U(0.05, 1.0)  (classic domain randomisation)
  calibrated    : class means = calibrated T1 priors (from reliable training cases) x one global gain x per-class jitter
Common: voxel-wise Gaussian texture (class CV), smooth multiplicative bias field, in-plane + through-plane blur (resolution
randomisation), gamma. Outputs: a montage PNG (real vs synthetic) and contrast-ordering statistics (pancreas vs liver/spleen).
Usage: python synth_t1_prototype.py <out_dir> (pansegnet env; needs the tsmr site-packages on path for the TS class map)
"""
import csv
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

sys.path.insert(0, '/raid2/sidhart/envs/tsmr/lib/python3.10/site-packages')
from totalsegmentator.map_to_binary import class_map

R = '/raid2/sidhart/pansegnet'
T = f'{R}/nnunet_train/raw/nnUNet_raw_data/Task210_PancreasT1MRI'
N2I = {v: k for k, v in class_map['total_mr'].items()}
ORG = ['liver', 'spleen', 'stomach', 'duodenum', 'kidney_left', 'kidney_right', 'gallbladder', 'aorta', 'inferior_vena_cava',
       'portal_vein_and_splenic_vein', 'adrenal_gland_left', 'adrenal_gland_right', 'small_bowel', 'colon']
# class order: 0 air, 1 body(other tissue), 2 pancreas, 3.. organs
CLASSES = ['air', 'body', 'pancreas'] + ORG
# calibrated priors: mean intensity relative to the 99.5th percentile (median over 42 reliable fold-0 training cases);
# organs not measured (duodenum, gallbladder, adrenals, portal vein) are set to plausible soft-tissue values (UNMEASURED).
PRIOR = dict(air=0.02, body=0.18, pancreas=0.57, liver=0.44, spleen=0.67, stomach=0.44, duodenum=0.45, kidney_left=0.75,
             kidney_right=0.78, gallbladder=0.30, aorta=0.95, inferior_vena_cava=0.53, portal_vein_and_splenic_vein=0.60,
             adrenal_gland_left=0.45, adrenal_gland_right=0.45, small_bowel=0.51, colon=0.32)
CV = dict(air=0.5, body=0.35, pancreas=0.20, liver=0.17, spleen=0.16, kidney_left=0.27, kidney_right=0.27, stomach=0.5,
          aorta=0.10, inferior_vena_cava=0.30, small_bowel=0.40, colon=0.44)


def label_map(case, ts_dir):
    a = np.asarray(nib.load(f'{T}/imagesTr/{case}_0000.nii.gz').dataobj).astype(np.float32)
    ts = np.asarray(nib.load(f'{ts_dir}/{case}.nii.gz').dataobj)
    gt = np.asarray(nib.load(f'{T}/labelsTr/{case}.nii.gz').dataobj) > 0
    lab = np.zeros(a.shape, np.int16)
    lab[a > np.percentile(a, 30)] = 1
    for k, n in enumerate(ORG):
        lab[ts == N2I[n]] = 3 + k
    lab[gt] = 2  # ground truth wins; TotalSegmentator's pancreas is never used
    return a, lab


def smooth_field(shape, rng, amp, coarse=(4, 4, 3)):
    f = rng.normal(0, 1, coarse)
    f = ndi.zoom(f, [s / c for s, c in zip(shape, coarse)], order=3)[:shape[0], :shape[1], :shape[2]]
    f = (f - f.mean()) / (f.std() + 1e-6)
    return np.exp(amp * f)


def render(lab, rng, mode):
    means = np.zeros(len(CLASSES))
    gain = np.exp(rng.normal(0, 0.25)) if mode == 'calibrated' else 1.0
    for i, n in enumerate(CLASSES):
        if mode == 'unconstrained':
            means[i] = rng.uniform(0.05, 1.0)
        else:
            means[i] = PRIOR[n] * gain * np.exp(rng.normal(0, 0.15))
    cv = np.array([CV.get(n, 0.25) for n in CLASSES])
    base = means[lab]
    img = base * (1 + cv[lab] * rng.normal(0, 1, lab.shape))
    img = img * smooth_field(lab.shape, rng, amp=rng.uniform(0.1, 0.4))
    sig = (rng.uniform(0.3, 1.1), rng.uniform(0.3, 1.1), rng.uniform(0.2, 0.9))  # in-plane x, y; through-plane (voxels)
    img = ndi.gaussian_filter(img, sig)
    img = np.clip(img, 0, None) ** rng.uniform(0.8, 1.3)
    return img / (np.percentile(img, 99.5) + 1e-6)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(0)
    train = set(pickle.load(open(f'{R}/nnunet_train/preprocessed/Task210_PancreasT1MRI/splits_final.pkl', 'rb'))[0]['train'])
    good = [r['case'] for r in csv.DictReader(open(f'{R}/anat_prior/ts_summary.csv'))
            if float(r['ts_pancreas_vs_gt_dice']) >= 0.5 and r['case'] in train]
    picks = [(c, f'{R}/anat_prior/ts_ml') for c in [x for x in good if x.startswith('NYU')][:2] + [x for x in good if x.startswith('MCF')][:1]]
    rep = f'{R}/anat_prior/ts_ml_repaired'
    if os.path.isdir(rep):
        for c in sorted(f[:-7] for f in os.listdir(rep) if f.endswith('.nii.gz') and 'tmp' not in f):
            if c in train:
                picks.append((c, rep))
                break
    print('cases', [c for c, _ in picks], flush=True)
    fig, ax = plt.subplots(len(picks), 5, figsize=(15, 3 * len(picks)))
    stats = {'unconstrained': [], 'calibrated': []}
    for r, (c, d) in enumerate(picks):
        real, lab = label_map(c, d)
        z = int(np.argwhere(lab == 2)[:, 2].mean())
        sl = (slice(None), slice(None), z)
        crop = np.argwhere(lab[sl] > 0)
        x0, x1 = crop[:, 0].min(), crop[:, 0].max()
        y0, y1 = crop[:, 1].min(), crop[:, 1].max()
        views = [('real', real / np.percentile(real, 99.5))] + [(m, render(lab, rng, m)) for m in ['unconstrained', 'unconstrained', 'calibrated', 'calibrated']]
        for k, (name, im) in enumerate(views):
            ax[r, k].imshow(np.rot90(im[sl][x0:x1, y0:y1]), cmap='gray', vmin=0, vmax=1)
            ax[r, k].set_title(f'{c} {name}', fontsize=8)
            ax[r, k].axis('off')
        for m in stats:  # contrast-ordering statistics over 100 random draws
            for _ in range(100):
                im = render(lab, rng, m)
                mp, ml, ms = (im[lab == 2].mean(), im[lab == 3].mean(), im[lab == 4].mean())
                stats[m].append((mp > ml, mp > ms))
    plt.tight_layout()
    plt.savefig(f'{out}/montage.png', dpi=70)
    real_stats = []
    for c, d in picks:
        real, lab = label_map(c, d)
        real_stats.append((real[lab == 2].mean() > real[lab == 3].mean(), real[lab == 2].mean() > real[lab == 4].mean()))
    res = {'real(n=%d cases)' % len(picks): [float(np.mean([s[0] for s in real_stats])), float(np.mean([s[1] for s in real_stats]))]}
    for m, v in stats.items():
        res[m] = [float(np.mean([s[0] for s in v])), float(np.mean([s[1] for s in v]))]
    print('fraction pancreas brighter than [liver, spleen]:', json.dumps(res))
    json.dump(res, open(f'{out}/ordering_stats.json', 'w'))
    print('PROTO_DONE', flush=True)


if __name__ == '__main__':
    main()
