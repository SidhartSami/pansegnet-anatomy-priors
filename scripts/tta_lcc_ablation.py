"""TTA x LargestConnectedComponent ablation on the fold-0 validation cases (63) of Task210, for 3 trained models.
TTA-on predictions = existing validation_raw (nnU-Net default mirror TTA). TTA-off = fresh nnUNet_predict --disable_tta.
Run with CUDA_VISIBLE_DEVICES set and train_env.sh sourced. Everything stays under /raid2/sidhart/pansegnet."""
import csv
import json
import os
import pickle
import subprocess
import sys

import nibabel as nib
import numpy as np
from medpy.metric.binary import hd95
from scipy import ndimage as ndi

R = '/raid2/sidhart/pansegnet'
TASK = 'Task210_PancreasT1MRI'
RES = f'{R}/nnunet_train/results/nnUNet/3d_fullres/{TASK}'
RAW = f'{R}/nnunet_train/raw/nnUNet_raw_data/{TASK}'
OUT = f'{R}/predictions/ablation'
TRAINERS = ['nnTransUNetTrainerV2', 'nnUNetTrainerV2_600ep', 'nnUNetTrainerV2']
val = sorted(pickle.load(open(f'{R}/nnunet_train/preprocessed/{TASK}/splits_final.pkl', 'rb'))[0]['val'])
assert len(val) == 63, len(val)

inp = f'{OUT}/imagesVal'
os.makedirs(inp, exist_ok=True)
for c in val:
    dst = f'{inp}/{c}_0000.nii.gz'
    if not os.path.exists(dst):
        os.symlink(f'{RAW}/imagesTr/{c}_0000.nii.gz', dst)

# 1) TTA-off predictions (skipped if already complete)
for t in TRAINERS:
    od = f'{OUT}/{t}/notta'
    os.makedirs(od, exist_ok=True)
    if len([f for f in os.listdir(od) if f.endswith('.nii.gz')]) >= 63:
        print('skip predict', t, flush=True)
        continue
    print('predict (no TTA)', t, flush=True)
    subprocess.run(['nnUNet_predict', '-i', inp, '-o', od, '-t', '210', '-m', '3d_fullres', '-f', '0',
                    '-tr', t, '--disable_tta'], check=True)


def lcc(m):
    lab, n = ndi.label(m)
    if n <= 1:
        return m
    sizes = ndi.sum(m, lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


rows = []
for t in TRAINERS:
    srcs = {'on': f'{RES}/{t}__nnUNetPlansv2.1/fold_0/validation_raw', 'off': f'{OUT}/{t}/notta'}
    for c in val:
        gt_img = nib.load(f'{RAW}/labelsTr/{c}.nii.gz')
        gt = np.asarray(gt_img.dataobj) > 0
        sp = gt_img.header.get_zooms()[:3]
        for tta, d in srcs.items():
            p = np.asarray(nib.load(f'{d}/{c}.nii.gz').dataobj) > 0
            for use_lcc in (False, True):
                q = lcc(p) if use_lcc else p
                try:
                    h = float(hd95(q, gt, voxelspacing=sp))
                except Exception:
                    h = float('nan')
                rows.append(dict(trainer=t, tta=tta, lcc=int(use_lcc), case=c, dice=dice(q, gt), hd95=h))
    print('evaluated', t, flush=True)

with open(f'{OUT}/ablation_percase.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

print('\ntrainer                 tta lcc  Dice    HD95')
for t in TRAINERS:
    for tta in ('on', 'off'):
        for l in (0, 1):
            r = [x for x in rows if x['trainer'] == t and x['tta'] == tta and x['lcc'] == l]
            print(f"{t:24s}{tta:4s}{l:3d}  {np.mean([x['dice'] for x in r]):.4f}  {np.nanmean([x['hd95'] for x in r]):.3f}")
print('DONE', flush=True)
