"""Option A step 2: build nnU-Net Task211 = Task210 images + labels {1: GT pancreas, 2..15: neighbouring-organ pseudo-labels}.
Ground truth wins any overlap. TotalSegmentator's pancreas is NOT used. Sanity gates abort on bad pseudo-labels.
Run in the pansegnet env."""
import json
import os
import sys

import nibabel as nib
import numpy as np

R = '/raid2/sidhart/pansegnet'
SRC = f'{R}/nnunet_train/raw/nnUNet_raw_data/Task210_PancreasT1MRI'
DST = f'{R}/nnunet_train/raw/nnUNet_raw_data/Task211_PancreasT1MRI_AnatPrior'
TS = f'{R}/anat_prior/ts_ml'
NEIGH = ['liver', 'spleen', 'stomach', 'duodenum', 'kidney_left', 'kidney_right', 'gallbladder', 'aorta',
         'inferior_vena_cava', 'portal_vein_and_splenic_vein', 'adrenal_gland_left', 'adrenal_gland_right',
         'small_bowel', 'colon']
BIG = ['liver', 'spleen', 'kidney_left', 'kidney_right']  # should be visible in most abdominal T1 FOVs

# TotalSegmentator total_mr class ids, read from the installed package via a json handed over by the pipeline
ids = json.load(open(f'{R}/anat_prior/ts_name2id.json'))
os.makedirs(f'{DST}/imagesTr', exist_ok=True)
os.makedirs(f'{DST}/labelsTr', exist_ok=True)
cases = sorted(f[:-len('_0000.nii.gz')] for f in os.listdir(f'{SRC}/imagesTr') if f.endswith('_0000.nii.gz'))
nonempty = {n: 0 for n in NEIGH}
bad = []
for c in cases:
    img_dst = f'{DST}/imagesTr/{c}_0000.nii.gz'
    if not os.path.lexists(img_dst):
        os.symlink(f'{SRC}/imagesTr/{c}_0000.nii.gz', img_dst)
    tsp = f'{TS}/{c}.nii.gz'
    if not os.path.exists(tsp):
        bad.append((c, 'missing pseudo-label'))
        continue
    gt_img = nib.load(f'{SRC}/labelsTr/{c}.nii.gz')
    gt = np.asarray(gt_img.dataobj) > 0
    ts = np.asarray(nib.load(tsp).dataobj)
    if ts.shape != gt.shape:
        bad.append((c, f'shape {ts.shape} vs {gt.shape}'))
        continue
    out = np.zeros(gt.shape, dtype=np.uint8)
    for k, n in enumerate(NEIGH):
        m = ts == ids[n]
        if m.any():
            nonempty[n] += 1
        out[m] = k + 2
    out[gt] = 1  # ground truth wins
    hdr = gt_img.header.copy()
    hdr.set_data_dtype(np.uint8)
    nib.save(nib.Nifti1Image(out, gt_img.affine, hdr), f'{DST}/labelsTr/{c}.nii.gz')

n = len(cases)
frac = {k: v / n for k, v in nonempty.items()}
report = dict(n_cases=n, n_bad=len(bad), bad=bad[:10], nonempty_fraction=frac)
json.dump(report, open(f'{R}/anat_prior/build_report.json', 'w'), indent=1)
print(json.dumps(report, indent=1))
if len(bad) > 0.05 * n or min(frac[b] for b in BIG) < 0.8:
    print('GATE FAILED: too many bad cases or major organs mostly empty; not building dataset.json', flush=True)
    sys.exit(2)

ds = json.load(open(f'{SRC}/dataset.json'))
ds['name'] = 'T1MRI_AnatPrior'
ds['description'] = 'Task210 + TotalSegmentator-MR neighbouring-organ pseudo-labels (classes 2..15); class 1 = GT pancreas'
ds['labels'] = {'0': 'background', '1': 'pancreas', **{str(k + 2): nm for k, nm in enumerate(NEIGH)}}
ds['numTraining'] = n
ds['training'] = [{'image': f'./imagesTr/{c}.nii.gz', 'label': f'./labelsTr/{c}.nii.gz'} for c in cases]
json.dump(ds, open(f'{DST}/dataset.json', 'w'), indent=1)
print('BUILD_OK', flush=True)
