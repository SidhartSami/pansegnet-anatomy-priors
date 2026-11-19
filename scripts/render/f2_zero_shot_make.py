"""F2 (zero-shot detectability), step 1: render synthetic T1 volumes from TRAINING-fold label maps and save them as NIfTI with the real
image's geometry, plus a positive control (the real images themselves). Uses only evaluation-half-B training cases (no validation, no external
cases). Output: /raid2/sidhart/pansegnet/f2_zero_shot/<mode>/imagesTs/<case>_0000.nii.gz and labels24/<case>.nii.gz (symlinks to the ground truth).
Usage: python f2_zero_shot_make.py [n_cases=24]  (pansegnet env, CPU)"""
import json
import os
import pickle
import sys

import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f1_realism import OUT as F1_OUT, T210, load_case
from label_to_t1_renderer import PriorBank, render

R = '/raid2/sidhart/pansegnet'
OUT = f'{R}/f2_zero_shot'
n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
st = pickle.load(open(f'{F1_OUT}/stats.pkl', 'rb'))
bank = PriorBank(st['bank'])
if os.path.exists(f'{F1_OUT}/v2_1_organ_correction.json'):
    bank.organ_correction = json.load(open(f'{F1_OUT}/v2_1_organ_correction.json'))
cases = st['B'][:n]
for sub in ['real', 'unconstrained', 'calibrated_v1', 'v2', 'v2_1']:
    os.makedirs(f'{OUT}/{sub}/imagesTs', exist_ok=True)
os.makedirs(f'{OUT}/labels24', exist_ok=True)
for c in cases:
    ref = nib.load(f'{T210}/imagesTr/{c}_0000.nii.gz')
    img, lab, body, sp = load_case(c)
    link = f'{OUT}/labels24/{c}.nii.gz'
    if not os.path.lexists(link):
        os.symlink(f'{T210}/labelsTr/{c}.nii.gz', link)
    rl = f'{OUT}/real/imagesTs/{c}_0000.nii.gz'
    if not os.path.lexists(rl):
        os.symlink(f'{T210}/imagesTr/{c}_0000.nii.gz', rl)
    for mode in ['unconstrained', 'calibrated_v1', 'v2', 'v2_1']:
        syn = render(lab, body, sp, np.random.default_rng(4242), mode=mode, bank=bank, exclude_case=c)
        hdr = ref.header.copy()
        hdr.set_data_dtype(np.float32)
        nib.save(nib.Nifti1Image(syn, ref.affine, hdr), f'{OUT}/{mode}/imagesTs/{c}_0000.nii.gz')
print('F2_MAKE_DONE', len(cases), 'cases')
