"""Phase 3 (only after the Phase 1 acceptance test passed): regenerate TotalSegmentator pseudo-labels for ALL 132 MCF cases
whose image header says LPS, using the validated repair (negate the x and y direction columns of the affine; LPS -> RAS).

Safe by construction: originals, labels, headers and the historical survey outputs (anat_prior/ts_ml) are never modified;
repaired inputs and new outputs go to NEW folders. Resumable. The 10 cases already processed in Phase 1 are COPIED (identical
processing) and recorded in the manifest. Run in the tsmr env with CUDA_VISIBLE_DEVICES set.
"""
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ['TOTALSEG_HOME_DIR'] = '/raid2/sidhart/tsmr_work/ts_home'
import nibabel as nib
from totalsegmentator.python_api import totalsegmentator

from anat_header_fix_test import NEIGH, T, flip_header, R

OUT_IN = f'{R}/anat_prior/ts_repaired_inputs'
OUT_TS = f'{R}/anat_prior/ts_ml_repaired'
P1 = f'{R}/anat_prior/header_fix_test/ts'


def main():
    os.makedirs(OUT_IN, exist_ok=True)
    os.makedirs(OUT_TS, exist_ok=True)
    cases = []
    for f in sorted(os.listdir(f'{T}/imagesTr')):
        c = f[:-len('_0000.nii.gz')]
        if c.startswith('MCF') and ''.join(nib.aff2axcodes(nib.load(f'{T}/imagesTr/{f}').affine)) == 'LPS':
            cases.append(c)
    print('MCF-LPS cases', len(cases), flush=True)
    manifest_path = f'{R}/anat_prior/repair_manifest.json'
    manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {}
    fails = 0
    for i, c in enumerate(cases):
        out = f'{OUT_TS}/{c}.nii.gz'
        if os.path.exists(out):
            continue
        p1 = f'{P1}/{c}_xy.nii.gz'
        if os.path.exists(p1):
            shutil.copyfile(p1, out)
            manifest[c] = dict(rule='flip x,y of affine (LPS->RAS)', source='copied from phase-1 header_fix_test (same processing)')
            continue
        t0 = time.time()
        try:
            fixed = flip_header(nib.load(f'{T}/imagesTr/{c}_0000.nii.gz'), (1, 1, 0))
            inp = f'{OUT_IN}/{c}_0000.nii.gz'
            nib.save(fixed, inp)
            totalsegmentator(inp, out + '.tmp.nii.gz', ml=True, task='total_mr', fast=False, roi_subset=NEIGH + ['pancreas'],
                             device='gpu', quiet=True)
            os.replace(out + '.tmp.nii.gz', out)
            manifest[c] = dict(rule='flip x,y of affine (LPS->RAS)', source='regenerated')
        except Exception as e:
            fails += 1
            print('FAILED', c, repr(e)[:200], flush=True)
        json.dump(manifest, open(manifest_path, 'w'), indent=1)
        if i % 10 == 0:
            print(f'{i + 1}/{len(cases)} {time.time() - t0:.0f}s fails={fails}', flush=True)
    json.dump(manifest, open(manifest_path, 'w'), indent=1)
    print('REGEN_DONE fails', fails, 'outputs', len([f for f in os.listdir(OUT_TS) if f.endswith('.nii.gz') and 'tmp' not in f]), flush=True)


if __name__ == '__main__':
    main()
