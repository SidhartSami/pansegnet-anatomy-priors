"""Quick feasibility test: TotalSegmentator MRI model on 3 T1 cases, fast vs full resolution.
Reports runtime, organ coverage, and (as a quality proxy only) TotalSegmentator-pancreas vs ground-truth Dice.
Run in the tsmr env with CUDA_VISIBLE_DEVICES set.
NOTE: all work is inside main() under a __main__ guard; TotalSegmentator spawns worker processes that re-import
this module, and unguarded top-level code would be re-executed (duplicate runs, corrupted model downloads)."""
import os
import time

os.environ['TOTALSEG_HOME_DIR'] = '/raid2/sidhart/tsmr_work/ts_home'
import nibabel as nib
import numpy as np
from totalsegmentator.map_to_binary import class_map
from totalsegmentator.python_api import totalsegmentator

R = '/raid2/sidhart/pansegnet'
T = 'Task210_PancreasT1MRI'
IMG = f'{R}/nnunet_train/raw/nnUNet_raw_data/{T}/imagesTr'
GT = f'{R}/nnunet_train/raw/nnUNet_raw_data/{T}/labelsTr'
OUT = f'{R}/anat_prior/ts_test'
NEIGH = ['liver', 'spleen', 'stomach', 'duodenum', 'kidney_left', 'kidney_right', 'gallbladder', 'aorta',
         'inferior_vena_cava', 'portal_vein_and_splenic_vein', 'adrenal_gland_left', 'adrenal_gland_right',
         'small_bowel', 'colon']


def main():
    os.makedirs(OUT, exist_ok=True)
    name2id = {v: k for k, v in class_map['total_mr'].items()}
    missing = [n for n in NEIGH + ['pancreas'] if n not in name2id]
    print('class_map total_mr size', len(name2id), 'missing names:', missing, flush=True)
    assert not missing
    for case in ['MCF_0011', 'NYU_0065', 'MCF_0001']:
        gt_img = nib.load(f'{GT}/{case}.nii.gz')
        gt = np.asarray(gt_img.dataobj) > 0
        for fast in (True, False):
            tag = 'fast' if fast else 'full'
            out = f'{OUT}/{case}_{tag}.nii.gz'
            t0 = time.time()
            try:
                totalsegmentator(f'{IMG}/{case}_0000.nii.gz', out, ml=True, task='total_mr', fast=fast,
                                 roi_subset=NEIGH + ['pancreas'], device='gpu', quiet=True)
            except Exception as e:
                print(case, tag, 'FAILED:', repr(e)[:300], flush=True)
                continue
            dt = time.time() - t0
            ts = np.asarray(nib.load(out).dataobj)
            pm = ts == name2id['pancreas']
            pdice = 2.0 * (pm & gt).sum() / max(1, pm.sum() + gt.sum())
            empty = [n for n in NEIGH if not (ts == name2id[n]).any()]
            print(f'{case} {tag} {dt:.0f}s shape_ok={ts.shape == gt.shape} TS-pancreas-vs-GT Dice={pdice:.3f} '
                  f'empty_organs={empty}', flush=True)
    print('TEST_DONE', flush=True)


if __name__ == '__main__':
    main()
