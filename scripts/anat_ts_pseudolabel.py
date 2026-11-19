"""Option A step 1: TotalSegmentator MRI pseudo-labels (neighbouring organs + pancreas for a quality proxy) for all
313 Task210 T1 cases. Resumable (skips finished cases). Env: ANAT_FAST=1 (default) uses the 3 mm fast model.
Run in the tsmr env with CUDA_VISIBLE_DEVICES set. All work is inside main() under a __main__ guard (see anat_ts_test.py)."""
import csv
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
OUT = f'{R}/anat_prior/ts_ml'
FAST = os.environ.get('ANAT_FAST', '1') == '1'
NEIGH = ['liver', 'spleen', 'stomach', 'duodenum', 'kidney_left', 'kidney_right', 'gallbladder', 'aorta',
         'inferior_vena_cava', 'portal_vein_and_splenic_vein', 'adrenal_gland_left', 'adrenal_gland_right',
         'small_bowel', 'colon']


def main():
    os.makedirs(OUT, exist_ok=True)
    name2id = {v: k for k, v in class_map['total_mr'].items()}
    assert all(n in name2id for n in NEIGH + ['pancreas'])
    cases = sorted(f[:-len('_0000.nii.gz')] for f in os.listdir(IMG) if f.endswith('_0000.nii.gz'))
    print('cases', len(cases), 'fast', FAST, flush=True)
    summ = f'{R}/anat_prior/ts_summary.csv'
    new = not os.path.exists(summ)
    fh = open(summ, 'a', newline='')
    w = csv.writer(fh)
    if new:
        w.writerow(['case', 'seconds', 'ts_pancreas_vs_gt_dice'] + NEIGH)
    fails = 0
    for i, c in enumerate(cases):
        out = f'{OUT}/{c}.nii.gz'
        if os.path.exists(out):
            continue
        t0 = time.time()
        try:
            totalsegmentator(f'{IMG}/{c}_0000.nii.gz', out + '.tmp.nii.gz', ml=True, task='total_mr', fast=FAST,
                             roi_subset=NEIGH + ['pancreas'], device='gpu', quiet=True)
            os.replace(out + '.tmp.nii.gz', out)
            ts = np.asarray(nib.load(out).dataobj)
            gt = np.asarray(nib.load(f'{GT}/{c}.nii.gz').dataobj) > 0
            p = ts == name2id['pancreas']
            d = 2.0 * (p & gt).sum() / max(1, p.sum() + gt.sum())
            w.writerow([c, round(time.time() - t0, 1), round(float(d), 4)] +
                       [int((ts == name2id[n]).sum()) for n in NEIGH])
            fh.flush()
        except Exception as e:
            fails += 1
            print('FAILED', c, repr(e)[:300], flush=True)
        if i % 10 == 0:
            print(f'{i + 1}/{len(cases)} {time.time() - t0:.0f}s fails={fails}', flush=True)
    fh.close()
    print('PSEUDOLABEL_DONE fails', fails, flush=True)


if __name__ == '__main__':
    main()
