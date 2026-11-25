"""Phase 3: build the Option A dataset (Task211) from the QC-validated, header-repaired pseudo-labels. CPU only. NO preprocessing and
NO training is started by this script.

Rules enforced (and asserted per case):
  * label 1 == ground-truth pancreas EXACTLY (np.array_equal); ground truth wins every overlap with a neighbouring-organ label;
  * TotalSegmentator's pancreas class is never read as a label;
  * only organs recommended by QC (valid in >= 90% of cases) become classes 2..K+1;
  * an organ that failed QC in a case is NOT taught as 'absent'. Its voxels stay 0 in the label map and the (case, organ) pair
    is recorded in validity.json, to be masked out by the partial-label loss (see the experiment plan, arm B);
  * labels are saved with the original ground-truth header; images are symlinks to the untouched Task210 images.
Run in the tsmr env: python anat_build_task211_v2.py
"""
import json
import os

import nibabel as nib
import numpy as np

R = '/raid2/sidhart/pansegnet'
SRC = f'{R}/nnunet_train/raw/nnUNet_raw_data/Task210_PancreasT1MRI'
DST = f'{R}/nnunet_train/raw/nnUNet_raw_data/Task211_PancreasT1MRI_AnatPrior'
QC = f'{R}/anat_prior/qc_repaired'
DIRS = [f'{R}/anat_prior/ts_ml', f'{R}/anat_prior/ts_ml_repaired']  # later overrides earlier


def main():
    from totalsegmentator.map_to_binary import class_map
    n2i = {v: k for k, v in class_map['total_mr'].items()}
    summ = json.load(open(f'{QC}/qc_summary.json'))
    validity = json.load(open(f'{QC}/validity.json'))
    organs = summ['recommended_organs']
    assert os.path.isdir(SRC) and not os.path.exists(f'{DST}/dataset.json'), 'refusing to overwrite an existing dataset'
    os.makedirs(f'{DST}/imagesTr', exist_ok=True)
    os.makedirs(f'{DST}/labelsTr', exist_ok=True)
    src = {}
    for d in DIRS:
        for f in os.listdir(d):
            if f.endswith('.nii.gz') and 'tmp' not in f:
                src[f[:-7]] = os.path.join(d, f)
    cases = sorted(f[:-len('_0000.nii.gz')] for f in os.listdir(f'{SRC}/imagesTr'))
    assert len(cases) == 313 and all(c in src for c in cases)
    vox = {n: 0 for n in organs}
    overwritten = {n: 0 for n in organs}
    invalid_pairs = 0
    exact_gt = 0
    cases_with_invalid = 0
    for c in cases:
        link = f'{DST}/imagesTr/{c}_0000.nii.gz'
        if not os.path.lexists(link):
            os.symlink(f'{SRC}/imagesTr/{c}_0000.nii.gz', link)
        gt_img = nib.load(f'{SRC}/labelsTr/{c}.nii.gz')
        gt = np.asarray(gt_img.dataobj) > 0
        ts = np.asarray(nib.load(src[c]).dataobj)
        assert ts.shape == gt.shape, (c, ts.shape, gt.shape)
        lab = np.zeros(gt.shape, np.uint8)
        bad = 0
        for k, n in enumerate(organs):
            if not validity[c][n]:
                bad += 1
                continue
            m = ts == n2i[n]
            overwritten[n] += int((m & gt).sum())
            lab[m] = k + 2
        lab[gt] = 1
        assert np.array_equal(lab == 1, gt), c  # ground truth is the sole pancreas label
        exact_gt += 1
        invalid_pairs += bad
        cases_with_invalid += bad > 0
        for k, n in enumerate(organs):
            vox[n] += int((lab == k + 2).sum())
        hdr = gt_img.header.copy()
        hdr.set_data_dtype(np.uint8)
        nib.save(nib.Nifti1Image(lab, gt_img.affine, hdr), f'{DST}/labelsTr/{c}.nii.gz')
    ds = json.load(open(f'{SRC}/dataset.json'))
    ds['name'] = 'T1MRI_AnatPrior'
    ds['description'] = 'Task210 + QC-validated, header-repaired TotalSegmentator-MR neighbouring-organ labels; class 1 = ground-truth pancreas'
    ds['labels'] = {'0': 'background', '1': 'pancreas', **{str(k + 2): n for k, n in enumerate(organs)}}
    ds['numTraining'] = len(cases)
    ds['training'] = [{'image': f'./imagesTr/{c}.nii.gz', 'label': f'./labelsTr/{c}.nii.gz'} for c in cases]
    json.dump(ds, open(f'{DST}/dataset.json', 'w'), indent=1)
    json.dump({c: {n: bool(validity[c][n]) for n in organs} for c in cases}, open(f'{DST}/validity.json', 'w'), indent=1)
    report = dict(n_cases=len(cases), classes=ds['labels'], label1_equals_ground_truth_exactly=f'{exact_gt}/{len(cases)}',
                  invalid_case_organ_pairs=invalid_pairs, cases_with_any_invalid_organ=int(cases_with_invalid),
                  organ_voxels_total=vox, organ_voxels_overwritten_by_ground_truth=overwritten)
    json.dump(report, open(f'{R}/anat_prior/build_report_v2.json', 'w'), indent=1)
    print(json.dumps(report, indent=1))
    print('BUILD_V2_OK', flush=True)


if __name__ == '__main__':
    main()
