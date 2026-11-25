"""Experiments 3 and 4 task construction (labels of the external cohort are used ONLY in experiment 4, in cross-validation, never as the held-out fold's training data).
Task216: 313 centre-1/2 cases + 72 external cases WITH ground truth; 3-fold split of the external cases (stratified by centre, seed 0): fold k trains on the original 250 + 48 external cases and
         validates on the 24 held-out external cases (nnU-Net's own final validation then scores exactly the held-out cases).
Task217 / Task218 (learning curve): the baseline's preprocessed data and plans reused through symlinks; fold 0 trains on a NESTED random 25% (62) / 50% (125) subset of the original 250 training cases
         (seed 0) and validates on the same 63 cases as every other model."""
import glob, json, os, pickle, shutil
import numpy as np, SimpleITK as sitk
R = '/raid2/sidhart/pansegnet'
P = f'{R}/nnunet_train/preprocessed'; RAWD = f'{R}/nnunet_train/raw/nnUNet_raw_data'
T210 = f'{RAWD}/Task210_PancreasT1MRI'
sp = pickle.load(open(f'{P}/Task210_PancreasT1MRI/splits_final.pkl', 'rb'))
train250, val63 = [str(x) for x in sp[0]['train']], [str(x) for x in sp[0]['val']]
assert len(train250) == 250 and len(val63) == 63
# ---- learning curve tasks
rng = np.random.RandomState(0); order = [train250[i] for i in rng.permutation(250)]
for name, n in (('Task217_PancreasT1MRI_LC25', 62), ('Task218_PancreasT1MRI_LC50', 125)):
    d = f'{P}/{name}'; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    for f in ('nnUNetData_plans_v2.1_stage0', 'gt_segmentations'):
        os.symlink(f'{P}/Task210_PancreasT1MRI/{f}', f'{d}/{f}')
    for f in ('dataset.json', 'dataset_properties.pkl', 'nnUNetPlansv2.1_plans_3D.pkl'):
        shutil.copy(f'{P}/Task210_PancreasT1MRI/{f}', f'{d}/{f}')
    pickle.dump([dict(train=np.array(order[:n]), val=np.array(val63))], open(f'{d}/splits_final.pkl', 'wb'))
    json.dump(order[:n], open(f'{R}/lc_{n}_cases.json', 'w'))
    print(name, n, 'train', len(val63), 'val')
assert set(order[:62]) <= set(order[:125])
# ---- Task216
T216 = f'{RAWD}/Task216_PancreasT1MRI_ExtGT'
shutil.rmtree(T216, ignore_errors=True); os.makedirs(T216 + '/imagesTr'); os.makedirs(T216 + '/labelsTr')
cases = sorted(os.path.basename(p)[:-12] for p in glob.glob(T210 + '/imagesTr/*_0000.nii.gz'))
for c in cases:
    os.symlink(os.path.realpath(f'{T210}/imagesTr/{c}_0000.nii.gz'), f'{T216}/imagesTr/{c}_0000.nii.gz')
    os.symlink(os.path.realpath(f'{T210}/labelsTr/{c}.nii.gz'), f'{T216}/labelsTr/{c}.nii.gz')
ext = {}
for g in ('NWU', 'AHN', 'MCA'):
    ext[g] = []
    for f in sorted(glob.glob(f'{R}/data/inference/t1/{g}/imagesTs/*_0000.nii.gz')):
        c = os.path.basename(f)[:-12]
        os.symlink(f, f'{T216}/imagesTr/{c}_0000.nii.gz')
        lab = sitk.ReadImage(f'{R}/data/inference/t1/{g}/labels/{c}.nii.gz')
        sitk.WriteImage(sitk.Cast(lab > 0, sitk.sitkUInt8), f'{T216}/labelsTr/{c}.nii.gz')
        ext[g].append(c)
allc = cases + [c for g in ext for c in ext[g]]
dj = json.load(open(T210 + '/dataset.json'))
dj.update(name='PancreasT1MRI_ExtGT', numTraining=len(allc), training=[{'image': f'./imagesTr/{c}.nii.gz', 'label': f'./labelsTr/{c}.nii.gz'} for c in allc])
json.dump(dj, open(T216 + '/dataset.json', 'w'), indent=1)
folds = [[], [], []]; r2 = np.random.RandomState(0); j = 0
for g in ext:
    for i in r2.permutation(len(ext[g])):
        folds[j % 3].append(ext[g][i]); j += 1
assert sorted(sum(folds, [])) == sorted(sum(ext.values(), [])) and all(len(f) == 24 for f in folds), [len(f) for f in folds]
json.dump(folds, open(f'{R}/ft_ext_folds.json', 'w'))
splits = [dict(train=np.array(train250 + [c for k in range(3) if k != i for c in folds[k]]), val=np.array(folds[i])) for i in range(3)]
pickle.dump(splits, open(f'{R}/ft_splits_final.pkl', 'wb'))
print('Task216', len(cases), '+', sum(len(v) for v in ext.values()), 'external; folds', [len(f) for f in folds])
