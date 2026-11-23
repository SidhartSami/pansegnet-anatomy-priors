"""Self-training task (Task212): the 313 centre-1/2 training cases with their ground truth, PLUS the 72 external-centre T1 images (NWU, AHN, MCA) with PSEUDO-labels.
Pseudo-label = equal-weight mean pancreas probability of the six models {panseg, base_s2, domrand, anatB, nnunet1000, nnunet600} on that image, threshold 0.5.
The external ground-truth labels are NEVER read here. All 72 external images are used (no confidence filtering, nothing tuned). Declared as unsupervised (transductive) domain adaptation:
the external ground truth is used only afterwards, for scoring. Splits: fold 0 train = original 250 + the 72 external; validation = the same 63 cases as every other model."""
import glob, os, pickle, shutil, json
import numpy as np, SimpleITK as sitk
R = '/raid2/sidhart/pansegnet'
MODELS = ['panseg', 'base_s2', 'domrand', 'anatB', 'nnunet1000', 'nnunet600']
T210 = f'{R}/nnunet_train/raw/nnUNet_raw_data/Task210_PancreasT1MRI'
T212 = f'{R}/nnunet_train/raw/nnUNet_raw_data/Task212_PancreasT1MRI_SelfTrain'
shutil.rmtree(T212, ignore_errors=True)
os.makedirs(T212 + '/imagesTr'); os.makedirs(T212 + '/labelsTr')
cases = sorted(os.path.basename(p)[:-12] for p in glob.glob(T210 + '/imagesTr/*_0000.nii.gz'))
for c in cases:
    os.symlink(os.path.realpath(f'{T210}/imagesTr/{c}_0000.nii.gz'), f'{T212}/imagesTr/{c}_0000.nii.gz')
    os.symlink(os.path.realpath(f'{T210}/labelsTr/{c}.nii.gz'), f'{T212}/labelsTr/{c}.nii.gz')
ext = []
for g in ('NWU', 'AHN', 'MCA'):
    for f in sorted(glob.glob(f'{R}/data/inference/t1/{g}/imagesTs/*_0000.nii.gz')):
        c = os.path.basename(f)[:-12]
        img = sitk.ReadImage(f)
        shape = sitk.GetArrayFromImage(img).shape
        P = []
        for m in MODELS:
            d = f'{R}/ens/ext/{m}/{g}'
            z = np.load(f'{d}/{c}.npz')['softmax'][1].astype(np.float32)
            bb = pickle.load(open(f'{d}/{c}.pkl', 'rb'))['crop_bbox']
            full = np.zeros(shape, np.float32)
            full[tuple(slice(int(a), int(b)) for a, b in bb)] = z
            P.append(full)
        lab = sitk.GetImageFromArray((np.mean(P, 0) > 0.5).astype(np.uint8))
        lab.CopyInformation(img)
        sitk.WriteImage(lab, f'{T212}/labelsTr/{c}.nii.gz')
        os.symlink(f, f'{T212}/imagesTr/{c}_0000.nii.gz')
        ext.append(c)
allc = cases + ext
dj = json.load(open(T210 + '/dataset.json'))
dj.update(name='PancreasT1MRI_SelfTrain', numTraining=len(allc), training=[{'image': f'./imagesTr/{c}.nii.gz', 'label': f'./labelsTr/{c}.nii.gz'} for c in allc])
json.dump(dj, open(T212 + '/dataset.json', 'w'), indent=1)
json.dump(ext, open(f'{R}/selftrain_external_cases.json', 'w'))
print(len(cases), 'original +', len(ext), 'pseudo-labelled external')
