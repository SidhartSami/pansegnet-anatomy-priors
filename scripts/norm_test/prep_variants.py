"""Inference-time intensity normalisation variants (NO training, labels never read). Pre-declared before any result:
  n4   = N4 bias-field correction (Otsu foreground mask, shrink 4, default iterations)
  n4hm = n4 followed by histogram matching to a fixed reference training image (MCF_0001, N4-corrected the same way)
Applied to the 63 internal validation images and the 72 external images; outputs <out>/<variant>/<set>/<case>_0000.nii.gz."""
import os, sys, glob
from multiprocessing import Pool
import SimpleITK as sitk
R = '/raid2/sidhart/pansegnet'
OUT = f'{R}/normtest/images'
REF = f'{R}/nnunet_train/raw/nnUNet_raw_data/Task210_PancreasT1MRI/imagesTr/MCF_0001_0000.nii.gz'
SETS = {'val': f'{R}/predictions/ablation/imagesVal', 'NWU': f'{R}/data/inference/t1/NWU/imagesTs', 'AHN': f'{R}/data/inference/t1/AHN/imagesTs', 'MCA': f'{R}/data/inference/t1/MCA/imagesTs'}

def n4(path):
    img = sitk.Cast(sitk.ReadImage(path), sitk.sitkFloat32)
    mask = sitk.OtsuThreshold(img, 0, 1, 200)
    sm = sitk.Shrink(img, [4] * img.GetDimension()); mm = sitk.Shrink(mask, [4] * img.GetDimension())
    c = sitk.N4BiasFieldCorrectionImageFilter()
    c.Execute(sm, mm)
    logb = c.GetLogBiasFieldAsImage(img)
    return img / sitk.Exp(logb)  # full-resolution correction

def work(a):
    s, p = a
    name = os.path.basename(p)
    o1, o2 = f'{OUT}/n4/{s}/{name}', f'{OUT}/n4hm/{s}/{name}'
    if os.path.isfile(o1) and os.path.isfile(o2):
        return
    x = n4(p)
    sitk.WriteImage(x, o1)
    ref = n4(REF)
    m = sitk.HistogramMatchingImageFilter(); m.SetNumberOfHistogramLevels(256); m.SetNumberOfMatchPoints(15); m.ThresholdAtMeanIntensityOn()
    sitk.WriteImage(m.Execute(x, ref), o2)

if __name__ == '__main__':
    jobs = []
    for s, d in SETS.items():
        for v in ('n4', 'n4hm'):
            os.makedirs(f'{OUT}/{v}/{s}', exist_ok=True)
        jobs += [(s, p) for p in sorted(glob.glob(d + '/*_0000.nii.gz'))]
    print(len(jobs), 'images', flush=True)
    with Pool(6) as pool:
        for i, _ in enumerate(pool.imap_unordered(work, jobs)):
            if i % 10 == 0:
                print(i, flush=True)
    open(f'{R}/normtest/prep.done', 'w').write('ok')
