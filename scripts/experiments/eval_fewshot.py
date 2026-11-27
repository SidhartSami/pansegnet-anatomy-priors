"""Experiment 4 scoring. Each external case is scored by the fold model that never trained on it (nnU-Net validation_raw predictions, mirror TTA, final checkpoint),
paired against the baseline PanSegNet (and the six-model ensemble) on the same cases. Internal 63: per-case metric averaged over the three fold models (forgetting check)."""
import glob, json, os
import numpy as np, SimpleITK as sitk
from medpy.metric.binary import hd95, assd
R = '/raid2/sidhart/pansegnet'
base = json.load(open(f'{R}/ens/v3_ext_percase.json'))
basev = json.load(open(f'{R}/ens/v3_val_percase.json'))
folds = json.load(open(f'{R}/ft_ext_folds.json'))
def met(pred, gt, sp):
    i = (pred & gt).sum(); s = pred.sum() + gt.sum()
    try: h, a = float(hd95(pred, gt, voxelspacing=sp)), float(assd(pred, gt, voxelspacing=sp))
    except Exception: h = a = float('nan')
    return dict(dice=float(2 * i / s) if s else 1.0, hd95=h, assd=a, precision=float(i / max(pred.sum(), 1)), recall=float(i / max(gt.sum(), 1)))
def score(pp, gp):
    g = sitk.ReadImage(gp); gt = sitk.GetArrayFromImage(g) > 0
    return met(sitk.GetArrayFromImage(sitk.ReadImage(pp)) > 0, gt, tuple(g.GetSpacing()[::-1]))
D = f'{R}/runs_results/ft216/nnUNet/3d_fullres/Task216_PancreasT1MRI_ExtGT/nnTransUNetTrainerV2_FineTune__nnUNetPlansv2.1'
ext = {}
for k in range(3):
    for c in folds[k]:
        g = c[:3]
        ext[c] = score(f'{D}/fold_{k}/validation_raw/{c}.nii.gz', f'{R}/data/inference/t1/{g}/labels/{c}.nii.gz')
assert len(ext) == 72
val = {}
for c in sorted(basev['panseg']):
    ms = [score(f'{R}/runs_results/ft216_int/fold{k}/{c}.nii.gz', f'{R}/nnunet_train/raw/nnUNet_raw_data/Task210_PancreasT1MRI/labelsTr/{c}.nii.gz') for k in range(3)]
    val[c] = {m: float(np.mean([x[m] for x in ms])) for m in ms[0]}
json.dump(dict(ext=ext, val=val), open(f'{R}/ens/ft_percase.json', 'w'))
def tm(v, p=.1):
    v = np.sort(v); n = int(len(v) * p); return v[n:len(v) - n].mean()
rng = np.random.default_rng(20261121)
def pair(x, y, name):
    cs = sorted(x)
    for m in ('dice', 'hd95', 'assd', 'precision', 'recall'):
        a = np.array([x[c][m] for c in cs]); b = np.array([y[c][m] for c in cs]); d = (b - a)[~np.isnan(b - a)]
        boot = [tm(rng.choice(d, len(d))) for _ in range(10000)]
        fl = [tm(d * rng.choice([-1, 1], len(d))) for _ in range(10000)]
        p = (np.sum(np.abs(fl) >= abs(tm(d))) + 1) / 10001
        print(f'{name:28s} {m:9s} ref {np.nanmean(a):.4f} new {np.nanmean(b):.4f} trimmed {tm(d):+.4f} [{np.percentile(boot,2.5):+.4f},{np.percentile(boot,97.5):+.4f}] p={p:.4f}')
pair(base['panseg'], ext, 'EXT few-shot vs baseline')
pair(base['E6_all'], ext, 'EXT few-shot vs ensemble6')
pair(basev['panseg'], val, 'INT few-shot vs baseline')
for g in ('NWU', 'AHN', 'MCA'):
    cs = [c for c in ext if c.startswith(g)]
    print(g, 'baseline %.4f few-shot %.4f' % (np.mean([base['panseg'][c]['dice'] for c in cs]), np.mean([ext[c]['dice'] for c in cs])))
dd = np.array([ext[c]['dice'] - base['panseg'][c]['dice'] for c in ext])
print('external improved >0.02:', int((dd > .02).sum()), 'worsened >0.02:', int((dd < -.02).sum()), ' per fold dice', [round(float(np.mean([ext[c]['dice'] for c in f])), 4) for f in folds], 'baseline per fold', [round(float(np.mean([base['panseg'][c]['dice'] for c in f])), 4) for f in folds])
open(f'{R}/ens/logs/ft_eval.done', 'w').write('ok')
