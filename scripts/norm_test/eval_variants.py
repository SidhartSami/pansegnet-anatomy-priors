"""Scores PanSegNet on normalised inputs against the untouched-input baseline (paired, same cases). Rule fixed beforehand: a variant is called an improvement only if the external
10%-trimmed mean Dice gain >= +0.005 with a 95% interval excluding 0 AND internal Dice does not fall by more than 0.005 AND HD95/ASSD are not worse."""
import json, numpy as np, SimpleITK as sitk, glob, os
from medpy.metric.binary import hd95, assd
R = '/raid2/sidhart/pansegnet'; N = f'{R}/normtest'
GT = {'val': f'{R}/nnunet_train/raw/nnUNet_raw_data/Task210_PancreasT1MRI/labelsTr/%s.nii.gz'}
for g in ('NWU', 'AHN', 'MCA'):
    GT[g] = f'{R}/data/inference/t1/{g}/labels/%s.nii.gz'
BASE = {'val': f'{R}/ens/val/panseg/%s.nii.gz'}
for g in ('NWU', 'AHN', 'MCA'):
    BASE[g] = f'{R}/ens/ext/panseg/{g}/%s.nii.gz'
def met(pred, gt, sp):
    i = (pred & gt).sum(); s = pred.sum() + gt.sum()
    try: h, a = float(hd95(pred, gt, voxelspacing=sp)), float(assd(pred, gt, voxelspacing=sp))
    except Exception: h = a = float('nan')
    return dict(dice=float(2 * i / s) if s else 1.0, hd95=h, assd=a, precision=float(i / max(pred.sum(), 1)), recall=float(i / max(gt.sum(), 1)))
def tm(v, p=.1):
    v = np.sort(v); k = int(len(v) * p); return v[k:len(v) - k].mean()
rows = {}
for v in ('base', 'n4', 'n4hm'):
    for s in ('val', 'NWU', 'AHN', 'MCA'):
        cases = sorted(os.path.basename(f)[:-7] for f in glob.glob(BASE[s].replace('%s', '*')))
        for c in cases:
            gimg = sitk.ReadImage(GT[s] % c); gt = sitk.GetArrayFromImage(gimg) > 0; sp = tuple(gimg.GetSpacing()[::-1])
            pp = (BASE[s] if v == 'base' else f'{N}/pred/{v}/{s}/%s.nii.gz') % c
            rows.setdefault(v, {})[f'{s}/{c}'] = met(sitk.GetArrayFromImage(sitk.ReadImage(pp)) > 0, gt, sp)
json.dump(rows, open(f'{N}/eval_percase.json', 'w'))
rng = np.random.default_rng(1)
for v in ('n4', 'n4hm'):
    for grp, pick in (('internal', lambda k: k.startswith('val/')), ('external', lambda k: not k.startswith('val/'))):
        ks = [k for k in rows['base'] if pick(k)]
        for m in ('dice', 'hd95', 'assd', 'precision', 'recall'):
            x = np.array([rows['base'][k][m] for k in ks]); y = np.array([rows[v][k][m] for k in ks]); d = (y - x)[~np.isnan(y - x)]
            b = [tm(rng.choice(d, len(d))) for _ in range(5000)]
            print(f'{v:5s} {grp:8s} {m:9s} base {np.nanmean(x):.4f} var {np.nanmean(y):.4f} trimmed diff {tm(d):+.4f} [{np.percentile(b,2.5):+.4f},{np.percentile(b,97.5):+.4f}] n={len(ks)}')
