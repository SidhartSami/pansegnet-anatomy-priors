"""Experiment 3 (learning curve): PanSegNet trained on 25% (62) and 50% (125) of the training cases, against 100% (250 cases: baseline and its seed repeat), same 63 internal and 72 external cases."""
import json
import numpy as np, SimpleITK as sitk
from medpy.metric.binary import hd95, assd
R = '/raid2/sidhart/pansegnet'
bv = json.load(open(f'{R}/ens/v3_val_percase.json')); be = json.load(open(f'{R}/ens/v3_ext_percase.json'))
def met(pred, gt, sp):
    i = (pred & gt).sum(); s = pred.sum() + gt.sum()
    try: h, a = float(hd95(pred, gt, voxelspacing=sp)), float(assd(pred, gt, voxelspacing=sp))
    except Exception: h = a = float('nan')
    return dict(dice=float(2 * i / s) if s else 1.0, hd95=h, assd=a, precision=float(i / max(pred.sum(), 1)), recall=float(i / max(gt.sum(), 1)))
def score(pp, gp):
    g = sitk.ReadImage(gp); gt = sitk.GetArrayFromImage(g) > 0
    return met(sitk.GetArrayFromImage(sitk.ReadImage(pp)) > 0, gt, tuple(g.GetSpacing()[::-1]))
out = {}
for n in ('lc25', 'lc50'):
    out[n] = dict(val={c: score(f'{R}/ens/val/{n}/{c}.nii.gz', f'{R}/nnunet_train/raw/nnUNet_raw_data/Task210_PancreasT1MRI/labelsTr/{c}.nii.gz') for c in sorted(bv['panseg'])},
                  ext={c: score(f'{R}/ens/ext/{n}/{c[:3]}/{c}.nii.gz', f'{R}/data/inference/t1/{c[:3]}/labels/{c}.nii.gz') for c in sorted(be['panseg'])})
    json.dump(out, open(f'{R}/ens/lc_percase.json', 'w'))
    print('scored', n, flush=True)
for grp, ref in (('val', bv), ('ext', be)):
    for name, d in (('25% (62 cases)', out['lc25'][grp]), ('50% (125 cases)', out['lc50'][grp]), ('100% baseline', ref['panseg']), ('100% seed repeat', ref['base_s2'])):
        print(grp, f'{name:18s}', ' '.join(f"{m}={np.nanmean([d[c][m] for c in d]):.4f}" for m in ('dice', 'hd95', 'assd', 'precision', 'recall')), flush=True)
def tm(v, p=.1):
    v = np.sort(v); k = int(len(v) * p); return v[k:len(v) - k].mean()
rng = np.random.default_rng(20261121)
for grp, ref in (('val', bv), ('ext', be)):
    for n in ('lc25', 'lc50'):
        cs = sorted(ref['panseg']); full = np.array([(ref['panseg'][c]['dice'] + ref['base_s2'][c]['dice']) / 2 for c in cs])
        d = np.array([out[n][grp][c]['dice'] for c in cs]) - full
        boot = [tm(rng.choice(d, len(d))) for _ in range(10000)]
        print(grp, n, 'minus mean of the two 100%% runs: trimmed %+.4f [%+.4f,%+.4f]' % (tm(d), np.percentile(boot, 2.5), np.percentile(boot, 97.5)), flush=True)
open(f'{R}/ens/logs/lc_eval.done', 'w').write('ok')
