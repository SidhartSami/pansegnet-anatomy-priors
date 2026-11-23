"""Ensemble evaluation on the 72 labelled EXTERNAL cases (NWU, AHN, MCA); same rules and sets as ens_eval.py (fixed before any ensemble result was seen on the internal data).
The external data is used here for FINAL REPORTING only: no model or ensemble was selected with it. Usage: python ens_eval_ext.py <ext_dir> <out_prefix>"""
import json, os, pickle, sys
import numpy as np
import SimpleITK as sitk
from medpy.metric.binary import hd95, assd
from scipy.stats import wilcoxon

R = '/raid2/sidhart/pansegnet'
ext, out = sys.argv[1], sys.argv[2]
MODELS = ['panseg', 'nnunet1000', 'nnunet600', 'anatB']
SETS = {'E4_primary': ['panseg', 'nnunet1000', 'nnunet600', 'anatB'], 'E_panseg_anatB': ['panseg', 'anatB'], 'E_3baselines': ['panseg', 'nnunet1000', 'nnunet600'],
        'E_panseg_nnunet1000': ['panseg', 'nnunet1000']}
items = [(g, f[:-4]) for g in ('NWU', 'AHN', 'MCA') for f in sorted(os.listdir(f'{ext}/panseg/{g}')) if f.endswith('.npz')]
assert len(items) == 72, len(items)


def prob(model, g, c, shape):
    z = np.load(f'{ext}/{model}/{g}/{c}.npz')['softmax']
    bb = pickle.load(open(f'{ext}/{model}/{g}/{c}.pkl', 'rb'))['crop_bbox']
    full = np.zeros(shape, np.float32)
    sl = tuple(slice(int(lo), int(hi)) for lo, hi in bb)
    full[sl] = z[1].astype(np.float32)
    return full


def metrics(pred, gt, sp):
    inter = (pred & gt).sum()
    s = pred.sum() + gt.sum()
    d = 1.0 if s == 0 else 2.0 * inter / s
    try:
        h = float(hd95(pred, gt, voxelspacing=sp)); a = float(assd(pred, gt, voxelspacing=sp))
    except Exception:
        h = a = float('nan')
    return dict(dice=float(d), hd95=h, assd=a, precision=float(inter / max(pred.sum(), 1)), recall=float(inter / max(gt.sum(), 1)))


rows, notes = {}, {}
for i, (g, c) in enumerate(items):
    gi = sitk.ReadImage(f'{R}/data/inference/t1/{g}/labels/{c}.nii.gz')
    gt = sitk.GetArrayFromImage(gi) > 0
    sp = tuple(gi.GetSpacing()[::-1])
    P = {m: prob(m, g, c, gt.shape) for m in MODELS}
    for m in MODELS:
        rows.setdefault(m, {})[c] = metrics(P[m] > 0.5, gt, sp)
    for name, members in SETS.items():
        rows.setdefault(name, {})[c] = metrics(np.mean([P[m] for m in members], axis=0) > 0.5, gt, sp)
    if i % 12 == 0:
        print('case', i, c, flush=True)
json.dump(rows, open(out + '_percase.json', 'w'))
cases = [c for _, c in items]
ctr = {c: g for g, c in items}
ref = rows['panseg']
rng = np.random.default_rng(20261121)


def tm(v, p=.1):
    v = np.sort(v); k = int(len(v) * p); return v[k:len(v) - k].mean()


def stats(name, sel):
    r = rows[name]
    s = {}
    for k in ('dice', 'hd95', 'assd', 'precision', 'recall'):
        x = np.array([ref[c][k] for c in sel]); y = np.array([r[c][k] for c in sel]); d = y - x
        d = d[~np.isnan(d)]
        boot = [tm(rng.choice(d, len(d))) for _ in range(10000)]
        flips = [tm(d * rng.choice([-1, 1], len(d))) for _ in range(10000)]
        s[k] = dict(mean=float(np.nanmean(y)), median=float(np.nanmedian(y)), diff_mean=float(d.mean()), diff_trimmed=float(tm(d)), ci=[float(v) for v in np.percentile(boot, [2.5, 97.5])],
                    signflip_p=float((np.sum(np.abs(flips) >= abs(tm(d))) + 1) / 10001), diff_median=float(np.median(d)), wilcoxon_p=float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0)
    dd = np.array([r[c]['dice'] - ref[c]['dice'] for c in sel])
    s['improved_gt_0.02'] = int((dd > .02).sum()); s['worsened_lt_-0.02'] = int((dd < -.02).sum())
    return s


summ = {name: {'pooled': stats(name, cases), **{g: stats(name, [c for c in cases if ctr[c] == g]) for g in ('NWU', 'AHN', 'MCA')}} for name in rows}
json.dump(summ, open(out + '_summary.json', 'w'), indent=1)
for name, s in summ.items():
    p = s['pooled']
    print('%-20s pooled Dice %.4f (diff trimmed %+.4f [%+.4f,%+.4f] p=%.3f; mean diff %+.4f) HD95 %.2f ASSD %.2f prec %.3f rec %.3f | NWU %.3f AHN %.3f MCA %.3f | improved %d worsened %d' % (
        name, p['dice']['mean'], p['dice']['diff_trimmed'], *p['dice']['ci'], p['dice']['signflip_p'], p['dice']['diff_mean'], p['hd95']['mean'], p['assd']['mean'], p['precision']['mean'],
        p['recall']['mean'], s['NWU']['dice']['mean'], s['AHN']['dice']['mean'], s['MCA']['dice']['mean'], p['improved_gt_0.02'], p['worsened_lt_-0.02']))
