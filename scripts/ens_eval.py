"""Ensemble evaluation on the 63 fold-0 validation cases (CPU). Pre-specified BEFORE looking at any ensemble result:
  primary ensemble  = equal-weight mean of the pancreas probability of 4 models {panseg, nnunet1000, nnunet600, anatB}, threshold 0.5, no post-processing;
  exploratory sets  = {panseg, anatB}, {panseg, nnunet1000, nnunet600}, {panseg, nnunet1000};  reference = panseg (our reproduced baseline, same pipeline).
Inputs: softmax .npz from nnUNet_predict --save_npz (mirror TTA on, final checkpoints). Metrics as in the baseline evaluations: Dice, HD95 and ASSD (medpy, voxel spacing), precision, recall.
Usage: python ens_eval.py <val_dir> <out_prefix>  [MODELS via env ENS_MODELS=panseg,nnunet1000,...]"""
import itertools, json, os, pickle, sys
import numpy as np
import SimpleITK as sitk
from medpy.metric.binary import hd95, assd

R = '/raid2/sidhart/pansegnet'
TASK = 'Task210_PancreasT1MRI'
RAW = f'{R}/nnunet_train/raw/nnUNet_raw_data/{TASK}'
val_dir, out = sys.argv[1], sys.argv[2]
MODELS = os.environ.get('ENS_MODELS', 'panseg,nnunet1000,nnunet600,anatB').split(',')
SETS = {'E4_primary': ['panseg', 'nnunet1000', 'nnunet600', 'anatB'], 'E_panseg_anatB': ['panseg', 'anatB'], 'E_3baselines': ['panseg', 'nnunet1000', 'nnunet600'],
        'E_panseg_nnunet1000': ['panseg', 'nnunet1000']}
cases = sorted(f[:-4] for f in os.listdir(f'{val_dir}/panseg') if f.endswith('.npz'))
assert len(cases) == 63, len(cases)


def prob(model, c, shape):
    # nnUNet_predict stores the softmax cropped to the nonzero bounding box (properties['crop_bbox'], axes z,y,x); outside the box the pancreas probability is 0
    z = np.load(f'{val_dir}/{model}/{c}.npz')['softmax']
    props = pickle.load(open(f'{val_dir}/{model}/{c}.pkl', 'rb'))
    bb = props['crop_bbox']
    full = np.zeros(shape, np.float32)
    sl = tuple(slice(int(lo), int(hi)) for lo, hi in bb)
    assert full[sl].shape == z[1].shape, (model, c, full[sl].shape, z[1].shape)
    full[sl] = z[1].astype(np.float32)
    return full


def metrics(pred, gt, sp):
    inter = (pred & gt).sum()
    s = pred.sum() + gt.sum()
    d = 1.0 if s == 0 else 2.0 * inter / s
    try:
        h = float(hd95(pred, gt, voxelspacing=sp))
        a = float(assd(pred, gt, voxelspacing=sp))
    except Exception:
        h = a = float('nan')
    return dict(dice=float(d), hd95=h, assd=a, precision=float(inter / max(pred.sum(), 1)), recall=float(inter / max(gt.sum(), 1)))


rows = {}
for i, c in enumerate(cases):
    img = sitk.ReadImage(f'{RAW}/labelsTr/{c}.nii.gz')
    gt = sitk.GetArrayFromImage(img) > 0
    sp = tuple(img.GetSpacing()[::-1])
    P = {m: prob(m, c, gt.shape) for m in MODELS}
    for m in MODELS:
        assert P[m].shape == gt.shape, (m, P[m].shape, gt.shape)
        rows.setdefault(m, {})[c] = metrics(P[m] > 0.5, gt, sp)
    for name, members in SETS.items():
        if all(m in P for m in members):
            rows.setdefault(name, {})[c] = metrics(np.mean([P[m] for m in members], axis=0) > 0.5, gt, sp)
    if i % 10 == 0:
        print('case', i, c, flush=True)
json.dump(rows, open(out + '_percase.json', 'w'))
ref = rows['panseg']
summ = {}
rng = np.random.default_rng(20261121)


def tm(v, p=.1):
    v = np.sort(v); k = int(len(v) * p); return v[k:len(v) - k].mean()


from scipy.stats import wilcoxon
for name, r in rows.items():
    s = {}
    for k in ('dice', 'hd95', 'assd', 'precision', 'recall'):
        x = np.array([ref[c][k] for c in cases]); y = np.array([r[c][k] for c in cases]); d = y - x
        ok = ~np.isnan(d)
        d = d[ok]
        boot = [tm(rng.choice(d, len(d))) for _ in range(10000)]
        flips = [tm(d * rng.choice([-1, 1], len(d))) for _ in range(10000)]
        s[k] = dict(mean=float(np.nanmean(y)), median=float(np.nanmedian(y)), sd=float(np.nanstd(y, ddof=1)), diff_mean=float(d.mean()), diff_trimmed=float(tm(d)),
                    ci=[float(v) for v in np.percentile(boot, [2.5, 97.5])], signflip_p=float((np.sum(np.abs(flips) >= abs(tm(d))) + 1) / 10001),
                    diff_median=float(np.median(d)), wilcoxon_p=float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0)
    dd = np.array([r[c]['dice'] - ref[c]['dice'] for c in cases])
    s['improved_gt_0.02'] = int((dd > .02).sum()); s['worsened_lt_-0.02'] = int((dd < -.02).sum())
    summ[name] = s
json.dump(summ, open(out + '_summary.json', 'w'), indent=1)
for name, s in summ.items():
    print('%-22s Dice %.4f (diff trimmed %+.4f [%+.4f,%+.4f] p=%.3f) HD95 %.2f (med %.2f) ASSD %.3f prec %.4f rec %.4f | improved %d worsened %d' % (
        name, s['dice']['mean'], s['dice']['diff_trimmed'], *s['dice']['ci'], s['dice']['signflip_p'], s['hd95']['mean'], s['hd95']['median'], s['assd']['mean'],
        s['precision']['mean'], s['recall']['mean'], s['improved_gt_0.02'], s['worsened_lt_-0.02']))
