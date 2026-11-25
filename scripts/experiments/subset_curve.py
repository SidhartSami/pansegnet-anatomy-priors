"""Experiments 1 and 2 (free, no training). Dice of every equal-weight probability ensemble over all non-empty subsets of 7 existing models (127 subsets), on the 63 internal and 72 external cases.
Declared before running: (1) ensemble-size curve = mean over subsets of each size; (2) paper-free ensemble = {nnunet1000, nnunet600} (no transformer branch) vs the transformer-branch models.
'selftrain' saw the external IMAGES (transductive); curves are reported with and without it. Dice only (threshold 0.5, no post-processing). Reference = panseg."""
import itertools, json, os, pickle
import numpy as np, SimpleITK as sitk
R = '/raid2/sidhart/pansegnet'
M = ['panseg', 'base_s2', 'domrand', 'anatB', 'nnunet1000', 'nnunet600', 'selftrain']
SUBS = [s for k in range(1, 8) for s in itertools.combinations(range(7), k)]
RAW = f'{R}/nnunet_train/raw/nnUNet_raw_data/Task210_PancreasT1MRI/labelsTr/%s.nii.gz'
items = []
for f in sorted(os.listdir(f'{R}/ens/val/panseg')):
    if f.endswith('.npz'): items.append(('val', '', f[:-4], f'{R}/ens/val', RAW % f[:-4]))
for g in ('NWU', 'AHN', 'MCA'):
    for f in sorted(os.listdir(f'{R}/ens/ext/panseg/{g}')):
        if f.endswith('.npz'): items.append(('ext', g, f[:-4], f'{R}/ens/ext', f'{R}/data/inference/t1/{g}/labels/{f[:-4]}.nii.gz'))
def prob(base, m, g, c, shape):
    d = f'{base}/{m}/{g}' if g else f'{base}/{m}'
    z = np.load(f'{d}/{c}.npz')['softmax'][1].astype(np.float32)
    bb = pickle.load(open(f'{d}/{c}.pkl', 'rb'))['crop_bbox']
    full = np.zeros(shape, np.float32); full[tuple(slice(int(a), int(b)) for a, b in bb)] = z
    return full
out = {}
for i, (grp, g, c, base, gtp) in enumerate(items):
    gt = sitk.GetArrayFromImage(sitk.ReadImage(gtp)) > 0
    P = np.stack([prob(base, m, g, c, gt.shape) for m in M])
    idx = np.nonzero(P.max(0) > 0.5)
    Ps = P[(slice(None),) + idx]; gts = gt[idx]; gsum = gt.sum()
    for s in SUBS:
        pred = Ps[list(s)].mean(0) > 0.5
        inter = (pred & gts).sum(); den = pred.sum() + gsum
        out.setdefault('+'.join(M[j] for j in s), {})[f'{grp}/{g}/{c}'] = float(2 * inter / den) if den else 1.0
    if i % 15 == 0: print(i, len(items), flush=True)
json.dump(out, open(f'{R}/ens/subset_dice.json', 'w'))
def tm(v, p=.1):
    v = np.sort(v); k = int(len(v) * p); return v[k:len(v) - k].mean()
base = out['panseg']
res = {}
for grp in ('val', 'ext'):
    ks = [k for k in base if k.startswith(grp + '/')]
    for excl in (False, True):
        by = {}
        for name, d in out.items():
            members = name.split('+')
            if excl and 'selftrain' in members: continue
            diff = np.array([d[k] - base[k] for k in ks]); dice = np.array([d[k] for k in ks])
            by.setdefault(len(members), []).append((dice.mean(), tm(diff)))
        for n, v in sorted(by.items()):
            res[f'{grp}|{"no_selftrain" if excl else "all7"}|size{n}'] = dict(n_subsets=len(v), mean_dice=float(np.mean([a for a, b in v])), trimmed_gain=float(np.mean([b for a, b in v])), best_dice=float(max(a for a, b in v)), worst_dice=float(min(a for a, b in v)))
    for name in ('panseg', 'nnunet1000', 'nnunet600', 'nnunet1000+nnunet600', 'panseg+base_s2+domrand+anatB', 'panseg+nnunet1000+nnunet600', 'panseg+base_s2+domrand+anatB+nnunet1000+nnunet600', 'panseg+base_s2+domrand+anatB+selftrain'):
        d = out[name]; diff = np.array([d[k] - base[k] for k in ks])
        res[f'{grp}|named|{name}'] = dict(mean_dice=float(np.mean([d[k] for k in ks])), trimmed_gain=float(tm(diff)))
json.dump(res, open(f'{R}/ens/subset_summary.json', 'w'), indent=1)
for k, v in res.items(): print(k, {a: round(b, 4) for a, b in v.items()})
open(f'{R}/ens/logs/subset.done', 'w').write('ok')
