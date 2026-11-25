"""Phase 1: test the suspected orientation/header repair for MCF cases whose IMAGE header says LPS.

Hypothesis (from array-space evidence): the pixel arrays of the 132 MCF-LPS cases follow the same anatomical convention
as the 19 MCF-RAS cases, but their headers have the x and y directions inverted. Primary repair = negate the x and y
direction columns of the affine (LPS -> RAS), keeping the FOV centre. Only NEW files are written; originals, labels and
all headers on disk are untouched. TotalSegmentator is then re-run exactly as in the survey (total_mr, full resolution).

Pre-registered before running (see the project log):
  selection: 10 MCF-LPS cases, stratified (slice thickness > 6 mm, matrix 320, label-header group), seeded (seed 0);
             plus 3 negative controls (MCF-RAS cases with the SAME flip applied, expected to FAIL).
  acceptance: median pancreas Dice >= 0.5 and >= 7/10 cases >= 0.5 (the literal "all >= 0.5" is also reported; the
              untouched RAS group reaches 0.5 in only 15/19), large-organ presence >= 90% of the 40 case-organ pairs,
              anatomical consistency (left/right, anterior/posterior, cranio-caudal) >= 90% of testable checks,
              negative controls fall below Dice 0.2.
Usage: python anat_header_fix_test.py [--variants xy|all8]   (run in the tsmr env, CUDA_VISIBLE_DEVICES set)
"""
import argparse
import csv
import itertools
import json
import os
import random
import time

os.environ['TOTALSEG_HOME_DIR'] = '/raid2/sidhart/tsmr_work/ts_home'
import nibabel as nib
import numpy as np
from totalsegmentator.map_to_binary import class_map
from totalsegmentator.python_api import totalsegmentator

R = '/raid2/sidhart/pansegnet'
T = f'{R}/nnunet_train/raw/nnUNet_raw_data/Task210_PancreasT1MRI'
OUT = f'{R}/anat_prior/header_fix_test'
NEIGH = ['liver', 'spleen', 'stomach', 'duodenum', 'kidney_left', 'kidney_right', 'gallbladder', 'aorta',
         'inferior_vena_cava', 'portal_vein_and_splenic_vein', 'adrenal_gland_left', 'adrenal_gland_right',
         'small_bowel', 'colon']
BIG4 = ['liver', 'spleen', 'kidney_left', 'kidney_right']


def flip_header(img, flips):
    """New image with the same pixel array and an affine whose axes are sign-flipped (FOV centre preserved)."""
    A = img.affine.copy()
    shp = np.array(img.shape[:3], float)
    mid = (shp - 1) / 2
    ctr = (A @ np.append(mid, 1))[:3]
    L = A[:3, :3] @ np.diag([-1.0 if f else 1.0 for f in flips])
    B = np.eye(4)
    B[:3, :3] = L
    B[:3, 3] = ctr - L @ mid
    out = nib.Nifti1Image(np.asarray(img.dataobj).astype(np.float32), B)
    out.set_qform(B, code=1)
    out.set_sform(B, code=1)
    return out


def meta():
    rows = []
    for f in sorted(os.listdir(f'{T}/imagesTr')):
        c = f[:-len('_0000.nii.gz')]
        if not c.startswith('MCF'):
            continue
        im = nib.load(f'{T}/imagesTr/{f}')
        lb = nib.load(f'{T}/labelsTr/{c}.nii.gz')
        rows.append(dict(case=c, img=''.join(nib.aff2axcodes(im.affine)), lbl=''.join(nib.aff2axcodes(lb.affine)),
                         dz=float(im.header.get_zooms()[2]), nx=int(im.shape[0])))
    return rows


def select(rows):
    rng = random.Random(0)
    lps = [r for r in rows if r['img'] == 'LPS']
    strata = {}
    for r in lps:
        strata.setdefault((r['dz'] > 6, r['nx'] > 256, r['lbl']), []).append(r['case'])
    order = sorted(strata, key=lambda k: -len(strata[k]))
    for k in order:
        rng.shuffle(strata[k])
    picked = []
    while len(picked) < 10 and any(strata.values()):
        for k in order:
            if strata[k] and len(picked) < 10:
                picked.append(strata[k].pop())
    ras = sorted(r['case'] for r in rows if r['img'] == 'RAS')
    rng.shuffle(ras)
    return picked, ras[:3], {str(k): len(v) for k, v in strata.items()}


def ref_volumes(name2id):
    """Median organ volume (mL) in the survey outputs of the untouched RAS-header MCF cases = 'known good' reference."""
    vols = {n: [] for n in BIG4 + ['stomach']}
    for f in sorted(os.listdir(f'{T}/imagesTr')):
        c = f[:-len('_0000.nii.gz')]
        if not c.startswith('MCF'):
            continue
        im = nib.load(f'{T}/imagesTr/{f}')
        if ''.join(nib.aff2axcodes(im.affine)) != 'RAS':
            continue
        ts = np.asarray(nib.load(f'{R}/anat_prior/ts_ml/{c}.nii.gz').dataobj)
        vox = float(np.prod(im.header.get_zooms()[:3])) / 1000.0
        for n in vols:
            vols[n].append(float((ts == name2id[n]).sum()) * vox)
    return {n: float(np.median(v)) for n, v in vols.items()}


def cen(m, ax):
    w = np.argwhere(m)
    return None if len(w) < 200 else float(w[:, ax].mean())


def consistency(ts, name2id, code):
    """Anatomical checks against the (repaired) header: returns list of booleans for the testable checks."""
    ax = {c: i for i, c in enumerate(code)}
    out = {}
    lr = ax.get('L', ax.get('R'))
    to_left = ('L' in code)
    kl, kr = cen(ts == name2id['kidney_left'], lr), cen(ts == name2id['kidney_right'], lr)
    sp, lv = cen(ts == name2id['spleen'], lr), cen(ts == name2id['liver'], lr)
    if kl is not None and kr is not None:
        out['kidney_LR'] = (kl > kr) == to_left
    if sp is not None and lv is not None:
        out['spleen_liver_LR'] = (sp > lv) == to_left
    ap = ax.get('A', ax.get('P'))
    to_ant = ('A' in code)
    st = cen(ts == name2id['stomach'], ap)
    kd = cen((ts == name2id['kidney_left']) | (ts == name2id['kidney_right']), ap)
    if st is not None and kd is not None:
        out['stomach_anterior_to_kidneys'] = (st > kd) == to_ant
    si = ax.get('S', ax.get('I'))
    to_sup = ('S' in code)
    top = cen((ts == name2id['liver']) | (ts == name2id['spleen']), si)
    kz = cen((ts == name2id['kidney_left']) | (ts == name2id['kidney_right']), si)
    if top is not None and kz is not None:
        out['liver_spleen_cranial_to_kidneys'] = (top > kz) == to_sup
    return out


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument('--variants', default='xy', choices=['xy', 'all8'])
    args = ap_.parse_args()
    os.makedirs(f'{OUT}/inputs', exist_ok=True)
    os.makedirs(f'{OUT}/ts', exist_ok=True)
    name2id = {v: k for k, v in class_map['total_mr'].items()}
    rows = meta()
    picked, controls, strata = select(rows)
    ref = ref_volumes(name2id)
    print('selection', picked, 'controls', controls, flush=True)
    print('reference organ volumes mL (untouched RAS group median)', {k: round(v) for k, v in ref.items()}, flush=True)
    if args.variants == 'xy':
        variants = {'xy': (1, 1, 0)}
    else:
        variants = {''.join(a for a, f in zip('xyz', fl) if f) or 'none': fl for fl in itertools.product([0, 1], repeat=3)
                    if any(fl) and fl != (1, 1, 0)}
    results = []
    jobs = [(c, 'test') for c in picked] + [(c, 'control') for c in controls]
    for vname, fl in variants.items():
        for c, kind in jobs:
            if args.variants == 'all8' and kind == 'control':
                continue
            img = nib.load(f'{T}/imagesTr/{c}_0000.nii.gz')
            gt_img = nib.load(f'{T}/labelsTr/{c}.nii.gz')
            gt = np.asarray(gt_img.dataobj) > 0
            fixed = flip_header(img, fl)
            code = ''.join(nib.aff2axcodes(fixed.affine))
            inp = f'{OUT}/inputs/{c}_{vname}_0000.nii.gz'
            outp = f'{OUT}/ts/{c}_{vname}.nii.gz'
            nib.save(fixed, inp)
            t0 = time.time()
            try:
                totalsegmentator(inp, outp, ml=True, task='total_mr', fast=False, roi_subset=NEIGH + ['pancreas'],
                                 device='gpu', quiet=True)
            except Exception as e:
                print(c, vname, 'FAILED', repr(e)[:200], flush=True)
                continue
            ts = np.asarray(nib.load(outp).dataobj)
            assert ts.shape == gt.shape, (ts.shape, gt.shape)  # output on the input grid, aligned array-wise with GT
            pm = ts == name2id['pancreas']
            dice = 2.0 * (pm & gt).sum() / max(1, pm.sum() + gt.sum())
            vox = float(np.prod(img.header.get_zooms()[:3])) / 1000.0
            present = {n: bool((ts == name2id[n]).sum() * vox >= 0.2 * ref[n]) for n in BIG4}
            cons = consistency(ts, name2id, code)
            results.append(dict(case=c, kind=kind, variant=vname, new_code=code, dice=float(dice), seconds=round(time.time() - t0, 1),
                                **{f'present_{n}': v for n, v in present.items()}, consistency=cons))
            print(f'{c} [{kind}] {vname} {code} Dice={dice:.3f} present={sum(present.values())}/4 consistency={cons}', flush=True)
    json.dump(dict(picked=picked, controls=controls, strata=strata, ref_ml=ref, results=results),
              open(f'{OUT}/results_{args.variants}.json', 'w'), indent=1)
    tests = [r for r in results if r['kind'] == 'test']
    if args.variants == 'xy' and tests:
        d = np.array([r['dice'] for r in tests])
        pairs = [r[f'present_{n}'] for r in tests for n in BIG4]
        cons = [v for r in tests for v in r['consistency'].values()]
        ctl = [r['dice'] for r in results if r['kind'] == 'control']
        print('\nSUMMARY (xy repair, 10 MCF-LPS cases)')
        print(f' pancreas Dice: median {np.median(d):.3f} mean {d.mean():.3f}; >=0.5 in {(d >= .5).sum()}/{len(d)}')
        print(f' large-organ presence: {sum(pairs)}/{len(pairs)} = {100 * sum(pairs) / len(pairs):.0f}%')
        print(f' anatomical consistency: {sum(cons)}/{len(cons)} = {100 * sum(cons) / max(1, len(cons)):.0f}%')
        print(f' negative controls (RAS + same flip) Dice: {np.round(ctl, 3).tolist()}')
        ok = np.median(d) >= .5 and (d >= .5).sum() >= 7 and sum(pairs) / len(pairs) >= .9 and sum(cons) / max(1, len(cons)) >= .9 and (not ctl or max(ctl) < .2)
        print(' ACCEPTANCE (pre-registered):', 'PASS' if ok else 'FAIL')
    print('HEADERFIX_DONE', flush=True)


if __name__ == '__main__':
    main()
