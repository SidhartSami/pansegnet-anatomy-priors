"""Phase 3 QC of TotalSegmentator pseudo-labels for the anatomy-prior dataset (CPU only, ground truth NOT used for gating).

For every case and neighbouring organ it records: volume (mL), presence, plausibility, and anatomical consistency
(left/right, anterior/posterior, cranio-caudal) against the EFFECTIVE orientation code of the image that TotalSegmentator saw.
Reference volumes come from the known-good header groups (MCF-RAS and NYU-LPI), not from ground truth.
Missing-label information is preserved as a per-case, per-organ validity table (validity.json) instead of being written
as background: an organ that fails QC in a case must be MASKED OUT of the loss for that case, never taught as 'absent'.
Usage: python anat_qc.py --ts-dirs <dir> [<override_dir> ...] [--code-map map.json] --out <dir>
  later --ts-dirs override earlier ones per case id; --code-map: {case: 'RAS'} effective codes for repaired cases.
"""
import argparse
import csv
import json
import os

import nibabel as nib
import numpy as np

R = '/raid2/sidhart/pansegnet'
T = f'{R}/nnunet_train/raw/nnUNet_raw_data/Task210_PancreasT1MRI'
NEIGH = ['liver', 'spleen', 'stomach', 'duodenum', 'kidney_left', 'kidney_right', 'gallbladder', 'aorta',
         'inferior_vena_cava', 'portal_vein_and_splenic_vein', 'adrenal_gland_left', 'adrenal_gland_right',
         'small_bowel', 'colon']
PRESENT_FRAC, PLAUSIBLE_MAX, ORGAN_KEEP = 0.2, 3.0, 0.90


def cen(m, ax):
    w = np.argwhere(m)
    return None if len(w) < 200 else float(w[:, ax].mean())


def consistency(ts, n2i, code):
    ax = {c: i for i, c in enumerate(code)}
    lr, ap, si = ax.get('L', ax.get('R')), ax.get('A', ax.get('P')), ax.get('S', ax.get('I'))
    L, A, S = 'L' in code, 'A' in code, 'S' in code
    c = lambda names, a: cen(np.isin(ts, [n2i[n] for n in names]), a)
    out = {}
    kl, kr, sp, lv = c(['kidney_left'], lr), c(['kidney_right'], lr), c(['spleen'], lr), c(['liver'], lr)
    if kl is not None and kr is not None:
        out['kidney_LR'] = (kl > kr) == L
    if sp is not None and lv is not None:
        out['spleen_liver_LR'] = (sp > lv) == L
    st, kd = c(['stomach'], ap), c(['kidney_left', 'kidney_right'], ap)
    if st is not None and kd is not None:
        out['stomach_ant_to_kidneys'] = (st > kd) == A
    top, kz = c(['liver', 'spleen'], si), c(['kidney_left', 'kidney_right'], si)
    if top is not None and kz is not None:
        out['liver_spleen_cranial_to_kidneys'] = (top > kz) == S
    return out


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument('--ts-dirs', nargs='+', required=True)
    ap_.add_argument('--code-map', default=None)
    ap_.add_argument('--out', required=True)
    a = ap_.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from totalsegmentator.map_to_binary import class_map
    n2i = {v: k for k, v in class_map['total_mr'].items()}
    codemap = json.load(open(a.code_map)) if a.code_map else {}
    cases = sorted(f[:-len('_0000.nii.gz')] for f in os.listdir(f'{T}/imagesTr'))
    src = {}
    for d in a.ts_dirs:
        for f in os.listdir(d):
            if f.endswith('.nii.gz') and 'tmp' not in f:
                src[f[:-7]] = os.path.join(d, f)
    rows, vols, codes = {}, {}, {}
    for c in cases:
        if c not in src:
            continue
        im = nib.load(f'{T}/imagesTr/{c}_0000.nii.gz')
        code = codemap.get(c, ''.join(nib.aff2axcodes(im.affine)))
        codes[c] = code
        ts = np.asarray(nib.load(src[c]).dataobj)
        gt = np.asarray(nib.load(f'{T}/labelsTr/{c}.nii.gz').dataobj) > 0
        vox = float(np.prod(im.header.get_zooms()[:3])) / 1000.0
        vols[c] = {n: float((ts == n2i[n]).sum()) * vox for n in NEIGH}
        intr = {n: float(((ts == n2i[n]) & gt).sum() / max(1, (ts == n2i[n]).sum())) for n in NEIGH}
        rows[c] = dict(code=code, cons=consistency(ts, n2i, code), intrusion=intr)
    # reference volumes from known-good header groups (no ground truth involved)
    good = [c for c in rows if (c.startswith('MCF') and rows[c]['code'] == 'RAS' and c not in codemap) or c.startswith('NYU')]
    ref = {n: float(np.median([vols[c][n] for c in good if vols[c][n] > 0])) for n in NEIGH}
    validity, per_case = {}, []
    for c in rows:
        v = {}
        for n in NEIGH:
            vol = vols[c][n]
            v[n] = bool(vol >= PRESENT_FRAC * ref[n] and vol <= PLAUSIBLE_MAX * ref[n])
        cons = rows[c]['cons']
        cons_ok = all(cons.values()) if cons else True
        validity[c] = {n: (v[n] and cons_ok) for n in NEIGH}
        per_case.append(dict(case=c, code=rows[c]['code'], consistent=cons_ok, n_valid=sum(validity[c].values()),
                             max_gt_intrusion=max(rows[c]['intrusion'].values())))
    summ = {}
    for n in NEIGH:
        frac = float(np.mean([validity[c][n] for c in rows]))
        summ[n] = dict(valid_fraction=round(frac, 3), ref_ml=round(ref[n], 1), keep=frac >= ORGAN_KEEP)
    keep = [n for n in NEIGH if summ[n]['keep']]
    clean = [c for c in rows if all(validity[c][n] for n in keep)]
    report = dict(n_cases=len(rows), n_expected=len(cases), organs=summ, recommended_organs=keep,
                  n_cases_all_kept_organs_valid=len(clean), inconsistent_cases=[p['case'] for p in per_case if not p['consistent']],
                  by_group={g: dict(n=sum(1 for p in per_case if p['case'].startswith(g[:3]) and p['code'] == g[4:]),
                                    consistent=sum(1 for p in per_case if p['case'].startswith(g[:3]) and p['code'] == g[4:] and p['consistent']))
                            for g in sorted({f"{p['case'][:3]}:{p['code']}" for p in per_case})})
    json.dump(report, open(f'{a.out}/qc_summary.json', 'w'), indent=1)
    json.dump(validity, open(f'{a.out}/validity.json', 'w'), indent=1)
    with open(f'{a.out}/qc_cases.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(per_case[0]))
        w.writeheader()
        w.writerows(per_case)
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
