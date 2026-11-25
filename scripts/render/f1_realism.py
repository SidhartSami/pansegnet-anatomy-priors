"""F1: renderer realism evaluation on TRAINING-FOLD data only (fold-0 train list; validation and external cases are never read).

Design: the 250 training-fold cases are split (seed 0, stratified by centre) into
  A (calibration half): used ONLY to build the PriorBank of the v2 renderer;
  B (evaluation half):  real images vs synthetic images rendered from B's label maps (v2 draws exclude the case itself).
Renderers compared: unconstrained, calibrated_v1 (Phase-4 prototype), v2. Appearance statistics come from realism_features.extract_case_stats,
identical for real and synthetic images. Outputs under /raid2/sidhart/pansegnet/f1_realism/.
Usage (pansegnet env, CPU): python f1_realism.py [n_real_B=80] [n_synth_cases=40] [draws=2] [workers=4]
"""
import json
import os
import pickle
import sys
import time
import zlib
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nibabel as nib
from scipy.stats import ks_2samp, wasserstein_distance

from label_to_t1_renderer import PriorBank, derive_body_mask, render
from realism_features import FEATURES, extract_case_stats, flat

R = '/raid2/sidhart/pansegnet'
T210 = f'{R}/nnunet_train/raw/nnUNet_raw_data/Task210_PancreasT1MRI'
T211 = f'{R}/nnunet_train/raw/nnUNet_raw_data/Task211_PancreasT1MRI_AnatPrior'
OUT = f'{R}/f1_realism'
MODES = ['unconstrained', 'calibrated_v1', 'v2', 'v2_1']
BANK = None


def load_case(c):
    im = nib.load(f'{T210}/imagesTr/{c}_0000.nii.gz')
    img = np.asarray(im.dataobj).astype(np.float32)
    lab = np.asarray(nib.load(f'{T211}/labelsTr/{c}.nii.gz').dataobj).astype(np.int16)
    sp = tuple(float(z) for z in im.header.get_zooms()[:3])
    return img, lab, derive_body_mask(img), sp


def real_stats(c):
    img, lab, body, sp = load_case(c)
    return extract_case_stats(img, lab, body, sp, case=c)


def synth_stats(args):
    c, mode, draw = args
    img, lab, body, sp = load_case(c)
    h = (lab.tobytes().__hash__(), body.tobytes().__hash__())
    seed = 1000 * draw + zlib.crc32(c.encode()) % 100000 + MODES.index(mode)
    t0 = time.time()
    syn = render(lab, body, sp, np.random.default_rng(seed), mode=mode, bank=BANK, exclude_case=c)
    rt = time.time() - t0
    unchanged = h == (lab.tobytes().__hash__(), body.tobytes().__hash__())
    st = extract_case_stats(syn, lab, body, sp, case=c)
    st.update(mode=mode, draw=draw, render_seconds=rt, label_unchanged=unchanged)
    return st


def calib_stats(c):
    img, lab, body, sp = load_case(c)
    syn = render(lab, body, sp, np.random.default_rng(777 + zlib.crc32(c.encode()) % 100000), mode='v2_1', bank=BANK, exclude_case=c)
    return extract_case_stats(syn, lab, body, sp, case=c)


def split_cases():
    import pickle as pk
    sp = pk.load(open(f'{R}/nnunet_train/preprocessed/Task210_PancreasT1MRI/splits_final.pkl', 'rb'))[0]
    train = sorted(sp['train'])
    rng = np.random.RandomState(0)
    A, Bc = [], {}
    for centre in ['MCF', 'NYU']:
        cs = [c for c in train if c.startswith(centre)]
        cs = [cs[i] for i in rng.permutation(len(cs))]
        A += cs[::2]
        Bc[centre] = cs[1::2]
    # INTERLEAVE the centres so that every prefix of B (the first 24 for F2, 40 and 80 for F1) is centre-balanced.
    # (The first F1/F2 runs concatenated MCF then NYU, so their first 40/24 cases were all MCF: fixed here, see the project log 7e.)
    B = [c for pair in zip(Bc['MCF'], Bc['NYU']) for c in pair]
    B += Bc['MCF'][len(Bc['NYU']):] + Bc['NYU'][len(Bc['MCF']):]
    return sorted(A), B


def metrics(real, syn):
    out = {}
    for f in FEATURES:
        r = np.array([x[f] for x in real], float)
        r = r[np.isfinite(r)]
        out[f] = {}
        for m, S in syn.items():
            s = np.array([x[f] for x in S], float)
            s = s[np.isfinite(s)]
            if len(r) < 10 or len(s) < 10:
                out[f][m] = None
                continue
            iqr = max(np.subtract(*np.percentile(r, [75, 25])), 1e-6)
            out[f][m] = dict(real_mean=float(r.mean()), real_sd=float(r.std()), syn_mean=float(s.mean()), syn_sd=float(s.std()),
                             w1_over_iqr=float(wasserstein_distance(r, s) / iqr), ks=float(ks_2samp(r, s).statistic),
                             coverage=float(np.mean((r >= np.percentile(s, 2.5)) & (r <= np.percentile(s, 97.5)))),
                             sd_ratio=float(s.std() / (r.std() + 1e-9)))
    return out


def c2st(real, S, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    X0 = np.array([[x[f] for f in FEATURES] for x in real], float)
    X1 = np.array([[x[f] for f in FEATURES] for x in S], float)
    keep = [i for i in range(len(FEATURES)) if np.isfinite(X0[:, i]).mean() > 0.7 and np.isfinite(X1[:, i]).mean() > 0.7]
    X = np.vstack([X0, X1])[:, keep]
    y = np.r_[np.zeros(len(X0)), np.ones(len(X1))]
    med = np.nanmedian(X, 0)
    X = np.where(np.isfinite(X), X, med)
    aucs = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        clf = LogisticRegression(C=0.3, max_iter=2000, class_weight='balanced').fit((X[tr] - mu) / sd, y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba((X[te] - mu) / sd)[:, 1]))
    return float(np.mean(aucs)), len(keep)


def main():
    nB = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    nS = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    draws = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    nw = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    os.makedirs(OUT, exist_ok=True)
    A, B = split_cases()
    B = B[:nB]
    import collections
    cc = lambda L: dict(collections.Counter(x[:3] for x in L))
    print(f'calibration half A: {len(A)} cases {cc(A)}, evaluation cases B: {len(B)} {cc(B)} (synthetic from the first {nS}: {cc(B[:nS])})', flush=True)
    ctx = get_context('fork')
    t0 = time.time()
    with ctx.Pool(nw) as pool:
        bank_stats = pool.map(real_stats, A)
    print(f'bank stats {time.time() - t0:.0f}s', flush=True)
    global BANK
    BANK = PriorBank(bank_stats)
    # closed-loop calibration of the v2_1 organ means on the CALIBRATION half only (the evaluation half B is untouched)
    with get_context('fork').Pool(nw) as pool:
        cal_cases = [A[i] for i in np.random.RandomState(1).permutation(len(A))[:60]]  # centre-mixed (A[:60] of the sorted list was 57 MCF + 3 NYU)
        cal = pool.map(calib_stats, cal_cases)
    corr = {}
    for n in BANK.median['organ_mean']:
        rv = np.array([s['organ_mean'].get(n, np.nan) for s in bank_stats], float)
        sv = np.array([s['organ_mean'].get(n, np.nan) for s in cal], float)
        if np.isfinite(rv).sum() > 20 and np.isfinite(sv).sum() > 20:
            corr[n] = float(np.clip(np.nanmean(rv) / np.nanmean(sv), 0.8, 1.25))
    BANK.organ_correction = corr
    json.dump(corr, open(f'{OUT}/v2_1_organ_correction.json', 'w'), indent=1)
    print('v2_1 organ correction (calibration half):', {k: round(v, 3) for k, v in corr.items()}, flush=True)
    with get_context('fork').Pool(nw) as pool:
        real_B = pool.map(real_stats, B)
        print(f'real B stats {time.time() - t0:.0f}s', flush=True)
        jobs = [(c, m, d) for c in B[:nS] for m in MODES for d in range(draws)]
        synth = pool.map(synth_stats, jobs)
    print(f'synthetic {time.time() - t0:.0f}s', flush=True)
    pickle.dump(dict(bank=bank_stats, real_B=real_B, synth=synth, A=A, B=B), open(f'{OUT}/stats.pkl', 'wb'))
    syn = {m: [x for x in synth if x['mode'] == m] for m in MODES}
    realF = [flat(x) for x in real_B]
    synF = {m: [flat(x) for x in v] for m, v in syn.items()}
    met = metrics(realF, synF)
    realism = {m: float(np.mean([min(met[f][m]['w1_over_iqr'], 3.0) for f in FEATURES if met[f][m]])) for m in MODES}
    cov = {m: float(np.mean([met[f][m]['coverage'] for f in FEATURES if met[f][m]])) for m in MODES}
    auc = {m: c2st(realF, synF[m]) for m in MODES}
    rng = np.random.RandomState(0)
    rr = []
    for _ in range(20):
        idx = rng.permutation(len(realF))
        h = len(idx) // 2
        rr.append(c2st([realF[i] for i in idx[:h]], [realF[i] for i in idx[h:]], seed=_)[0])
    summary = dict(n_bank=len(A), n_real=len(B), n_synth_cases=nS, draws=draws, realism_score_mean_clipped_w1_over_iqr=realism,
                   mean_coverage_of_real_values=cov, c2st_auc={m: a[0] for m, a in auc.items()}, c2st_n_features={m: a[1] for m, a in auc.items()},
                   c2st_auc_real_vs_real_halves_mean=float(np.mean(rr)), label_unchanged_all=all(x['label_unchanged'] for x in synth),
                   mean_render_seconds={m: float(np.mean([x['render_seconds'] for x in syn[m]])) for m in MODES})
    kp = np.array([x['kidney_profile'] for x in real_B if 'kidney_profile' in x], float)
    prof = {'real': np.nanmean(kp, 0).tolist()}
    for m in MODES:
        k = np.array([x['kidney_profile'] for x in syn[m] if 'kidney_profile' in x], float)
        prof[m] = np.nanmean(k, 0).tolist()
    summary['kidney_radial_profile_bins_0-2-4-6-9-15mm'] = prof
    json.dump(dict(summary=summary, features=met), open(f'{OUT}/f1_metrics.json', 'w'), indent=1)
    print(json.dumps(summary, indent=1), flush=True)
    print('F1_DONE', flush=True)


if __name__ == '__main__':
    main()
