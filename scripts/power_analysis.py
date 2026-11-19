"""F2 (statistical part): can the 72-case external cohort detect a +1.0 Dice-point improvement, and with which test?

Uses ONLY the per-case external results of the three already-trained baselines to characterise the noise of paired differences; nothing is
tuned and no model is selected with them.

IMPORTANT finding that shaped this version: paired per-case differences are strongly skewed and heavy-tailed (a few failure cases dominate),
so (a) SD-based rules of thumb are optimistic, (b) the percentile bootstrap CI is anti-conservative, and (c) a Wilcoxon test answers a
different question (the median) than the mean-difference endpoint. Tests compared by simulation (empirical noise resampled with replacement):
  percentile bootstrap CI | bootstrap-t CI | paired t-test | sign-flip permutation test  (all for the MEAN difference, mean-centred noise)
  Wilcoxon signed-rank (for the MEDIAN difference, median-centred noise)
Usage: python power_analysis.py <ours_dir with the 9 external CSVs> [n_sims=300] > report.txt
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

CENTRES = ['NWU', 'AHN', 'MCA']
MODELS = {'nnTransUNetTrainerV2': 'PanSegNet600', 'nnUNetTrainerV2_600ep': 'nnUNet600', 'nnUNetTrainerV2': 'nnUNet1000'}
ours = sys.argv[1]
NS = int(sys.argv[2]) if len(sys.argv) > 2 else 300
rng = np.random.default_rng(0)
data = {n: pd.concat([pd.read_csv(os.path.join(ours, f'{t}_{c}.csv')) for c in CENTRES]).set_index('case').dice * 100 for t, n in MODELS.items()}
cases = sorted(set.intersection(*[set(s.index) for s in data.values()]))
N = len(cases)
cen = np.array([c[:3] for c in cases])
diffs = {f'{a} - {b}': (data[a].loc[cases] - data[b].loc[cases]).values for a, b in itertools.combinations(MODELS.values(), 2)}
print(f'cases: {N}')


def pct_ci(x, B=600, level=95):
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    a = (100 - level) / 2
    return np.percentile(m, [a, 100 - a])


def boott_ci(x, B=600, level=95):
    n = len(x)
    idx = rng.integers(0, n, (B, n))
    r = x[idx]
    se = r.std(1, ddof=1) / np.sqrt(n) + 1e-12
    t = (r.mean(1) - x.mean()) / se
    a = (100 - level) / 2
    q_lo, q_hi = np.percentile(t, [a, 100 - a])
    s = x.std(ddof=1) / np.sqrt(n)
    return x.mean() - q_hi * s, x.mean() - q_lo * s


def signflip_p(x, B=2000):
    signs = rng.choice([-1.0, 1.0], (B, len(x)))
    return (np.mean(np.abs((signs * x).mean(1)) >= abs(x.mean()) - 1e-12))


print('\n== 1. Observed paired differences (Dice points), n = 72')
for k, d in diffs.items():
    top5 = np.sort((d - d.mean()) ** 2)[::-1][:5].sum() / ((d - d.mean()) ** 2).sum()
    mad_sd = 1.4826 * np.median(np.abs(d - np.median(d)))
    print(f'{k:28s} mean {d.mean():+.2f} median {np.median(d):+.2f}  SD {d.std(ddof=1):.2f}  robust SD (MAD) {mad_sd:.2f}  skew {stats.skew(d):+.1f}  '
          f'excess kurtosis {stats.kurtosis(d):+.0f}  max|d| {np.abs(d).max():.1f}  top-5 cases carry {100 * top5:.0f}% of the variance')

print('\n== 2. Centre clustering of the differences')
for k, d in diffs.items():
    g = [d[cen == c] for c in CENTRES]
    F, p = stats.f_oneway(*g)
    msb = sum(len(x) * (x.mean() - d.mean()) ** 2 for x in g) / 2
    msw = sum(((x - x.mean()) ** 2).sum() for x in g) / (N - 3)
    m0 = (N - sum(len(x) ** 2 for x in g) / N) / 2
    icc = max(0.0, (msb - msw) / (msb + (m0 - 1) * msw))
    print(f'{k:28s} centre means {[round(float(x.mean()), 2) for x in g]}  ANOVA p={p:.2f}  ICC~{icc:.3f}  design effect~{1 + (N / 3 - 1) * icc:.2f}')

print('\n== 3. The intervals reported in Phase 2 (percentile bootstrap) against better-calibrated ones: pooled mean difference, 95%')
for k, d in diffs.items():
    p_lo, p_hi = np.percentile(d[rng.integers(0, N, (10000, N))].mean(1), [2.5, 97.5])
    b_lo, b_hi = boott_ci(d, B=10000)
    bca = stats.bootstrap((d,), np.mean, confidence_level=0.95, n_resamples=10000, method='BCa', random_state=0).confidence_interval
    print(f'{k:28s} mean {d.mean():+.2f}   percentile [{p_lo:+.2f}, {p_hi:+.2f}]   bootstrap-t [{b_lo:+.2f}, {b_hi:+.2f}]   BCa [{bca.low:+.2f}, {bca.high:+.2f}]')

TESTS = ['percentile bootstrap CI', 'bootstrap-t CI', 'paired t-test', 'sign-flip permutation', 'Wilcoxon (median)']
deltas = [0.0, 0.5, 1.0, 1.5, 2.0]
print(f'\n== 4. Size (delta = 0) and power (%) for a true gain delta, n = {N} paired cases, {NS} simulations each, two-sided alpha = 0.05')
print('noise model                                        test                          ' + ''.join(f'd={d:<6}' for d in deltas))
noise = [(f'{k} (SD {d.std(ddof=1):.2f})', d, 1.0) for k, d in diffs.items()] + [(f'PanSegNet600 - nnUNet600 x1.5', diffs['PanSegNet600 - nnUNet600'], 1.5)]
for name, d, scale in noise:
    res = {t: [] for t in TESTS}
    for delta in deltas:
        c = dict.fromkeys(TESTS, 0)
        for _ in range(NS):
            e_mean = (d - d.mean()) * scale
            s = rng.choice(e_mean, N, replace=True) + delta
            lo, hi = pct_ci(s)
            c[TESTS[0]] += (lo > 0) or (hi < 0)
            lo, hi = boott_ci(s)
            c[TESTS[1]] += (lo > 0) or (hi < 0)
            c[TESTS[2]] += stats.ttest_1samp(s, 0).pvalue < 0.05
            c[TESTS[3]] += signflip_p(s) < 0.05
            e_med = (d - np.median(d)) * scale
            w = rng.choice(e_med, N, replace=True) + delta
            c[TESTS[4]] += stats.wilcoxon(w).pvalue < 0.05
        for t in TESTS:
            res[t].append(100 * c[t] / NS)
    for t in TESTS:
        print(f'{name:50s} {t:30s} ' + ''.join(f'{x:<8.0f}' for x in res[t]))

print('\n== 5. Analytic minimum detectable effect, assuming normal differences (OPTIMISTIC given the tails above): (z_{a/2} + z_{0.8}) * SD / sqrt(n)')
z = stats.norm.ppf
for SD in (1.1, 2.5, 3.1, 4.0):
    row = [f'SD {SD:>3}:']
    for label, a, n in [('pooled 72', .05, 72), ('pooled 72 Holm(4)', .0125, 72), ('NWU 30', .05, 30), ('AHN 17', .05, 17), ('MCA 25', .05, 25)]:
        row.append(f'{label} {(z(1 - a / 2) + z(.8)) * SD / np.sqrt(n):.2f}')
    print('  '.join(row))
