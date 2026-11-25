"""Phase 2 comparisons restated with the calibrated procedures (see docs/experiments/statistics.md). The observed per-case Dice scores are unchanged; only the inference
is redone. The historical report (results/external_stats_report.txt, percentile bootstrap of the MEAN) is kept as it was and is NOT reliable for inference.

For each model pair, pooled and per centre (paired, identical cases):
  - 10%-trimmed mean of the per-case differences with a percentile-bootstrap 95% interval and a sign-flip permutation p (primary procedure);
  - median difference with the Wilcoxon signed-rank p;
  - plain mean difference with a BCa 95% interval (secondary; heavy tails make mean-based intervals unreliable at these n);
  - the number of cases better / worse by more than 2 Dice points (tail behaviour, reported separately from the typical-case result).
Also per-model trimmed-mean and mean Dice per centre with BCa intervals (descriptive).
Usage: python external_stats_trimmed.py <dir with the 9 external CSVs> > report.txt
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

CENTRES = ['NWU', 'AHN', 'MCA']
MODELS = {'nnTransUNetTrainerV2': 'PanSegNet600', 'nnUNetTrainerV2_600ep': 'nnUNet600', 'nnUNetTrainerV2': 'nnUNet1000'}
rng = np.random.default_rng(0)
d0 = sys.argv[1]
data = {n: pd.concat([pd.read_csv(os.path.join(d0, f'{t}_{c}.csv')) for c in CENTRES]).set_index('case').dice * 100 for t, n in MODELS.items()}
cases = sorted(set.intersection(*[set(s.index) for s in data.values()]))
tm = lambda x, axis=None: stats.trim_mean(x, 0.1, axis=axis) if axis is not None else stats.trim_mean(x, 0.1)


def paired(x):
    n = len(x)
    bs = tm(x[rng.integers(0, n, (10000, n))], axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    sg = rng.choice([-1.0, 1.0], (20000, n)) * x
    p_sf = float(np.mean(np.abs(tm(sg, axis=1)) >= abs(tm(x)) - 1e-12))
    try:
        p_w = stats.wilcoxon(x).pvalue
    except ValueError:
        p_w = float('nan')
    bca = stats.bootstrap((x,), np.mean, confidence_level=0.95, n_resamples=5000, method='BCa', random_state=0).confidence_interval
    return dict(tm=tm(x), lo=lo, hi=hi, p_sf=p_sf, med=float(np.median(x)), p_w=p_w, mean=x.mean(), blo=bca.low, bhi=bca.high,
                better=int((x > 2).sum()), worse=int((x < -2).sum()))


print('== Descriptive per model (Dice %): mean [BCa 95%] / 10%-trimmed mean / median')
for name, s in data.items():
    for c in CENTRES + ['POOLED']:
        v = s.loc[[k for k in cases if c == 'POOLED' or k.startswith(c)]].values
        b = stats.bootstrap((v,), np.mean, confidence_level=0.95, n_resamples=5000, method='BCa', random_state=0).confidence_interval
        print(f'{name:14s} {c:7s} n={len(v):2d}  mean {v.mean():5.2f} [{b.low:5.2f}, {b.high:5.2f}]  trimmed {tm(v):5.2f}  median {np.median(v):5.2f}')

print('\n== Paired model comparisons (differences in Dice points, A minus B)')
print('pair                          scope    n | 10%-trimmed mean [95% boot]  sign-flip p | median  Wilcoxon p | mean [BCa 95%] | better/worse by >2')
for a, b in itertools.combinations(MODELS.values(), 2):
    for c in CENTRES + ['POOLED']:
        idx = [k for k in cases if c == 'POOLED' or k.startswith(c)]
        r = paired((data[a].loc[idx] - data[b].loc[idx]).values)
        print(f'{a} - {b:12s} {c:7s} {len(idx):2d} | {r["tm"]:+5.2f} [{r["lo"]:+5.2f}, {r["hi"]:+5.2f}]  p={r["p_sf"]:.3f} | {r["med"]:+5.2f}  p={r["p_w"]:.3f} | {r["mean"]:+5.2f} [{r["blo"]:+5.2f}, {r["bhi"]:+5.2f}] | {r["better"]}/{r["worse"]}')
