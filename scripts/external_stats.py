"""Phase 2 statistics: per-centre and pooled external Dice/HD95 with case-level bootstrap CIs and paired comparisons.

Input: a folder with <trainer>_<centre>.csv files produced by evaluate_predictions.py (columns include case, dice, hd95).
Optionally a folder with the authors' pretrained-model CSVs (t1_<centre>.csv) for CONTEXT only (its training data is unknown,
so it is not a controlled comparison).
Definitions: 'pooled' = mean over all 72 cases (each case weighted equally). Bootstrap = 10,000 case resamples (seed 0).
Paired tests use identical cases: Wilcoxon signed-rank plus a paired bootstrap CI of the mean difference.
Usage: python external_stats.py <ours_dir> [<pretrained_dir>] > report.txt
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

CENTRES = ['NWU', 'AHN', 'MCA']
MODELS = {'nnTransUNetTrainerV2': 'PanSegNet600', 'nnUNetTrainerV2_600ep': 'nnUNet600', 'nnUNetTrainerV2': 'nnUNet1000'}
rng = np.random.default_rng(0)


def boot_ci(x, n=10000):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def load(d, pattern):
    out = {}
    for c in CENTRES:
        f = pattern.format(c=c)
        p = os.path.join(d, f)
        if os.path.exists(p):
            out[c] = pd.read_csv(p)
    return out


def main():
    ours = sys.argv[1]
    pre = sys.argv[2] if len(sys.argv) > 2 else None
    data = {}
    for t, name in MODELS.items():
        df = pd.concat([pd.read_csv(os.path.join(ours, f'{t}_{c}.csv')) for c in CENTRES], ignore_index=True)
        df['centre'] = df['case'].str[:3]
        data[name] = df.set_index('case')
    if pre:
        dfs = [pd.read_csv(os.path.join(pre, f't1_{c}.csv')) for c in CENTRES if os.path.exists(os.path.join(pre, f't1_{c}.csv'))]
        if dfs:
            df = pd.concat(dfs, ignore_index=True)
            df['centre'] = df['case'].str[:3]
            data['AuthorsPretrained(context)'] = df.set_index('case')
    cases = sorted(set.intersection(*[set(d.index) for d in data.values()]))
    print(f'cases common to all models: {len(cases)}')
    print('\n== Per centre and pooled (Dice in %, HD95 in mm; mean (sd) [95% bootstrap CI])')
    for name, d in data.items():
        d = d.loc[cases]
        print(f'-- {name}')
        for c in CENTRES + ['POOLED']:
            s = d if c == 'POOLED' else d[d.centre == c]
            m, lo, hi = boot_ci(s.dice * 100)
            h = s.hd95.astype(float)
            hm, hlo, hhi = boot_ci(h)
            print(f'   {c:6s} n={len(s):2d} Dice {m:5.2f} ({s.dice.std() * 100:4.1f}) [{lo:5.2f}, {hi:5.2f}]   HD95 {hm:5.2f} [{hlo:5.2f}, {hhi:5.2f}]  median Dice {np.median(s.dice) * 100:5.2f}  min {s.dice.min() * 100:5.1f}  empty-pred {int((s.dice == 0).sum())}')
    print('\n== Paired comparisons on identical cases (difference in Dice points, A minus B)')
    names = list(data)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            for c in CENTRES + ['POOLED']:
                idx = [k for k in cases if c == 'POOLED' or k.startswith(c)]
                x, y = data[a].loc[idx].dice.values * 100, data[b].loc[idx].dice.values * 100
                diff = x - y
                bm = rng.choice(diff, size=(10000, len(diff)), replace=True).mean(1)
                try:
                    p = wilcoxon(x, y).pvalue
                except ValueError:
                    p = float('nan')
                print(f'   {a} - {b} | {c:6s} n={len(idx):2d} diff {diff.mean():+5.2f} [{np.percentile(bm, 2.5):+5.2f}, {np.percentile(bm, 97.5):+5.2f}]  wins {int((diff > 0).sum())}/{int((diff < 0).sum())}  Wilcoxon p={p:.3f}')


if __name__ == '__main__':
    main()
