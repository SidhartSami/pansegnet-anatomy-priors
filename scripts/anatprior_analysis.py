"""Analysis of anatomy-prior run 1 (experiment B) against the baseline (experiment A) on the same 63 validation cases. Reads results/anatprior_run1/pack.json
(packed on the server by pack.py from the baseline and run summaries). Procedure of docs/experiments/statistics.md: 10%-trimmed mean of paired differences, percentile bootstrap + sign-flip."""
import json
import numpy as np
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D = json.load(open('results/anatprior_run1/pack.json'))
b, a = D['base'], D['anat']
cs = sorted(set(a) & set(b))
assert len(cs) == 63
K = {'dice': 'Dice', 'hd95': 'Hausdorff Distance 95', 'assd': 'Avg. Symmetric Surface Distance', 'prec': 'Precision', 'rec': 'Recall'}
V = {m: (np.array([b[c][k] for c in cs], float), np.array([a[c][k] for c in cs], float)) for m, k in K.items()}
rng = np.random.default_rng(20261121)


def tm(v, p=.1):
    v = np.sort(v)
    k = int(len(v) * p)
    return v[k:len(v) - k].mean()


def paired(x, y):
    d = y - x
    obs = tm(d)
    boot = [tm(rng.choice(d, len(d))) for _ in range(20000)]
    flips = [tm(d * rng.choice([-1, 1], len(d))) for _ in range(20000)]
    return dict(mean=float(d.mean()), trimmed=float(obs), ci=[float(v) for v in np.percentile(boot, [2.5, 97.5])],
                signflip_p=float((np.sum(np.abs(flips) >= abs(obs)) + 1) / 20001), median=float(np.median(d)), wilcoxon_p=float(wilcoxon(d).pvalue))


out = {'summary': {}, 'paired': {}}
for m, (x, y) in V.items():
    out['summary'][m] = dict(base=dict(mean=float(x.mean()), median=float(np.median(x)), sd=float(x.std(ddof=1))),
                             anat=dict(mean=float(y.mean()), median=float(np.median(y)), sd=float(y.std(ddof=1))))
    out['paired'][m] = paired(x, y)
x, y = V['dice']
d = y - x
hx, hy = V['hd95']
dh = hy - hx
o = np.argsort(x)[:6]
out['tails'] = dict(improved_gt_0_02=int((d > .02).sum()), worsened_lt_0_02=int((d < -.02).sum()), within=int((abs(d) <= .02).sum()), improved_gt_0_05=int((d > .05).sum()),
                    worsened_gt_0_05=int((d < -.05).sum()), hd95_worse_gt_5=int((dh > 5).sum()), hd95_better_gt_5=int((dh < -5).sum()),
                    worst6=[(cs[i], float(x[i]), float(y[i])) for i in o], worst6_mean=[float(x[o].mean()), float(y[o].mean())],
                    ge_0_8=[int((x >= .8).sum()), int((y >= .8).sum())], lt_0_5=[int((x < .5).sum()), int((y < .5).sum())],
                    dice_gt_mean_minus_top3=float(np.sort(d)[:-3].mean()), dice_mean_without_top3_gains=float(np.sort(d)[:-3].mean()))
out['centre'] = {c: dict(n=int(sum(k.startswith(c) for k in cs)), base=float(x[[k.startswith(c) for k in cs]].mean()), anat=float(y[[k.startswith(c) for k in cs]].mean())) for c in ('MCF', 'NYU')}
out['centre_trimmed_diff'] = {c: paired(x[[k.startswith(c) for k in cs]], y[[k.startswith(c) for k in cs]]) for c in ('MCF', 'NYU')}
# F3 real-only arm (same schedule family) is not comparable (100 epochs); not used.
cur = D['curves']
ep = np.array([r['epoch'] for r in cur])
od = np.array([r['online_dice'] for r in cur])
comp = D['components']
out['curves'] = dict(first_online_ge=[{t: int(ep[np.argmax(od >= t)]) if (od >= t).any() else None} for t in (.5, .7, .8, .85)], final_online=float(od[-1]), last10_mean=float(od[-10:].mean()),
                     last10_sd=float(od[-10:].std(ddof=1)), best_online=[float(od.max()), int(ep[od.argmax()])])
base_curve = None
out['loss_components_final'] = {k: comp[-1][k] for k in comp[-1] if k != 'epoch'}
pt = np.array([abs(r['train_pancreas_term']) for r in comp])
at = np.array([abs(r['train_aux_term']) for r in comp])
out['aux_share_of_objective'] = dict(epoch0=float(at[0] / (pt[0] + at[0])), epoch100=float(at[100] / (pt[100] + at[100])), final=float(at[-1] / (pt[-1] + at[-1])))
json.dump(out, open('results/anatprior_run1/analysis.json', 'w'), indent=1)
with open('results/anatprior_run1/per_case_comparison.csv', 'w') as f:
    f.write('case,dice_base,dice_anat,dice_diff,hd95_base,hd95_anat,hd95_diff,assd_base,assd_anat,prec_base,prec_anat,rec_base,rec_anat\n')
    for i, c in enumerate(cs):
        f.write(f'{c},{x[i]:.4f},{y[i]:.4f},{d[i]:.4f},{hx[i]:.2f},{hy[i]:.2f},{dh[i]:.2f},{V["assd"][0][i]:.3f},{V["assd"][1][i]:.3f},{V["prec"][0][i]:.4f},{V["prec"][1][i]:.4f},{V["rec"][0][i]:.4f},{V["rec"][1][i]:.4f}\n')
fig, ax = plt.subplots(2, 2, figsize=(12, 8))
ax[0, 0].plot(ep, od, color='#1f4e79', lw=1)
ax[0, 0].axhline(0.8505, color='#999', ls='--', lw=1, label='baseline final-checkpoint validation Dice 0.8505')
ax[0, 0].set(title='Online pancreas Dice (validation patches)', xlabel='epoch', ylabel='Dice')
ax[0, 0].legend(fontsize=8)
ax[0, 1].plot(ep, [r['train_loss'] for r in cur], label='train (total)', color='#1f4e79')
ax[0, 1].plot(ep, [r['val_loss'] for r in cur], label='validation (total)', color='#c0504d')
ax[0, 1].set(title='Total loss (nnU-Net deep-supervision weighted)', xlabel='epoch')
ax[0, 1].legend(fontsize=8)
ax[1, 0].plot(ep, [r['train_pancreas_term'] for r in comp], label='pancreas term (train)', color='#1f4e79')
ax[1, 0].plot(ep, [r['train_aux_term'] for r in comp], label='auxiliary term (train)', color='#e69f00')
ax[1, 0].plot(ep, [r['val_pancreas_term'] for r in comp], label='pancreas term (val)', color='#1f4e79', ls=':')
ax[1, 0].plot(ep, [r['val_aux_term'] for r in comp], label='auxiliary term (val)', color='#e69f00', ls=':')
ax[1, 0].set(title='Loss components, full resolution (aux weight 0.5)', xlabel='epoch')
ax[1, 0].legend(fontsize=8)
ax[1, 1].scatter(x, y, s=18, color='#1f4e79')
ax[1, 1].plot([.55, 1], [.55, 1], color='#999', lw=1)
ax[1, 1].set(title='Per-case Dice (63 validation cases)', xlabel='baseline', ylabel='anatomy-prior')
fig.tight_layout()
fig.savefig('results/anatprior_run1/curves.png', dpi=130)
print(json.dumps({k: out[k] for k in ('paired', 'tails', 'centre', 'centre_trimmed_diff', 'curves', 'aux_share_of_objective')}, indent=1)[:6000])
