"""Figures for the README, drawn from the result files in results/ensemble_arm_c (no recomputation). Run from the repository root: python scripts/make_figures.py"""
import json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = 'results/ensemble_arm_c'; OUT = 'docs/figures'
os.makedirs(OUT, exist_ok=True)
val = json.load(open(f'{R}/v3_val_summary.json')); ext = json.load(open(f'{R}/v3_ext_summary.json')); sub = json.load(open(f'{R}/subset_summary.json'))
plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 150})
BLUE, ORANGE, GREEN, GREY = '#0072B2', '#E69F00', '#009E73', '#8c8c8c'

names = [('panseg', 'Baseline PanSegNet'), ('base_s2', 'PanSegNet, seed repeat'), ('nnunet600', 'nnU-Net, 600 epochs'), ('nnunet1000', 'nnU-Net, 1000 epochs'), ('anatB', 'Anatomy priors'),
         ('domrand', 'Appearance randomisation'), ('selftrain', 'Self-trained (transductive)'), ('E6_all', 'Six-model ensemble')]
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.7), sharey=True)
for k, (ax, (title, d, get)) in enumerate(zip(axes, (('Internal validation (63 cases)', val, lambda s: s['dice']['mean']), ('External centres (72 cases, pooled)', ext, lambda s: s['pooled']['dice']['mean'])))):
    vals = [get(d[n]) for n, _ in names]
    cols = [GREY] + [BLUE] * 6 + [GREEN]
    cols[6] = ORANGE
    ypos = list(range(len(names)))
    bars = ax.barh(ypos, vals, color=cols, height=0.68)
    ax.axvline(vals[0], color=GREY, lw=0.8, ls='--')
    ax.set_yticks(ypos); ax.set_yticklabels([lab for _, lab in names], fontsize=6.6); (ax.invert_yaxis() if k == 0 else None)
    ax.set_xlim(min(vals) - 0.012, max(vals) + 0.012); ax.set_xlabel('Mean Dice (axis truncated)', fontsize=6.6); ax.set_title(title, fontsize=7.6)
    ax.tick_params(axis='x', labelsize=6)
    for b, v in zip(bars, vals):
        ax.text(v + 0.0006, b.get_y() + b.get_height() / 2, f'{v:.4f}', va='center', fontsize=6)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_results.png'); plt.close(fig)

fig, ax = plt.subplots(figsize=(3.4, 2.6))
sizes = range(1, 7)
for grp, col, lab in (('val', BLUE, 'Internal'), ('ext', ORANGE, 'External')):
    ax.plot(list(sizes), [100 * sub[f'{grp}|no_selftrain|size{n}']['trimmed_gain'] for n in sizes], marker='o', color=col, label=lab)
ax.set_xlabel('Number of models in the ensemble'); ax.set_ylabel('Dice gain over baseline (points, trimmed mean)')
ax.set_title('Gain saturates at three to four models', fontsize=8); ax.legend(frameon=False); ax.set_ylim(0, 0.55)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_ensemble_curve.png'); plt.close(fig)

fig, ax = plt.subplots(figsize=(3.4, 2.6))
cen = ['NWU', 'AHN', 'MCA']; w = 0.26
for j, (k, lab, col) in enumerate((('panseg', 'Baseline', GREY), ('selftrain', 'Self-trained (transductive)', ORANGE), ('E6_all', 'Six-model ensemble', GREEN))):
    ax.bar([i + (j - 1) * w for i in range(3)], [ext[k][c]['dice']['mean'] for c in cen], width=w, color=col, label=lab)
ax.set_xticks(range(3)); ax.set_xticklabels(cen); ax.set_ylim(0.72, 0.84); ax.set_ylabel('Mean Dice'); ax.set_title('External centres', fontsize=8); ax.legend(frameon=False, fontsize=5.8, loc='upper right')
fig.tight_layout(); fig.savefig(f'{OUT}/fig_centres.png'); plt.close(fig)
print('figures written')
