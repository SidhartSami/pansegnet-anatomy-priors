"""Pie chart of the data split (385 labelled T1 cases): training, validation and external test. Run from the repository root: python report/make_split_pie.py"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sizes = [250, 63, 72]
labels = ['Training', 'Validation', 'External test']
colors = ['#009E73', '#E69F00', '#0072B2']
total = sum(sizes)
plt.rcParams.update({'font.family': 'DejaVu Sans'})
fig, ax = plt.subplots(figsize=(4.6, 3.1))
fig.patch.set_facecolor('#faf5ee'); ax.set_facecolor('#faf5ee')
wedges, _ = ax.pie(sizes, colors=colors, startangle=90, counterclock=False, wedgeprops=dict(edgecolor='white', linewidth=1.5))
import math
for w, n, lab in zip(wedges, sizes, labels):
    ang = math.radians((w.theta1 + w.theta2) / 2)
    r = 0.62
    ax.text(r * math.cos(ang), r * math.sin(ang), f'{lab.replace(" ", chr(10))}\n{n} cases\n{100 * n / total:.0f}%', ha='center', va='center', fontsize=8.5, fontweight='bold', color='white' if lab != 'Validation' else 'black', linespacing=1.25)
ax.legend(wedges, [f'{l} ({n})' for l, n in zip(labels, sizes)], loc='center left', bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=8.5)
ax.set_title(f'Labelled T1 cases: {total} in total', fontsize=9, pad=6)
ax.axis('equal')
fig.tight_layout()
fig.savefig('report/figures/fig_split_pie.pdf', facecolor=fig.get_facecolor()); fig.savefig('report/figures/fig_split_pie.png', dpi=200, facecolor=fig.get_facecolor())
print('written')
