"""Pie chart of the data split (385 labelled T1 cases): training, validation and external test. Run from the repository root: python report/make_split_pie.py"""
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# order and colours follow the style of the reference chart (validation, test, training clockwise from the top)
items = [('Validation', 63, '#F4A24B'), ('External test', 72, '#1778B0'), ('Training', 250, '#5C9E58')]
total = sum(n for _, n, _ in items)
BG = '#FAF4EA'
plt.rcParams.update({'font.family': 'DejaVu Sans'})
fig, ax = plt.subplots(figsize=(4.8, 3.3))
fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
wedges, _ = ax.pie([n for _, n, _ in items], colors=[c for _, _, c in items], startangle=90, counterclock=False,
                   wedgeprops=dict(edgecolor='white', linewidth=1.2), radius=1.0)
for w, (lab, n, _) in zip(wedges, items):
    ang = math.radians((w.theta1 + w.theta2) / 2)
    r = 0.60 if lab != 'External test' else 0.64
    ax.text(r * math.cos(ang), r * math.sin(ang), f'{lab.replace(" ", chr(10))}\n{n} ({100 * n / total:.0f}%)', ha='center', va='center', fontsize=10, color='black', linespacing=1.2)
order = ['Training', 'Validation', 'External test']
colour = {lab: c for lab, _, c in items}
ax.legend([Patch(facecolor=colour[l], edgecolor='none') for l in order], order, loc='center left', bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=10,
          handlelength=1.1, handleheight=1.1, borderaxespad=0.2)
ax.axis('equal')
fig.subplots_adjust(left=0.01, right=0.70, top=0.98, bottom=0.02)
fig.savefig('report/figures/fig_split_pie.pdf', facecolor=BG); fig.savefig('report/figures/fig_split_pie.png', dpi=220, facecolor=BG)
print('written')
