"""Report panels drawn from real results (run from the repository root: python scripts/make_panels_7_8.py).
panel7.png: mean Dice gain over the reproduced baseline (points), internal and external, from results/ensemble_arm_c/v3_*_percase.json.
panel8.png: qualitative grid cropped from the real overlay figures in docs/figures (same cases, slices and 3D Dice values)."""
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D

R = 'results/ensemble_arm_c/'
OUT = 'report/figures/'
val = json.load(open(R + 'v3_val_percase.json')); ext = json.load(open(R + 'v3_ext_percase.json'))
ft = json.load(open(R + 'fewshot_percase.json'))
val['fewshot'], ext['fewshot'] = ft['val'], ft['ext']
BLUE, ORANGE = '#1565C0', '#F29111'
plt.rcParams.update({'font.family': 'DejaVu Sans'})


def gain(d, m):
    cs = sorted(d['panseg'])
    return 100 * (np.mean([d[m][c]['dice'] for c in cs]) - np.mean([d['panseg'][c]['dice'] for c in cs]))


# ---------------- panel 7
rows = [('base_s2', 'Seed repeat'), ('nnunet600', 'nnU-Net (600 ep)'), ('nnunet1000', 'nnU-Net (1000 ep)'), ('anatB', 'Anatomy priors'),
        ('domrand', 'Appearance rand.'), ('selftrain', 'Self-training*'), ('E6_all', 'Six-model ensemble'), ('fewshot', 'Few-shot adaptation†')]
vi = [gain(val, k) for k, _ in rows]; ve = [gain(ext, k) for k, _ in rows]
fig, ax = plt.subplots(figsize=(5.4, 3.6))
y = np.arange(len(rows))
for i in range(len(rows)):
    ax.plot([vi[i], ve[i]], [y[i], y[i]], color='#222222', lw=1.1, zorder=1)
ax.scatter(vi, y, s=62, color=BLUE, zorder=3, label='Internal (63 cases)')
ax.scatter(ve, y, s=62, color=ORANGE, zorder=2, label='External (72 cases)')
ax.set_yticks(y); ax.set_yticklabels([n for _, n in rows], fontsize=9); ax.invert_yaxis()
ax.set_xlim(-0.1, 1.0); ax.set_xticks(np.arange(0, 1.01, 0.2)); ax.axvline(0, color='#777777', lw=0.8); ax.tick_params(axis='x', labelsize=8.5)
ax.set_xlabel('Mean Dice gain over baseline (points)', fontsize=9)
ax.grid(axis='x', ls='--', lw=0.6, color='#cccccc'); ax.set_axisbelow(True)
ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(axis='y', length=0)
ax.legend(loc='lower center', bbox_to_anchor=(0.36, 1.0), ncol=2, frameon=False, fontsize=9, handletextpad=0.3)
assert min(vi + ve) >= -0.1 and max(vi + ve) <= 1.0
fig.tight_layout(); fig.savefig(OUT + 'panel7.png', dpi=400); plt.close(fig)
for (k, n), a, b in zip(rows, vi, ve):
    print(f'{n:20s} internal {a:+.2f}  external {b:+.2f}')

# ---------------- panel 8
meta = json.load(open('docs/figures/overlays_meta.json'))


def layout(im):
    dark = (im.sum(2) < 600)
    cols = dark[int(0.30 * im.shape[0]):int(0.95 * im.shape[0])].mean(0) > 0.55
    spans, start = [], None
    for x, f in enumerate(list(cols) + [False]):
        if f and start is None:
            start = x
        if not f and start is not None:
            if x - start > 150:
                spans.append((start, x))
            start = None
    assert len(spans) == 4, spans
    x0, x1 = spans[0]
    rr = np.where(dark[:, x0:x1].mean(1) > 0.55)[0]
    return spans, rr.min(), rr.max() + 1


ref = np.array(Image.open('docs/figures/MCF_0034.png').convert('RGB'))
spans, y0, y1 = layout(ref)
cases = [('MCF_0034', 'Internal\n(↑)', '#DDF0DA', '#1b5e20'), ('NWU_0004', 'External\n(↑)', '#DDF0DA', '#1b5e20'), ('NYU_0095', 'Failure\n(↓)', '#FBDCDC', '#8e1b1b')]
W, H = 6.7, 4.55
fig = plt.figure(figsize=(W, H)); bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(0, H); bg.axis('off')
cell, gap, left = 1.20, 0.05, 0.78
titles = ['T1 MRI', 'Expert label', 'Baseline', 'Ensemble']
for k, t in enumerate(titles):
    bg.text(left + k * (cell + gap) + cell / 2, H - 0.14, t, ha='center', va='center', fontsize=9.5, fontweight='bold')
dx = left + 4 * (cell + gap) + 0.06
bg.text(dx + 0.38, H - 0.14, '3D Dice', ha='center', va='center', fontsize=9.5, fontweight='bold')
for r, (c, lab, fc, tc) in enumerate(cases):
    im = np.array(Image.open(f'docs/figures/{c}.png').convert('RGB'))
    assert im.shape == ref.shape
    yb = H - 0.32 - (r + 1) * cell - r * gap
    bg.add_patch(FancyBboxPatch((0.04, yb + 0.02), left - 0.12, cell - 0.04, boxstyle='round,pad=0,rounding_size=0.08', fc=fc, ec='none'))
    bg.text(0.04 + (left - 0.12) / 2, yb + cell / 2, lab, ha='center', va='center', fontsize=9, fontweight='bold', color=tc, linespacing=1.4)
    for k, (a, b) in enumerate(spans):
        ax = fig.add_axes([(left + k * (cell + gap)) / W, yb / H, cell / W, cell / H])
        ax.imshow(im[y0:y1, a:b], aspect='auto', interpolation='lanczos'); ax.axis('off')
    d = meta[c]['dice3d']
    bg.add_patch(FancyBboxPatch((dx, yb + 0.22), 0.76, cell - 0.44, boxstyle='round,pad=0,rounding_size=0.08', fc='white', ec='#c9ced6', lw=0.8))
    bg.text(dx + 0.38, yb + cell / 2 + 0.13, f"{d['baseline']:.3f} →", ha='center', va='center', fontsize=9.5)
    bg.text(dx + 0.38, yb + cell / 2 - 0.13, f"{d['ensemble']:.3f}", ha='center', va='center', fontsize=10.5, fontweight='bold')
fig.legend([Line2D([], [], color='#00b7eb', lw=2.4), Line2D([], [], color='#ff7f00', lw=2.4)], ['Ground truth', 'Prediction'], loc='lower center', ncol=2, frameon=False, fontsize=9)
fig.savefig(OUT + 'panel8.png', dpi=300); plt.close(fig)

# ---------------- trim the white margins of the cropped panels 1-6
for n in range(1, 7):
    im = Image.open(f'{OUT}panel{n}.png').convert('RGB')
    a = np.array(im).astype(int)
    ink = (np.abs(a - 255).sum(2) > 45)
    ys = np.where(ink.mean(1) > 0.004)[0]; xs = np.where(ink.mean(0) > 0.004)[0]
    im.crop((max(xs.min() - 8, 0), max(ys.min() - 8, 0), min(xs.max() + 9, im.width), min(ys.max() + 9, im.height))).save(f'{OUT}panel{n}.png')
print('panels written')
