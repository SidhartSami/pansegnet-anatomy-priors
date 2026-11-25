"""Draws the conceptual diagrams of the report as vector PDFs (and PNG previews) into report/figures. Run from the repository root: python report/make_diagrams.py
All diagrams are original drawings made for this report, laid out at print size (6.85 in wide, text 6.3 to 8 pt) so that they stay legible when included at full text width.
Numbers shown come from the nnU-Net plans used in the experiments (patch 32 x 224 x 224, five downsampling stages)."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = 'report/figures'
os.makedirs(OUT, exist_ok=True)
BLUE, LBLUE, ORANGE, LORANGE, GREEN, LGREEN, GREY, LGREY, RED, LRED = '#0072B2', '#dcebf5', '#C77C00', '#fbeccb', '#009E73', '#d9f0e8', '#555555', '#f1f1f1', '#C0392B', '#f6dcd8'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7})
W = 6.85


def canvas(h):
    fig = plt.figure(figsize=(W, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, h); ax.axis('off'); return fig, ax


def box(ax, x, y, w, h, text='', fc=LGREY, ec=GREY, fs=6.8, bold=False, lw=1.0, color='black'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=0.05', fc=fc, ec=ec, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal', color=color, linespacing=1.2)


def arrow(ax, p, q, color=GREY, lw=1.0, ls='-'):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=7, color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0))


def save(fig, name):
    fig.savefig(f'{OUT}/{name}.pdf'); fig.savefig(f'{OUT}/{name}.png', dpi=200); plt.close(fig)


# ------------------------------------------------------------------ 1. architecture
fig, ax = canvas(3.45)
bw, bh = 0.66, 0.40
enc = [(0.28 + 0.5 * i, 2.55 - 0.5 * i) for i in range(5)]
dec = [(W - 0.28 - bw - 0.5 * i, 2.55 - 0.5 * i) for i in range(5)]
for i, ((x, y), (dx, dy)) in enumerate(zip(enc, dec)):
    box(ax, x, y, bw, bh, f'Stage {i + 1}\n2 x conv', fc=LBLUE, ec=BLUE, fs=6.6)
    box(ax, dx, dy, bw, bh, f'Stage {i + 1}\n2 x conv', fc=LGREEN, ec=GREEN, fs=6.6)
    arrow(ax, (x + bw + 0.03, y + bh / 2), (dx - 0.03, dy + bh / 2), color=GREY, ls='--', lw=0.8)
for i in range(4):
    (x, y), (nx, ny) = enc[i], enc[i + 1]
    arrow(ax, (x + bw / 2 + 0.1, y - 0.02), (nx + bw / 2 - 0.1, ny + bh + 0.02), color=BLUE)
    (dx, dy), (ux, uy) = dec[i + 1], dec[i]
    arrow(ax, (dx + bw / 2 + 0.1, dy + bh + 0.02), (ux + bw / 2 - 0.1, uy - 0.02), color=GREEN)
bx, bwid = 2.2, 2.45
box(ax, bx, 0.02, bwid, 0.44, 'Bottleneck: 2 x conv, then attention block', fc=LORANGE, ec=ORANGE, fs=7.0, bold=True, lw=1.6)
arrow(ax, (enc[4][0] + bw / 2, enc[4][1] - 0.02), (enc[4][0] + bw / 2, 0.48), color=BLUE)
arrow(ax, (dec[4][0] + bw / 2, 0.48), (dec[4][0] + bw / 2, dec[4][1] - 0.02), color=GREEN)
box(ax, 0.0, 1.05, 0.8, 0.62, 'Input\n32x224x224\nT1 MRI', fc='white', ec=GREY, fs=6.4)
arrow(ax, (0.4, 1.7), (0.4, 2.53), color=GREY)
box(ax, W - 0.8, 1.05, 0.8, 0.62, 'Output\npancreas vs\nbackground', fc='white', ec=GREY, fs=6.4)
arrow(ax, (W - 0.4, 2.53), (W - 0.4, 1.7), color=GREY)
ax.text(W / 2, 3.32, 'Dashed arrows: skip connections copy encoder features to the decoder at the same resolution', ha='center', fontsize=6.8, color=GREY)
ax.text(bx + bwid + 0.12, 0.24, 'about 4 x 7 x 7 positions\n= about 200 tokens', fontsize=6.6, color=ORANGE, ha='left', va='center', fontweight='bold')
save(fig, 'fig_architecture')

# ------------------------------------------------------------------ 2. attention
fig, ax = canvas(3.1)
ax.text(0.0, 3.0, 'a) Attention block at the bottleneck', fontsize=7.8, fontweight='bold', va='center')
labels = ['Bottleneck\nfeatures\nC x 4 x 7 x 7', 'Flatten to\nN = 196 tokens\n(C features each)', 'Add position\n(small conv\nembedding)', 'Linear\nself-attention\n(multi-head)', 'Feed-forward\n+ residual', 'Reshape to\nvolume;\nto decoder']
fcs = [(LBLUE, BLUE), (LGREY, GREY), (LGREY, GREY), (LORANGE, ORANGE), (LGREY, GREY), (LGREEN, GREEN)]
bwd, gap = 0.98, 0.19
for i, (l, (fc, ec)) in enumerate(zip(labels, fcs)):
    x = i * (bwd + gap)
    box(ax, x, 2.18, bwd, 0.60, l, fc=fc, ec=ec, fs=6.4, bold=(i == 3))
    if i:
        arrow(ax, (x - gap + 0.01, 2.48), (x - 0.01, 2.48))
ax.text(0.0, 1.98, 'Every token exchanges information with every other token, so each region can use evidence from the whole volume\n'
        '(organ layout, vessels); a convolution only sees a small neighbourhood.', fontsize=6.6, color=GREY, va='top', linespacing=1.25)
ax.text(0.0, 1.38, 'b) Standard versus linear attention', fontsize=7.8, fontweight='bold', va='center')
ax.text(0.0, 1.14, 'Standard: softmax(Q K^T) V', fontsize=7.0, fontweight='bold', color=RED, va='center')
box(ax, 0.0, 0.32, 0.62, 0.62, 'Q\nN x d', fc=LRED, ec=RED, fs=6.6); ax.text(0.70, 0.62, 'x', fontsize=9, va='center')
box(ax, 0.82, 0.32, 0.62, 0.62, 'K^T\nd x N', fc=LRED, ec=RED, fs=6.6); ax.text(1.52, 0.62, '=', fontsize=9, va='center')
box(ax, 1.68, 0.20, 0.86, 0.86, 'N x N\nmap', fc='#f0b8b0', ec=RED, fs=6.8)
ax.text(0.0, 0.07, 'cost grows with N squared', fontsize=6.6, color=RED, va='center')
ax.text(3.35, 1.14, 'Linear: softmax(Q) ( softmax(K)^T V )', fontsize=7.0, fontweight='bold', color=GREEN, va='center')
box(ax, 3.35, 0.32, 0.62, 0.62, 'K^T\nd x N', fc=LGREEN, ec=GREEN, fs=6.6); ax.text(4.05, 0.62, 'x', fontsize=9, va='center')
box(ax, 4.17, 0.32, 0.62, 0.62, 'V\nN x d', fc=LGREEN, ec=GREEN, fs=6.6); ax.text(4.87, 0.62, '=', fontsize=9, va='center')
box(ax, 5.03, 0.40, 0.46, 0.46, 'd x d', fc='#b9e3d3', ec=GREEN, fs=6.6); ax.text(5.58, 0.62, 'then x Q', fontsize=6.6, va='center')
ax.text(3.35, 0.07, 'cost grows linearly with N; here N is only about 200', fontsize=6.6, color=GREEN, va='center')
save(fig, 'fig_attention')

# ------------------------------------------------------------------ 3. protocol
fig, ax = canvas(2.55)
box(ax, 0.0, 1.38, 2.55, 1.1, '', fc=LBLUE, ec=BLUE)
ax.text(1.27, 2.30, 'Centres 1-2 (NYU, MCF)', ha='center', fontsize=7.2, fontweight='bold', color=BLUE)
ax.text(1.27, 2.13, '313 labelled T1 cases', ha='center', fontsize=6.6, color=BLUE)
box(ax, 0.12, 1.50, 1.55, 0.50, 'Training: 250', fc='white', ec=BLUE, fs=7.0)
box(ax, 1.75, 1.50, 0.70, 0.50, 'Validation\n63', fc='white', ec=BLUE, fs=6.6)
box(ax, 0.0, 0.06, 2.55, 1.10, '', fc=LORANGE, ec=ORANGE)
ax.text(1.27, 0.98, 'Centres 3-5: external test', ha='center', fontsize=7.2, fontweight='bold', color=ORANGE)
ax.text(1.27, 0.56, 'NWU 30, AHN 17, MCA 25 = 72 cases\nnever seen in training;\nfinal reporting only', ha='center', fontsize=6.6, linespacing=1.3)
box(ax, 3.05, 0.85, 1.40, 0.95, 'Models\n(baseline, plain\nnnU-Net, variants)', fc=LGREY, ec=GREY, fs=6.8)
box(ax, 5.10, 1.55, 1.75, 0.80, 'Internal evaluation\nrules and statistics\nfixed in advance', fc=LGREEN, ec=GREEN, fs=6.6)
box(ax, 5.10, 0.18, 1.75, 0.80, 'External evaluation\nreport only; no\nmodel selection', fc=LGREEN, ec=GREEN, fs=6.6)
arrow(ax, (2.58, 1.75), (3.03, 1.45)); arrow(ax, (4.47, 1.50), (5.08, 1.85)); arrow(ax, (4.47, 1.05), (5.08, 0.70)); arrow(ax, (2.58, 0.45), (5.08, 0.50), color=ORANGE, ls='--')
ax.text(3.8, 0.22, 'inference only', fontsize=6.4, color=ORANGE, ha='center')
save(fig, 'fig_protocol')

# ------------------------------------------------------------------ 4. anatomy priors
fig, ax = canvas(2.45)
ax.text(0.0, 2.33, 'Hypothesis: knowing where liver, spleen, kidneys and vessels are helps place the pancreas.', fontsize=7.2, fontweight='bold', va='center')
box(ax, 0.0, 1.05, 0.85, 0.65, 'T1 MRI\npatch', fc='white', ec=GREY, fs=6.8)
box(ax, 1.15, 0.85, 1.35, 1.05, 'PanSegNet\n(U-Net + attention)', fc=LBLUE, ec=BLUE, fs=7.0, bold=True)
box(ax, 2.90, 1.62, 1.85, 0.52, 'Pancreas: expert labels\nloss weight 1', fc=LGREEN, ec=GREEN, fs=6.6)
box(ax, 2.90, 0.88, 1.85, 0.58, '13 neighbouring organs:\nautomatic pseudo-labels\nloss weight 0.5', fc=LORANGE, ec=ORANGE, fs=6.4)
box(ax, 2.90, 0.10, 1.85, 0.58, 'Organ unreliable in this\ncase? Ignored in the loss\n(not treated as background)', fc=LRED, ec=RED, fs=6.2)
box(ax, 5.20, 0.85, 1.65, 1.05, 'Dice + cross-entropy\nover pancreas and\nvalid organs', fc=LGREY, ec=GREY, fs=6.6)
arrow(ax, (0.87, 1.37), (1.13, 1.37)); arrow(ax, (2.52, 1.62), (2.88, 1.88)); arrow(ax, (2.52, 1.30), (2.88, 1.17)); arrow(ax, (4.77, 1.88), (5.18, 1.65)); arrow(ax, (4.77, 1.17), (5.18, 1.20)); arrow(ax, (3.82, 0.70), (3.82, 0.86), color=RED)
save(fig, 'fig_anatomy_prior')

# ------------------------------------------------------------------ 5. ensemble and self-training
fig, ax = canvas(2.65)
ax.text(0.0, 2.55, 'a) Ensemble', fontsize=7.8, fontweight='bold', va='center')
names = ['PanSegNet', 'Seed repeat', 'Appearance random.', 'Anatomy prior', 'nnU-Net 600 ep', 'nnU-Net 1000 ep']
for i, n in enumerate(names):
    y = 2.05 - i * 0.36
    box(ax, 0.0, y - 0.13, 1.25, 0.28, n, fc=LBLUE, ec=BLUE, fs=6.3)
    arrow(ax, (1.27, y + 0.01), (1.62, 1.20), lw=0.7)
box(ax, 1.65, 0.85, 1.05, 0.70, 'Average\npancreas\nprobability', fc=LGREEN, ec=GREEN, fs=6.6)
box(ax, 3.05, 1.00, 0.70, 0.40, 'Threshold\n0.5', fc=LGREY, ec=GREY, fs=6.4)
arrow(ax, (2.72, 1.20), (3.03, 1.20)); arrow(ax, (3.77, 1.20), (4.05, 1.20))
ax.text(0.0, 0.05, 'Each model is trained separately; combining them is an inference step.', fontsize=6.4, color=GREY, va='center')
ax.text(4.15, 2.55, 'b) Self-training (unsupervised adaptation)', fontsize=7.8, fontweight='bold', va='center')
box(ax, 4.15, 1.80, 1.45, 0.50, 'Ensemble labels the\n72 external images', fc=LGREEN, ec=GREEN, fs=6.3)
box(ax, 4.15, 1.00, 1.45, 0.55, 'Student: 250 real +\n72 pseudo-labelled', fc=LBLUE, ec=BLUE, fs=6.3)
box(ax, 4.15, 0.20, 1.45, 0.55, 'Scored on expert labels\n(never used to train)', fc=LORANGE, ec=ORANGE, fs=6.3)
arrow(ax, (4.87, 1.78), (4.87, 1.57)); arrow(ax, (4.87, 0.98), (4.87, 0.77))
ax.text(5.72, 1.15, 'Caution:\nthe student saw\nthe test images\n(not their labels):\ntransductive', fontsize=6.2, color=RED, va='center', linespacing=1.25)
save(fig, 'fig_ensemble_selftrain')

# ------------------------------------------------------------------ 6. generative components
fig, ax = canvas(2.0)
ax.text(0.0, 1.9, 'Generative components tested', fontsize=7.8, fontweight='bold', va='center')
rows = [(1.05, ['Label map\n(organs, pancreas)', 'Label-conditioned\nT1 renderer', 'Train on synthetic\n(or mixed) data', 'Synthetic-only Dice\n0.26-0.34 on real scans:\nnegative']),
        (0.15, ['Real image', 'Random brightness curve,\nbias field, blur, mixing', 'Train on randomised\nreal images', 'No gain beyond\nrun-to-run noise'])]
fc = [(LGREY, GREY), (LORANGE, ORANGE), (LBLUE, BLUE), (LRED, RED)]
for y, ts in rows:
    for i, (t, (f, e)) in enumerate(zip(ts, fc)):
        x = i * (1.55 + 0.22)
        box(ax, x, y, 1.55, 0.62, t, fc=f, ec=e, fs=6.3, bold=(i == 1))
        if i:
            arrow(ax, (x - 0.21, y + 0.31), (x - 0.01, y + 0.31))
save(fig, 'fig_generative')
print('diagrams written to', OUT)
