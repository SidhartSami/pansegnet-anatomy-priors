"""Qualitative figures: MRI, expert ground truth, baseline PanSegNet and the six-model ensemble, on the axial slice with the largest ground-truth area.
Cases were chosen from per-case Dice differences (ensemble minus baseline): the largest gains on the internal and external sets, plus the largest loss on each so the figure is not cherry-picked.
Inference only. Colour-blind-safe contours: ground truth cyan, prediction orange."""
import json, os, pickle, sys
import numpy as np, SimpleITK as sitk
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = '/raid2/sidhart/pansegnet'
OUT = f'{R}/overlays'; os.makedirs(OUT, exist_ok=True)
MODELS = ['panseg', 'base_s2', 'domrand', 'anatB', 'nnunet1000', 'nnunet600']
CASES = [('val', '', c, k) for c, k in (('MCF_0034', 'gain'), ('MCF_0114', 'gain'), ('NYU_0070', 'gain'), ('NYU_0139', 'gain'), ('NYU_0095', 'loss'))] + \
        [('ext', c[:3], c, k) for c, k in (('NWU_0004', 'gain'), ('MCA_0024', 'gain'), ('MCA_0016', 'gain'), ('NWU_0024', 'gain'), ('MCA_0010', 'loss'))]


def paths(grp, g, c):
    if grp == 'val':
        return (f'{R}/predictions/ablation/imagesVal/{c}_0000.nii.gz', f'{R}/nnunet_train/raw/nnUNet_raw_data/Task210_PancreasT1MRI/labelsTr/{c}.nii.gz', f'{R}/ens/val')
    return (f'{R}/data/inference/t1/{g}/imagesTs/{c}_0000.nii.gz', f'{R}/data/inference/t1/{g}/labels/{c}.nii.gz', f'{R}/ens/ext')


def prob(base, m, g, c, shape):
    d = f'{base}/{m}/{g}' if g else f'{base}/{m}'
    z = np.load(f'{d}/{c}.npz')['softmax'][1].astype(np.float32)
    bb = pickle.load(open(f'{d}/{c}.pkl', 'rb'))['crop_bbox']
    full = np.zeros(shape, np.float32); full[tuple(slice(int(a), int(b)) for a, b in bb)] = z
    return full


def dice(a, b):
    s = a.sum() + b.sum()
    return 2.0 * (a & b).sum() / s if s else 1.0


meta = {}
fig_all, axes_all = plt.subplots(len(CASES), 4, figsize=(11, 2.9 * len(CASES)))
for r, (grp, g, c, kind) in enumerate(CASES):
    ip, gp, base = paths(grp, g, c)
    img = sitk.GetArrayFromImage(sitk.ReadImage(ip)); gt = sitk.GetArrayFromImage(sitk.ReadImage(gp)) > 0
    basepred = prob(base, 'panseg', g, c, gt.shape) > 0.5
    ens = np.mean([prob(base, m, g, c, gt.shape) for m in MODELS], 0) > 0.5
    z = int(np.argmax(gt.sum((1, 2))))
    ys, xs = np.nonzero(gt[z]); cy, cx = int(ys.mean()), int(xs.mean()); h = 70
    y0, y1 = max(cy - h, 0), min(cy + h, gt.shape[1]); x0, x1 = max(cx - h, 0), min(cx + h, gt.shape[2])
    im = img[z, y0:y1, x0:x1]; lo, hi = np.percentile(img[z], [1, 99.5])
    d3 = dict(baseline=float(dice(basepred, gt)), ensemble=float(dice(ens, gt)))
    d2 = dict(baseline=float(dice(basepred[z], gt[z])), ensemble=float(dice(ens[z], gt[z])))
    meta[c] = dict(set=grp, kind=kind, slice=z, dice3d=d3, dice_slice=d2)
    panels = [('MRI (T1)', None, None), ('Ground truth', gt[z], 'ground truth'), (f'Baseline PanSegNet\n3D Dice {d3["baseline"]:.3f} (slice {d2["baseline"]:.2f})', basepred[z], 'baseline'), (f'Six-model ensemble\n3D Dice {d3["ensemble"]:.3f} (slice {d2["ensemble"]:.2f})', ens[z], 'ensemble')]
    for axs in (axes_all[r], None):
        fig1 = None
        if axs is None:
            fig1, axs = plt.subplots(1, 4, figsize=(11, 3.2))
        for j, (title, m, _) in enumerate(panels):
            ax = axs[j]; ax.imshow(im, cmap='gray', vmin=lo, vmax=hi); ax.axis('off')
            if m is not None:
                if j > 1:
                    ax.contour(gt[z, y0:y1, x0:x1], levels=[0.5], colors='#00b7eb', linewidths=1.0)
                ax.contour(m[y0:y1, x0:x1], levels=[0.5], colors='#ff7f00' if j > 1 else '#00b7eb', linewidths=1.3)
            ax.set_title(title if r == 0 or fig1 is not None else title.split('\n')[-1] if '\n' in title else '', fontsize=8)
        if r >= 0 and axs is axes_all[r]:
            axes_all[r][0].text(-0.05, 0.5, f'{c} ({"gain" if kind == "gain" else "loss"})', transform=axes_all[r][0].transAxes, rotation=90, va='center', ha='right', fontsize=8)
        if fig1 is not None:
            fig1.suptitle(f'{c} ({grp}), axial slice {z}; contours: ground truth (cyan), prediction (orange)', fontsize=9)
            fig1.tight_layout(rect=(0, 0, 1, 0.93)); fig1.savefig(f'{OUT}/{c}.png', dpi=150); plt.close(fig1)
    print(c, d3, flush=True)
fig_all.suptitle('Ground truth (cyan) and prediction (orange); gains first, largest losses last in each set', fontsize=10)
fig_all.tight_layout(rect=(0, 0, 1, 0.985)); fig_all.savefig(f'{OUT}/overview.png', dpi=130)
json.dump(meta, open(f'{OUT}/overlays_meta.json', 'w'), indent=1)
open(f'{OUT}/DONE', 'w').write('ok')
