"""Appearance statistics of an image given its label map, computed IDENTICALLY for real and synthetic images (F1 realism check and
the renderer's PriorBank). All intensities are relative to the 99.5th percentile of the body. Organ masks are eroded by one voxel
in-plane to avoid boundary and partial-volume effects. NaN means 'not measurable for this case'."""
import numpy as np
from scipy import ndimage as ndi

from label_to_t1_renderer import NAMES, ORGANS, derive_body_mask, inplane_edt

MAIN = ['pancreas', 'liver', 'spleen', 'kidney_left', 'kidney_right', 'stomach', 'aorta', 'inferior_vena_cava', 'small_bowel', 'colon']
SE = np.ones((3, 3, 1), bool)


def _m(img, mask, min_vox=100):
    v = img[mask]
    return (float(v.mean()), float(v.std() / (v.mean() + 1e-8))) if v.size >= min_vox else (np.nan, np.nan)


def extract_case_stats(img, lab, body, spacing, case=None):
    img = img.astype(np.float32)
    ref = np.percentile(img[body], 99.5)
    im = img / (ref + 1e-8)
    st = dict(case=case, organ_mean={}, organ_cv={})
    for c, n in NAMES.items():
        if n in MAIN or n in ORGANS:
            mk = ndi.binary_erosion(lab == c, structure=SE)
            mu, cv = _m(im, mk)
            st['organ_mean'][n], st['organ_cv'][n] = mu, cv
    om = st['organ_mean']
    kidney = np.nanmean([om.get('kidney_left', np.nan), om.get('kidney_right', np.nan)]) if not (
        np.isnan(om.get('kidney_left', np.nan)) and np.isnan(om.get('kidney_right', np.nan))) else np.nan
    organs_any = lab > 0
    d_org = inplane_edt(~organs_any, spacing)  # distance to the nearest labelled organ (mm)
    d_surf = inplane_edt(body, spacing)
    tissue = body & (lab == 0) & (d_org > 6) & (d_surf > 12)
    st['tissue_mean'], st['tissue_cv'] = _m(im, tissue)
    mu_t = st['tissue_mean']
    # local standard deviation (3x3 in-plane) inside the tissue: a direct 'flatness' measure
    m1 = ndi.uniform_filter(im, (3, 3, 1))
    m2 = ndi.uniform_filter(im * im, (3, 3, 1))
    lsd = np.sqrt(np.clip(m2 - m1 * m1, 0, None))
    st['tissue_local_sd'] = float(np.median(lsd[tissue]) / (mu_t + 1e-8)) if tissue.sum() > 100 else np.nan
    band = body & (lab == 0) & (d_surf <= 10)
    st['fat_band_mean'], _ = _m(im, band)
    st['band_over_tissue'] = st['fat_band_mean'] / mu_t if (np.isfinite(mu_t) and mu_t > 0) else np.nan
    st['air_mean'] = float(im[~body].mean()) if (~body).sum() > 100 else np.nan
    # pancreas contrast to the surrounding shell and to other organs
    pm = ndi.binary_erosion(lab == 1, structure=SE)
    shell = ndi.binary_dilation(lab == 1, structure=np.ones((3, 3, 1)), iterations=3) & ~ndi.binary_dilation(lab == 1, structure=np.ones((3, 3, 1)), iterations=1) & body
    mp, ms = _m(im, pm)[0], (float(im[shell].mean()) if shell.sum() > 50 else np.nan)
    st['pancreas_shell_contrast'] = (mp - ms) / (mp + 1e-8) if np.isfinite(mp) and np.isfinite(ms) else np.nan
    st['ratio_pancreas_liver'] = mp / om['liver'] if np.isfinite(om.get('liver', np.nan)) and om['liver'] > 0 else np.nan
    st['ratio_pancreas_spleen'] = mp / om['spleen'] if np.isfinite(om.get('spleen', np.nan)) and om['spleen'] > 0 else np.nan
    st['ratio_pancreas_kidney'] = mp / kidney if np.isfinite(kidney) and kidney > 0 else np.nan
    # kidney cortex / medulla: mean of the 3 mm outer shell over the mean of the core (>= 7 mm inside)
    kid = np.isin(lab, [2 + ORGANS.index('kidney_left'), 2 + ORGANS.index('kidney_right')])
    st['kidney_ratio'] = np.nan
    st['kidney_cortex_ratio'] = np.nan
    if kid.sum() > 500:
        sl = ndi.find_objects(kid.astype(np.uint8))[0]
        pad = tuple(slice(max(0, s.start - 2), s.stop + 2) for s in sl)
        d_in = np.zeros(lab.shape, np.float32)
        d_in[pad] = ndi.distance_transform_edt(kid[pad], sampling=(spacing[0], spacing[1], 1e4))
        rim, core = kid & (d_in <= 3), kid & (d_in >= 7)
        if rim.sum() > 100 and core.sum() > 100:
            st['kidney_ratio'] = float(im[rim].mean() / (im[core].mean() + 1e-8))
        # radial profile: mean intensity by distance (mm) from the kidney surface, relative to the whole-kidney mean
        edges = [0, 2, 4, 6, 9, 15]
        kmean = im[kid].mean()
        prof = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mk = kid & (d_in > lo) & (d_in <= hi)
            prof.append(float(im[mk].mean() / (kmean + 1e-8)) if mk.sum() > 50 else np.nan)
        st['kidney_profile'] = prof
        c_band = kid & (d_in > 2) & (d_in <= 6)
        c_core = kid & (d_in >= 9)
        if c_band.sum() > 100 and c_core.sum() > 100:
            st['kidney_cortex_ratio'] = float(im[c_band].mean() / (im[c_core].mean() + 1e-8))
    # edge sharpness: gradient magnitude at organ boundaries over gradient in organ interiors
    gm = ndi.gaussian_gradient_magnitude(im, 0.7)
    bnd = organs_any & ~ndi.binary_erosion(organs_any, structure=SE)
    interior = ndi.binary_erosion(organs_any, structure=SE, iterations=3)
    st['edge_ratio'] = float(gm[bnd].mean() / (gm[interior].mean() + 1e-8)) if bnd.sum() > 100 and interior.sum() > 100 else np.nan
    # noise correlation in the liver: lag-1 autocorrelation of the high-pass residual (in-plane and through-plane)
    liv = ndi.binary_erosion(lab == 2, structure=SE, iterations=2)
    st['noise_rho_inplane'] = st['noise_rho_thru'] = np.nan
    if liv.sum() > 500:
        r = im - ndi.gaussian_filter(im, (1.5, 1.5, 0.5))
        a, b = liv[:-1], liv[1:]
        both = a & b
        if both.sum() > 200:
            x, y = r[:-1][both], r[1:][both]
            st['noise_rho_inplane'] = float(np.corrcoef(x, y)[0, 1])
        a, b = liv[:, :, :-1], liv[:, :, 1:]
        both = a & b
        if both.sum() > 200:
            x, y = r[:, :, :-1][both], r[:, :, 1:][both]
            st['noise_rho_thru'] = float(np.corrcoef(x, y)[0, 1])
    return st


FEATURES = (['mean_' + n for n in MAIN] + ['cv_' + n for n in ['pancreas', 'liver', 'spleen', 'kidney_left']] +
            ['ratio_pancreas_liver', 'ratio_pancreas_spleen', 'ratio_pancreas_kidney', 'pancreas_shell_contrast', 'kidney_ratio', 'kidney_cortex_ratio',
             'tissue_mean', 'tissue_cv', 'tissue_local_sd', 'fat_band_mean', 'band_over_tissue', 'edge_ratio', 'noise_rho_inplane',
             'noise_rho_thru'])


def flat(st):
    out = {}
    for f in FEATURES:
        if f.startswith('mean_'):
            out[f] = st['organ_mean'].get(f[5:], np.nan)
        elif f.startswith('cv_'):
            out[f] = st['organ_cv'].get(f[3:], np.nan)
        else:
            out[f] = st.get(f, np.nan)
    return out
