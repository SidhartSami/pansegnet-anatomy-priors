"""Label-conditioned T1-like renderer (parametric, SynthSeg-style; NO learned weights, CPU numpy/scipy).

Input: a label map (Task211 convention: 0 = background/unknown, 1 = pancreas, 2..K+1 = reliable organs), a body mask and the voxel
spacing. Output: a float32 image with exactly the geometry of the label map. The label map is never modified; spatial augmentation
(rotation, scaling, elastic, mirroring) is left to nnU-Net's own pipeline, which transforms image and label together.

Modes (all share bias field, blur, noise, gamma):
  'unconstrained' : every class mean drawn independently from U(0.05, 1.0)                  (classic domain randomisation)
  'calibrated_v1' : fixed organ priors measured on 42 reliable training cases, white texture, flat unlabelled tissue (the Phase-4 prototype)
  'v2'            : empirical multivariate prior: the organ contrast vector of ONE real training case is drawn from a PriorBank (cross-organ
                    correlations and the pancreas-vs-liver ordering are inherited), spatially correlated organ texture, unlabelled tissue split
                    into smooth sub-regions, a subcutaneous fat band, and a kidney cortex/medulla model (rim/core ratio from real cases)
Everything the v2 renderer knows about real images comes from a PriorBank built on TRAINING-fold cases only.
Body mask: derive_body_mask() thresholds the real training image (outline only; no internal appearance is taken from the image).
"""
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

ORGANS = ['liver', 'spleen', 'stomach', 'duodenum', 'kidney_left', 'kidney_right', 'aorta', 'inferior_vena_cava',
          'portal_vein_and_splenic_vein', 'adrenal_gland_left', 'adrenal_gland_right', 'small_bowel', 'colon']
NAMES = {1: 'pancreas', **{i + 2: n for i, n in enumerate(ORGANS)}}
# Phase-4 calibrated priors (mean intensity relative to the 99.5th percentile, 42 reliable training cases); unmeasured organs are
# plausible soft-tissue values (UNMEASURED: duodenum, portal vein, adrenals).
PRIOR_V1 = dict(air=0.02, body=0.18, pancreas=0.57, liver=0.44, spleen=0.67, stomach=0.44, duodenum=0.45, kidney_left=0.75,
                kidney_right=0.78, aorta=0.95, inferior_vena_cava=0.53, portal_vein_and_splenic_vein=0.60,
                adrenal_gland_left=0.45, adrenal_gland_right=0.45, small_bowel=0.51, colon=0.32)
CV_V1 = dict(air=0.5, body=0.35, pancreas=0.20, liver=0.17, spleen=0.16, kidney_left=0.27, kidney_right=0.27, stomach=0.5,
             aorta=0.10, inferior_vena_cava=0.30, small_bowel=0.40, colon=0.44)


@dataclass
class RenderConfig:
    blur_inplane: tuple = (0.3, 1.1)   # Gaussian sigma in voxels (in-plane)
    blur_thru: tuple = (0.2, 0.9)      # through-plane sigma in voxels (slice-thickness variation)
    bias_amp: tuple = (0.1, 0.4)
    gamma: tuple = (0.8, 1.3)
    noise_sd: tuple = (0.0, 0.03)
    gain_sigma: float = 0.15           # log-normal global gain (v1/v2)
    jitter_sigma: float = 0.10         # per-class log-normal jitter (v1/v2)
    texture: bool = True               # v2: spatially correlated organ texture
    fat_band_mm: tuple = (4.0, 15.0)   # v2: subcutaneous band thickness
    kidney_rim_mm: tuple = (2.5, 5.0)  # v2: cortex thickness
    tissue_regions: bool = True        # v2: smooth sub-regions of the unlabelled tissue


def derive_body_mask(img):
    """Outline of the patient from the real training image (threshold, hole filling, largest component)."""
    m = img > np.percentile(img, 30)
    m = ndi.binary_opening(m, structure=np.ones((3, 3, 1)))
    lab, n = ndi.label(m)
    if n > 1:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    for z in range(m.shape[2]):
        m[:, :, z] = ndi.binary_fill_holes(m[:, :, z])
    return m


def smooth_field(shape, sigma_vox, rng):
    """Unit-variance smooth random field (coarse grid + linear upsampling: cheap for large sigmas)."""
    stride = [max(1, int(round(s))) for s in sigma_vox]
    coarse = [int(np.ceil(sh / st)) + 2 for sh, st in zip(shape, stride)]
    f = ndi.gaussian_filter(rng.normal(0, 1, coarse), [s / st for s, st in zip(sigma_vox, stride)], mode='reflect')
    up = ndi.zoom(f, [sh / c for sh, c in zip(shape, coarse)], order=1)
    out = np.zeros(shape, np.float32)
    sl = tuple(slice(0, min(a, b)) for a, b in zip(shape, up.shape))
    out[sl] = up[sl]
    return (out - out.mean()) / (out.std() + 1e-8)


def inplane_edt(mask, spacing, down=2):
    """Per-slice-like Euclidean distance (mm) to the nearest False voxel, in-plane only, computed on a downsampled grid."""
    sx, sy = spacing[0], spacing[1]
    m = mask[::down, ::down, :]
    d = ndi.distance_transform_edt(m, sampling=(sx * down, sy * down, 1e4))
    up = ndi.zoom(d, [mask.shape[0] / m.shape[0], mask.shape[1] / m.shape[1], 1], order=1)
    out = np.zeros(mask.shape, np.float32)
    sl = tuple(slice(0, min(a, b)) for a, b in zip(mask.shape, up.shape))
    out[sl] = up[sl]
    return out


class PriorBank:
    """Per-real-case appearance statistics (relative intensities) from TRAINING-fold cases; used by the v2 renderer."""

    def __init__(self, stats):
        self.stats = [s for s in stats if s is not None]
        self.cases = [s['case'] for s in self.stats]
        keys = ['organ_mean', 'organ_cv']
        self.organ_correction = {}  # v2_1: closed-loop per-organ mean correction estimated on the calibration half
        self.median = {k: {n: float(np.nanmedian([s[k].get(n, np.nan) for s in self.stats])) for n in ['pancreas'] + ORGANS} for k in keys}
        for scalar, fb in [('tissue_mean', 0.18), ('tissue_cv', 0.35), ('fat_band_mean', 0.18), ('air_mean', 0.02), ('kidney_ratio', 1.15), ('kidney_cortex_ratio', 1.08)]:
            v = [s[scalar] for s in self.stats if np.isfinite(s.get(scalar, np.nan))]
            self.median[scalar] = float(np.median(v)) if v else fb

    def sample(self, rng, exclude=None):
        pool = [s for s in self.stats if s['case'] != exclude]
        return pool[int(rng.integers(len(pool)))]

    def get(self, st, key, name=None):
        if name is None:
            v = st.get(key, np.nan)
            return v if np.isfinite(v) else self.median[key]
        v = st[key].get(name, np.nan)
        return v if np.isfinite(v) else self.median[key][name]


def _finish(img, lab_shape, rng, cfg, spacing, body, noise_first=False):
    """Bias field, resolution (blur), noise, gamma, normalisation by the body's 99.5th percentile. Shared by all modes.
    noise_first (v2_1): noise is added BEFORE the resolution blur, as in a real acquisition, so it is spatially correlated."""
    img = img * np.exp(smooth_field(lab_shape, (20, 20, 3), rng) * rng.uniform(*cfg.bias_amp) * 0.5)
    s_in = rng.uniform(*cfg.blur_inplane)
    s_z = rng.uniform(*cfg.blur_thru)
    sd = rng.uniform(*cfg.noise_sd)
    if noise_first and sd > 0:
        img = img + rng.normal(0, sd, img.shape)
    if s_in > 0 or s_z > 0:
        img = ndi.gaussian_filter(img, (s_in, s_in, s_z))
    if (not noise_first) and sd > 0:
        img = img + rng.normal(0, sd, img.shape)
    img = np.clip(img, 0, None)
    g = rng.uniform(*cfg.gamma)
    if g != 1.0:
        img = img ** g
    ref = np.percentile(img[body], 99.5) if body.any() else np.percentile(img, 99.5)
    return (img / (ref + 1e-8)).astype(np.float32)


def render(lab, body, spacing, rng, mode='v2', bank=None, cfg=None, exclude_case=None):
    """lab: int array (Task211 classes); body: bool array; spacing: (sx, sy, sz) mm; rng: np.random.Generator."""
    cfg = cfg or RenderConfig()
    shape = lab.shape
    classes = [1] + [c for c in range(2, 2 + len(ORGANS))]
    img = np.zeros(shape, np.float32)
    tissue = body & (lab == 0)
    if mode == 'unconstrained':
        img[~body] = rng.uniform(0.0, 0.2)
        img[tissue] = rng.uniform(0.05, 1.0)
        for c in classes:
            img[lab == c] = rng.uniform(0.05, 1.0)
        img = img * (1 + 0.2 * rng.normal(0, 1, shape))
        return _finish(img, shape, rng, cfg, spacing, body)
    gain = np.exp(rng.normal(0, cfg.gain_sigma))
    jit = lambda: np.exp(rng.normal(0, cfg.jitter_sigma))
    if mode == 'calibrated_v1':
        img[~body] = PRIOR_V1['air']
        img[tissue] = PRIOR_V1['body'] * gain * jit()
        for c in classes:
            n = NAMES[c]
            m = lab == c
            if m.any():
                img[m] = PRIOR_V1[n] * gain * jit()
        cv = np.full(shape, CV_V1['body'], np.float32)
        for c in classes:
            cv[lab == c] = CV_V1.get(NAMES[c], 0.25)
        img = img * (1 + cv * rng.normal(0, 1, shape))
        return _finish(img, shape, rng, cfg, spacing, body)
    assert mode in ('v2', 'v2_1') and bank is not None
    if mode == 'v2_1':
        return _render_v21(lab, body, spacing, rng, bank, cfg, exclude_case)
    st = bank.sample(rng, exclude=exclude_case)
    g = lambda key, name=None: bank.get(st, key, name)
    img[~body] = g('air_mean')
    # unlabelled tissue: smooth sub-regions with different mean levels
    tm = g('tissue_mean') * gain * jit()
    if cfg.tissue_regions:
        s = rng.uniform(5, 12)
        f = smooth_field(shape, (s, s, rng.uniform(1, 3)), rng)
        reg = np.digitize(f, [-0.6, 0.6])
        fac = rng.uniform(0.7, 1.3, 3)
        img[tissue] = (tm * fac[reg])[tissue]
    else:
        img[tissue] = tm
    # subcutaneous / peripheral band
    t_fat = rng.uniform(*cfg.fat_band_mm)
    d_surf = inplane_edt(body, spacing)
    band = body & (lab == 0) & (d_surf <= t_fat)
    img[band] = g('fat_band_mean') * gain * jit()
    # organs: calibrated mean per real case, spatially correlated texture of organ-specific amplitude
    tex = None
    if cfg.texture:
        s_ip, s_z = rng.uniform(1.0, 3.0), rng.uniform(0.4, 1.2)
        tex = 0.7 * smooth_field(shape, (s_ip, s_ip, s_z), rng) + 0.5 * rng.normal(0, 1, shape)
    if tex is not None:  # unlabelled tissue and the fat band get texture too, scaled by the CV measured on real tissue
        tcv = g('tissue_cv')
        img[tissue] *= 1 + tcv * 0.8 * tex[tissue]
        img[band] *= 1 + tcv * 0.5 * tex[band]
    for c in classes:
        m = lab == c
        if not m.any():
            continue
        n = NAMES[c]
        mean = g('organ_mean', n) * gain * jit()
        cv = g('organ_cv', n)
        img[m] = mean * (1 + (cv * tex[m] if tex is not None else 0))
    # kidney cortex / medulla (rim brighter than core by the rim/core ratio measured on real cases)
    kid = np.isin(lab, [2 + ORGANS.index('kidney_left'), 2 + ORGANS.index('kidney_right')])
    if kid.any():
        ratio = g('kidney_ratio')
        sl = ndi.find_objects(kid.astype(np.uint8))[0]
        pad = tuple(slice(max(0, s.start - 2), s.stop + 2) for s in sl)
        d_in = np.zeros(shape, np.float32)
        d_in[pad] = ndi.distance_transform_edt(kid[pad], sampling=(spacing[0], spacing[1], 1e4))
        rim = kid & (d_in <= rng.uniform(*cfg.kidney_rim_mm))
        core = kid & ~rim
        img[rim] *= np.sqrt(ratio)
        img[core] /= np.sqrt(ratio)
    return _finish(img, shape, rng, cfg, spacing, body)


def _render_v21(lab, body, spacing, rng, bank, cfg, exclude_case):
    """v2_1: changes derived from the F1 findings on the CALIBRATION half only (see the project log 7d)."""
    shape = lab.shape
    st = bank.sample(rng, exclude=exclude_case)
    g = lambda key, name=None: bank.get(st, key, name)
    sg = cfg.jitter_sigma
    jit = lambda: np.exp(rng.normal(-sg * sg / 2, sg))              # mean-preserving
    gain = np.exp(rng.normal(-cfg.gain_sigma ** 2 / 2, cfg.gain_sigma))
    classes = [1] + list(range(2, 2 + len(ORGANS)))
    img = np.zeros(shape, np.float32)
    img[~body] = g('air_mean')
    organ_any = lab > 0
    # smooth organ texture only (no white component): spatially correlated like real tissue
    s_ip, s_z = rng.uniform(1.5, 3.0), rng.uniform(0.5, 1.2)
    tex = smooth_field(shape, (s_ip, s_ip, s_z), rng) if cfg.texture else np.zeros(shape, np.float32)
    org_img = np.zeros(shape, np.float32)
    for c in classes:
        m = lab == c
        if not m.any():
            continue
        n = NAMES[c]
        mean = g('organ_mean', n) * bank.organ_correction.get(n, 1.0) * gain * jit()
        org_img[m] = mean
        img[m] = mean * (1 + g('organ_cv', n) * tex[m])
    # unlabelled tissue: large-scale heterogeneity (real tissue CV ~0.7) with weak local texture, plus a halo toward neighbouring organs
    tissue = body & ~organ_any
    tcv = g('tissue_cv')
    F_large = smooth_field(shape, (rng.uniform(6, 15), rng.uniform(6, 15), rng.uniform(1, 3)), rng) if cfg.tissue_regions else np.zeros(shape, np.float32)
    a1, a2 = (min(0.8 * tcv, 0.9) if cfg.tissue_regions else 0.0), (0.15 if cfg.texture else 0.0)
    tm = g('tissue_mean') * gain * jit() * np.exp(a1 * F_large + a2 * tex - 0.5 * (a1 ** 2 + a2 ** 2))
    d_org = inplane_edt(~organ_any, spacing)
    w_org = organ_any.astype(np.float32)
    sig = (3.0, 3.0, 0.7)
    halo = ndi.gaussian_filter(org_img, sig) / (ndi.gaussian_filter(w_org, sig) + 1e-3)
    w = 0.4 * np.exp(-d_org / 4.0) * (ndi.gaussian_filter(w_org, sig) > 0.02)
    img[tissue] = ((1 - w) * tm + w * halo)[tissue]
    # peripheral (subcutaneous) band
    t_fat = rng.uniform(*cfg.fat_band_mm)
    band = tissue & (inplane_edt(body, spacing) <= t_fat)
    img[band] = (g('fat_band_mean') * gain * jit() * np.exp(0.5 * a1 * F_large - 0.125 * a1 ** 2))[band]
    # kidney by depth: cortex band (1.5-5.5 mm) brighter than the core by the measured cortex/core ratio; the outer rim is left to the blur
    kid = np.isin(lab, [2 + ORGANS.index('kidney_left'), 2 + ORGANS.index('kidney_right')])
    if kid.any():
        rc = g('kidney_cortex_ratio')
        sl = ndi.find_objects(kid.astype(np.uint8))[0]
        pad = tuple(slice(max(0, s.start - 2), s.stop + 2) for s in sl)
        d_in = np.zeros(shape, np.float32)
        d_in[pad] = ndi.distance_transform_edt(kid[pad], sampling=(spacing[0], spacing[1], 1e4))
        cortex = kid & (d_in > 1.5) & (d_in <= 5.5)
        core = kid & (d_in > 5.5)
        img[cortex] *= np.sqrt(rc)
        img[core] /= np.sqrt(rc)
    return _finish(img, shape, rng, cfg, spacing, body, noise_first=True)
