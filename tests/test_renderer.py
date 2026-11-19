"""CPU tests of the label-to-T1 renderer on small synthetic label volumes (no real data, no GPU)."""
import hashlib
import os
import sys

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.environ.get('RENDER_DIR', '/raid2/sidhart/pansegnet/render'))
from label_to_t1_renderer import NAMES, ORGANS, PriorBank, RenderConfig, render  # noqa: E402

SHAPE = (72, 72, 24)
SP = (1.1, 1.1, 4.4)
C_LIVER, C_SPLEEN = 2, 3
C_KL = 2 + ORGANS.index('kidney_left')
DET = RenderConfig(blur_inplane=(0, 0), blur_thru=(0, 0), bias_amp=(0, 0), gamma=(1, 1), noise_sd=(0, 0), gain_sigma=0.0,
                   jitter_sigma=0.0, texture=False, tissue_regions=False, fat_band_mm=(0, 0), kidney_rim_mm=(3, 3))


def ball(c, r):
    g = np.indices(SHAPE)
    return ((g[0] - c[0]) ** 2 + (g[1] - c[1]) ** 2 + ((g[2] - c[2]) * 2.5) ** 2) <= r * r


def volume():
    g = np.indices(SHAPE)
    body = (((g[0] - 36) / 32.0) ** 2 + ((g[1] - 36) / 26.0) ** 2) <= 1
    body = np.repeat(body[:, :, :1], SHAPE[2], axis=2)
    lab = np.zeros(SHAPE, np.int16)
    lab[ball((26, 30, 12), 7) & body] = C_LIVER
    lab[ball((46, 30, 12), 5) & body] = C_SPLEEN
    lab[ball((36, 44, 12), 6) & body] = C_KL
    lab[ball((36, 36, 12), 4) & body] = 1
    return lab, body


def bank(panc=0.6, liver=0.4, spleen=0.7, kidney=0.8, ratio=1.5, n=3):
    s = []
    for i in range(n):
        s.append(dict(case=f'c{i}', organ_mean={'pancreas': panc, 'liver': liver, 'spleen': spleen, 'kidney_left': kidney,
                                                 'kidney_right': kidney}, organ_cv={'pancreas': 0.2, 'liver': 0.17, 'spleen': 0.16,
                                                                                    'kidney_left': 0.27, 'kidney_right': 0.27},
                      tissue_mean=0.18, tissue_cv=0.3, fat_band_mean=0.25, air_mean=0.02, kidney_ratio=ratio))
    return PriorBank(s)


def rng(seed=0):
    return np.random.default_rng(seed)


def test_geometry_and_inputs_unchanged():
    lab, body = volume()
    h1, h2 = hashlib.md5(lab.tobytes()).hexdigest(), hashlib.md5(body.tobytes()).hexdigest()
    for mode in ['unconstrained', 'calibrated_v1', 'v2']:
        img = render(lab, body, SP, rng(1), mode=mode, bank=bank())
        assert img.shape == lab.shape and img.dtype == np.float32
        assert np.isfinite(img).all() and img.min() >= 0
    assert hashlib.md5(lab.tobytes()).hexdigest() == h1 and hashlib.md5(body.tobytes()).hexdigest() == h2


def test_intensity_aligned_with_labels():
    lab, body = volume()
    b = bank(panc=0.95, liver=0.15, spleen=0.15, kidney=0.15)
    cfg = RenderConfig(**{**DET.__dict__, 'blur_inplane': (0.3, 0.3), 'blur_thru': (0.2, 0.2)})
    img = render(lab, body, SP, rng(2), mode='v2', bank=b, cfg=cfg)
    hot = img > 0.5 * img.max()  # relative: the renderer normalises by the body's 99.5th percentile, not by the pancreas
    c_img = np.array(ndi.center_of_mass(hot))
    c_lab = np.array(ndi.center_of_mass(lab == 1))
    assert np.abs(c_img - c_lab).max() < 1.0, (c_img, c_lab)
    gm = ndi.gaussian_gradient_magnitude(img, 0.7)
    bnd = (lab > 0) & ~ndi.binary_erosion(lab > 0, structure=np.ones((3, 3, 1)))
    inner = ndi.binary_erosion(lab > 0, structure=np.ones((3, 3, 1)), iterations=2)
    assert gm[bnd].mean() > 2.0 * gm[inner].mean()


def test_class_means_follow_the_prior_and_ordering():
    lab, body = volume()
    b = bank(panc=0.6, liver=0.4, spleen=0.7)
    img = render(lab, body, SP, rng(3), mode='v2', bank=b, cfg=DET)
    er = lambda c: ndi.binary_erosion(lab == c, structure=np.ones((3, 3, 1)))
    m = lambda c: img[er(c)].mean()
    assert abs(m(C_LIVER) / m(C_SPLEEN) - 0.4 / 0.7) < 1e-3
    assert abs(m(1) / m(C_LIVER) - 0.6 / 0.4) < 1e-3
    wins = sum(render(lab, body, SP, rng(s), mode='v2', bank=b)[er(1)].mean() > render(lab, body, SP, rng(s), mode='v2', bank=b)[er(C_LIVER)].mean()
               for s in range(15))
    assert wins >= 14  # the pancreas-brighter-than-liver ordering of the bank is inherited under the default randomisation


def test_unconstrained_mode_has_no_ordering():
    lab, body = volume()
    er = lambda c: ndi.binary_erosion(lab == c, structure=np.ones((3, 3, 1)))
    wins = 0
    for s in range(120):
        img = render(lab, body, SP, rng(100 + s), mode='unconstrained')
        wins += img[er(1)].mean() > img[er(C_LIVER)].mean()
    assert 0.35 < wins / 120 < 0.65, wins / 120


def test_reproducible_and_seed_dependent():
    lab, body = volume()
    a = render(lab, body, SP, rng(7), mode='v2', bank=bank())
    b = render(lab, body, SP, rng(7), mode='v2', bank=bank())
    c = render(lab, body, SP, rng(8), mode='v2', bank=bank())
    assert a.tobytes() == b.tobytes()
    assert np.abs(a - c).mean() > 1e-3


def test_missing_organs_are_fine():
    lab = np.zeros(SHAPE, np.int16)
    _, body = volume()
    lab[ball((36, 36, 12), 4) & body] = 1  # only the pancreas present
    img = render(lab, body, SP, rng(4), mode='v2', bank=bank())
    assert np.isfinite(img).all() and img[lab == 1].mean() > 0


def test_kidney_cortex_medulla_ratio():
    lab, body = volume()
    img = render(lab, body, SP, rng(5), mode='v2', bank=bank(ratio=1.5), cfg=DET)
    k = lab == C_KL
    d = ndi.distance_transform_edt(k, sampling=(SP[0], SP[1], 1e4))
    rim, core = k & (d <= 3), k & (d > 3)
    assert abs(img[rim].mean() / img[core].mean() - 1.5) < 0.05, img[rim].mean() / img[core].mean()
    flat = render(lab, body, SP, rng(5), mode='calibrated_v1', cfg=DET)
    assert abs(flat[rim].mean() / flat[core].mean() - 1.0) < 0.15  # v1 has no cortex model


def test_fat_band_thickness_in_mm():
    lab, body = volume()
    cfg = RenderConfig(**{**DET.__dict__, 'fat_band_mm': (8, 8)})
    img = render(lab, body, SP, rng(6), mode='v2', bank=bank(), cfg=cfg)
    row = img[:, 36, 12]
    inside = np.where(body[:, 36, 12])[0]
    band_level = row[inside[1]]  # first voxels inside the body carry the band level (0.25 / normalisation)
    n_band = int((np.abs(row[inside[0]:inside[0] + 20] - band_level) < 1e-4).sum())
    assert abs(n_band * SP[0] - 8) < 2.5, n_band * SP[0]


def test_v2_tissue_is_spatially_structured_unlike_white_noise():
    """Statistical test (10 seeds, large volume): unlabelled tissue in v2 has positive correlation at a 5-voxel lag, v1's is white."""
    shape = (200, 200, 12)
    g = np.indices(shape)
    body = (((g[0] - 100) / 90.0) ** 2 + ((g[1] - 100) / 80.0) ** 2) <= 1
    lab = np.zeros(shape, np.int16)
    cfg = RenderConfig(**{**DET.__dict__, 'texture': True, 'tissue_regions': True})
    t = body & ndi.binary_erosion(body, structure=np.ones((3, 3, 1)), iterations=15)  # in-plane only (12 slices)
    assert t.sum() > 10000

    def lag_corr(img, lag=5):
        both = t[:-lag] & t[lag:]
        return np.corrcoef(img[:-lag][both], img[lag:][both])[0, 1]
    v2 = np.mean([lag_corr(render(lab, body, SP, rng(s), mode='v2', bank=bank(), cfg=cfg)) for s in range(10)])
    v1 = np.mean([lag_corr(render(lab, body, SP, rng(s), mode='calibrated_v1', cfg=DET)) for s in range(10)])
    assert v2 > 0.10 and abs(v1) < 0.05, (v2, v1)


def test_v21_contract_geometry_reproducible_inputs_unchanged():
    lab, body = volume()
    h = hashlib.md5(lab.tobytes()).hexdigest()
    a = render(lab, body, SP, rng(11), mode='v2_1', bank=bank())
    b = render(lab, body, SP, rng(11), mode='v2_1', bank=bank())
    c = render(lab, body, SP, rng(12), mode='v2_1', bank=bank())
    assert a.shape == lab.shape and a.dtype == np.float32 and np.isfinite(a).all() and a.min() >= 0
    assert a.tobytes() == b.tobytes() and np.abs(a - c).mean() > 1e-3
    assert hashlib.md5(lab.tobytes()).hexdigest() == h


def test_v21_kidney_cortex_band_is_brighter_than_core_and_rim_is_left_to_blur():
    g = np.indices(SHAPE)
    body = np.ones(SHAPE, bool)
    lab = np.zeros(SHAPE, np.int16)
    lab[((g[0] - 36) ** 2 + (g[1] - 36) ** 2) <= 14 ** 2] = C_KL  # a large 'kidney' (radius ~15 mm) so a core exists
    img = render(lab, body, SP, rng(13), mode='v2_1', bank=bank(), cfg=DET)
    d = ndi.distance_transform_edt(lab == C_KL, sampling=(SP[0], SP[1], 1e4))
    cortex = (lab == C_KL) & (d > 1.5) & (d <= 5.5)
    core = (lab == C_KL) & (d > 5.5)
    ratio = img[cortex].mean() / img[core].mean()
    assert 1.05 < ratio < 1.11, ratio  # fallback cortex/core ratio is 1.08
    rim = (lab == C_KL) & (d <= 1.5)
    assert abs(img[rim].mean() / img[cortex].mean() - 1.0) < 0.15  # no extra rim darkening/brightening is painted (partial volume is the blur's job)


def test_v21_organ_correction_is_applied_to_means():
    lab, body = volume()
    b = bank(panc=0.6, liver=0.4, spleen=0.7)
    b.organ_correction = {'liver': 1.2}
    img = render(lab, body, SP, rng(14), mode='v2_1', bank=b, cfg=DET)
    er = lambda c: ndi.binary_erosion(lab == c, structure=np.ones((3, 3, 1)))
    # texture is smooth-noise multiplicative (mean ~1): means follow the corrected prior within a few percent
    assert abs(img[er(C_LIVER)].mean() / img[er(C_SPLEEN)].mean() - 1.2 * 0.4 / 0.7) < 0.05
