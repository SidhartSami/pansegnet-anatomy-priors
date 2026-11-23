"""CPU tests of the arm-C augmentations (no GPU, no training)."""
import sys

import numpy as np

sys.path.insert(0, '/raid2/sidhart/pansegnet/PANSegNet/src')
from nnunet.training.network_training import nnTransUNetTrainerV2_DomRand as D  # noqa: E402


def batch(seed=0):
    r = np.random.RandomState(seed)
    data = r.normal(0, 1, (2, 1, 16, 48, 48)).astype(np.float32)
    data[:, :, :, :10] = 0.0
    return data


def test_probability_zero_is_identity():
    d0 = batch()
    for T in (D.RandomMonotoneIntensityRemap(0.0), D.RandomBiasField(0.0), D.ThroughPlaneBlur(0.0), D.RandomConvolution(0.0)):
        out = T(data=d0.copy(), seg=np.zeros((2, 1, 16, 48, 48)))['data']
        assert np.array_equal(out, d0), type(T).__name__


def test_transforms_change_data_keep_finite_shape_dtype_and_never_touch_labels():
    np.random.seed(1)
    seg = (np.random.rand(2, 1, 16, 48, 48) > 0.9).astype(np.int8)
    for T in (D.RandomMonotoneIntensityRemap(1.0), D.RandomBiasField(1.0), D.ThroughPlaneBlur(1.0), D.RandomConvolution(1.0)):
        d0 = batch()
        out = T(data=d0.copy(), seg=seg.copy())
        assert np.isfinite(out['data']).all() and out['data'].shape == d0.shape and out['data'].dtype == d0.dtype
        assert not np.array_equal(out['data'], d0), type(T).__name__
        assert np.array_equal(out['seg'], seg)


def test_monotone_remap_preserves_intensity_order_and_scale():
    np.random.seed(2)
    d0 = batch()
    out = D.RandomMonotoneIntensityRemap(1.0)(data=d0.copy())['data']
    x, y = d0[0, 0].ravel(), out[0, 0].ravel()
    o = np.argsort(x, kind='stable')
    assert np.all(np.diff(y[o]) >= -1e-5)  # monotone mapping up to the final affine re-standardisation
    assert abs(y.mean() - x.mean()) < 1e-3 and abs(y.std() - x.std()) < 1e-3


def test_bias_field_is_smooth_and_blur_reduces_z_variation():
    np.random.seed(3)
    d0 = np.ones((1, 1, 16, 48, 48), np.float32) * 2.0
    out = D.RandomBiasField(1.0)(data=d0.copy())['data'][0, 0]
    assert out.std() > 0 and np.abs(np.diff(out, axis=2)).max() < 0.3 * (out.max() - out.min())  # smooth: no voxel-to-voxel jump larger than 30% of the field's range
    d1 = batch()
    z0 = np.abs(np.diff(d1[0, 0], axis=0)).mean()
    z1 = np.abs(np.diff(D.ThroughPlaneBlur(1.0)(data=d1.copy())['data'][0, 0], axis=0)).mean()
    assert z1 < z0


def test_patched_augmentation_builds_and_baseline_source_is_unchanged_otherwise():
    fn = D._build_patched_moreDA()
    assert callable(fn)
    import inspect
    base = inspect.getsource(D.moreDA.get_moreDA_augmentation)
    assert base.count('GaussianNoiseTransform(p_per_sample=0.1)') == 1
    assert len(D.extra_transforms()) == 4
