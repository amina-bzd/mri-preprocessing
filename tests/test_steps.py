import numpy as np
import pytest
import SimpleITK as sitk

from mri_preprocessing import (
    foreground_mask,
    histogram_match,
    minmax,
    n4_bias_correction,
    resample,
    zscore,
)

from .helpers import cv, phantom


def test_n4_removes_most_of_the_bias():
    image, inner, true_field = phantom()
    before = sitk.GetArrayFromImage(image)[inner]
    corrected, field = n4_bias_correction(image, shrink_factor=2)
    after = sitk.GetArrayFromImage(corrected)[inner]
    assert cv(after) < 0.5 * cv(before)  # inner tissue becomes much more uniform
    est = sitk.GetArrayFromImage(field)[inner]
    corr = np.corrcoef(est, true_field[inner])[0, 1]
    assert corr > 0.9  # the estimated field follows the one we added


def test_foreground_mask_covers_the_head():
    image, inner, _ = phantom()
    mask = sitk.GetArrayFromImage(foreground_mask(image)).astype(bool)
    assert mask[inner].all()
    assert not mask[0, 0, 0]


def test_resample_keeps_physical_extent_and_geometry():
    image, _, _ = phantom(spacing=(1.0, 1.0, 3.0))
    out = resample(image, (1.0, 1.0, 1.0))
    assert out.GetSpacing() == (1.0, 1.0, 1.0)
    assert out.GetSize()[2] == 3 * image.GetSize()[2]
    assert out.GetOrigin() == image.GetOrigin()
    assert out.GetDirection() == image.GetDirection()


def test_resampling_a_label_map_keeps_labels():
    labels = sitk.GetImageFromArray(np.random.default_rng(0).integers(0, 4, (10, 12, 14)).astype(np.uint8))
    labels.SetSpacing((1.0, 1.0, 2.5))
    out = resample(labels, (1.0, 1.0, 1.0), "nearest")
    assert set(np.unique(sitk.GetArrayFromImage(out))) <= {0, 1, 2, 3}


def test_resample_rejects_bad_input():
    image, _, _ = phantom()
    with pytest.raises(ValueError):
        resample(image, (1.0, 1.0))
    with pytest.raises(ValueError):
        resample(image, (1.0, 1.0, 1.0), "cubic")


def test_zscore_inside_mask():
    image, _, _ = phantom()
    mask = foreground_mask(image)
    out = sitk.GetArrayFromImage(zscore(image, mask))[sitk.GetArrayFromImage(mask) > 0]
    assert abs(out.mean()) < 1e-4
    assert out.std() == pytest.approx(1.0, abs=1e-3)


def test_minmax_range():
    image, _, _ = phantom()
    out = sitk.GetArrayFromImage(minmax(image, foreground_mask(image)))
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_histogram_matching_moves_towards_reference():
    image, inner, _ = phantom(seed=1)
    reference = sitk.GetImageFromArray(sitk.GetArrayFromImage(image) * 2.0 + 50.0)
    reference.CopyInformation(image)
    matched = histogram_match(image, reference)
    ref_med = np.median(sitk.GetArrayFromImage(reference)[inner])
    before = abs(np.median(sitk.GetArrayFromImage(image)[inner]) - ref_med)
    after = abs(np.median(sitk.GetArrayFromImage(matched)[inner]) - ref_med)
    assert after < 0.2 * before


def test_zscore_rejects_constant_image():
    flat = sitk.GetImageFromArray(np.ones((5, 5, 5), np.float32))
    with pytest.raises(ValueError):
        zscore(flat)
