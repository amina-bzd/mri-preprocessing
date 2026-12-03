"""The individual preprocessing steps. Each takes and returns SimpleITK images."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import SimpleITK as sitk

INTERPOLATORS = {
    "linear": sitk.sitkLinear,
    "bspline": sitk.sitkBSpline,
    "nearest": sitk.sitkNearestNeighbor,
}


def as_float(image: sitk.Image) -> sitk.Image:
    return sitk.Cast(image, sitk.sitkFloat32)


def foreground_mask(image: sitk.Image) -> sitk.Image:
    """Head/brain mask: Otsu threshold, largest connected component, holes filled."""
    otsu = sitk.OtsuThreshold(as_float(image), 0, 1, 200)
    components = sitk.ConnectedComponent(otsu)
    largest = sitk.RelabelComponent(components, sortByObjectSize=True) == 1
    filled = sitk.BinaryFillhole(largest)
    return sitk.Cast(filled, sitk.sitkUInt8)


def n4_bias_correction(
    image: sitk.Image,
    mask: sitk.Image | None = None,
    shrink_factor: int = 4,
    iterations: Sequence[int] = (50, 50, 50, 50),
) -> tuple[sitk.Image, sitk.Image]:
    """N4 bias field correction. Returns (corrected image, estimated bias field).

    The field is estimated on a down-sampled copy for speed, then applied at full
    resolution, which is the standard way to run N4 on whole-head scans.
    """
    image = as_float(image)
    mask = foreground_mask(image) if mask is None else sitk.Cast(mask > 0, sitk.sitkUInt8)
    small, small_mask = image, mask
    if shrink_factor > 1:
        factors = [shrink_factor] * image.GetDimension()
        small = sitk.Shrink(image, factors)
        small_mask = sitk.Shrink(mask, factors)
    n4 = sitk.N4BiasFieldCorrectionImageFilter()
    n4.SetMaximumNumberOfIterations([int(i) for i in iterations])
    n4.Execute(small, small_mask)
    log_field = n4.GetLogBiasFieldAsImage(image)
    field = sitk.Exp(log_field)
    corrected = image / field
    return as_float(corrected), as_float(field)


def resample(
    image: sitk.Image,
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
    interpolator: str = "linear",
    default_value: float = 0.0,
) -> sitk.Image:
    """Resample to a new voxel size (mm), keeping origin, direction and physical extent."""
    if interpolator not in INTERPOLATORS:
        raise ValueError(f"interpolator must be one of {list(INTERPOLATORS)}")
    spacing = tuple(float(s) for s in spacing)
    if len(spacing) != image.GetDimension() or min(spacing) <= 0:
        raise ValueError(f"spacing needs {image.GetDimension()} positive values, got {spacing}")
    old_spacing, old_size = image.GetSpacing(), image.GetSize()
    new_size = [max(1, int(round(n * o / s))) for n, o, s in zip(old_size, old_spacing, spacing, strict=True)]
    return sitk.Resample(
        image,
        new_size,
        sitk.Transform(),
        INTERPOLATORS[interpolator],
        image.GetOrigin(),
        spacing,
        image.GetDirection(),
        default_value,
        image.GetPixelID(),
    )


def _masked_values(image: sitk.Image, mask: sitk.Image | None) -> np.ndarray:
    # A copy, not a view: callers often pass temporary images that are freed right after.
    arr = sitk.GetArrayFromImage(image)
    if mask is None:
        return arr.ravel()
    m = sitk.GetArrayFromImage(mask) > 0
    if m.shape != arr.shape:
        raise ValueError("mask and image must be on the same grid")
    return arr[m]


def zscore(image: sitk.Image, mask: sitk.Image | None = None) -> sitk.Image:
    """Subtract the mean and divide by the standard deviation measured inside ``mask``."""
    values = _masked_values(as_float(image), mask)
    std = float(values.std())
    if std == 0:
        raise ValueError("cannot z-score an image with constant intensity inside the mask")
    return as_float((as_float(image) - float(values.mean())) / std)


def minmax(
    image: sitk.Image, mask: sitk.Image | None = None, percentiles: tuple[float, float] = (0.5, 99.5)
) -> sitk.Image:
    """Clip to robust percentiles (measured inside ``mask``) and rescale to [0, 1]."""
    values = _masked_values(as_float(image), mask)
    lo, hi = np.percentile(values, percentiles)
    if hi <= lo:
        raise ValueError("percentile range is empty")
    clipped = sitk.Clamp(as_float(image), sitk.sitkFloat32, float(lo), float(hi))
    scaled = (clipped - float(lo)) / float(hi - lo)
    return sitk.Clamp(as_float(scaled), sitk.sitkFloat32, 0.0, 1.0)  # remove float rounding past 1.0


def histogram_match(
    image: sitk.Image, reference: sitk.Image, levels: int = 1024, match_points: int = 7
) -> sitk.Image:
    """Match the intensity histogram of ``image`` to ``reference`` (background excluded)."""
    matcher = sitk.HistogramMatchingImageFilter()
    matcher.SetNumberOfHistogramLevels(levels)
    matcher.SetNumberOfMatchPoints(match_points)
    matcher.ThresholdAtMeanIntensityOn()
    return as_float(matcher.Execute(as_float(image), as_float(reference)))
