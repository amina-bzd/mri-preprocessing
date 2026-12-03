"""A small synthetic head: two tissue classes, noise and a smooth multiplicative bias field."""

from __future__ import annotations

import numpy as np
import SimpleITK as sitk


def ellipsoid(shape, centre, radii):
    grid = np.ogrid[tuple(slice(0, n) for n in shape)]
    return sum(((g - c) / r) ** 2 for g, c, r in zip(grid, centre, radii, strict=True)) <= 1.0


def phantom(shape=(40, 48, 44), spacing=(1.0, 1.0, 1.0), bias=0.35, seed=0):
    """Return (biased image, inner-tissue mask array, bias field array).

    ``shape`` is (z, y, x) like the arrays; ``spacing`` is (x, y, z) like SimpleITK.
    """
    rng = np.random.default_rng(seed)
    c = [n / 2 for n in shape]
    outer = ellipsoid(shape, c, [n * 0.42 for n in shape])
    inner = ellipsoid(shape, c, [n * 0.25 for n in shape])
    clean = np.zeros(shape, np.float32)
    clean[outer] = 60.0
    clean[inner] = 100.0
    z, y, x = np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")
    field = (1 + bias * x) * (1 + 0.5 * bias * y)  # smooth, about 0.5 to 1.6
    noisy = clean * field + rng.normal(0, 1.5, shape).astype(np.float32) * outer
    image = sitk.GetImageFromArray(noisy.astype(np.float32))
    image.SetSpacing(spacing)  # SimpleITK order: x, y, z
    image.SetOrigin((-20.0, -24.0, -22.0))
    return image, inner, field


def cv(values: np.ndarray) -> float:
    return float(values.std() / values.mean())
