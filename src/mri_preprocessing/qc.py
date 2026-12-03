"""Quality-control figure: the scan at each stage, in three planes, with its histogram."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import SimpleITK as sitk  # noqa: E402


def _views(image: sitk.Image):
    """Middle axial, coronal and sagittal slices with their pixel aspect ratios."""
    arr = sitk.GetArrayFromImage(image)  # (z, y, x)
    sx, sy, sz = image.GetSpacing()
    z, y, x = (n // 2 for n in arr.shape)
    return [
        ("axial", arr[z, :, :], sy / sx),
        ("coronal", arr[:, y, :], sz / sx),
        ("sagittal", arr[:, :, x], sz / sy),
    ]


def qc_figure(stages: dict[str, sitk.Image], masks: dict[str, sitk.Image] | None = None, out=None):
    """One row per stage: three planes plus the intensity histogram inside the mask."""
    masks = masks or {}
    fig, axes = plt.subplots(len(stages), 4, figsize=(13, 3.2 * len(stages)), squeeze=False)
    for row, (name, image) in enumerate(stages.items()):
        arr = sitk.GetArrayViewFromImage(image)
        mask = masks.get(name)
        values = arr[sitk.GetArrayViewFromImage(mask) > 0] if mask is not None else arr[arr != 0]
        lo, hi = np.percentile(values, [1, 99]) if values.size else (float(arr.min()), float(arr.max()))
        for col, (plane, sl, aspect) in enumerate(_views(image)):
            ax = axes[row, col]
            ax.imshow(
                sl, cmap="gray", vmin=lo, vmax=hi, origin="lower", aspect=aspect, interpolation="nearest"
            )
            ax.set_axis_off()
            if row == 0:
                ax.set_title(plane, fontsize=10)
        axes[row, 0].text(-0.08, 0.5, name, transform=axes[row, 0].transAxes, rotation=90,
                          ha="right", va="center", fontsize=10)  # fmt: skip
        hist_ax = axes[row, 3]
        hist_ax.hist(values, bins=120, color="#257de0", histtype="stepfilled", alpha=0.85)
        hist_ax.set_yticks([])
        hist_ax.spines[["top", "right", "left"]].set_visible(False)
        sp = " × ".join(f"{s:.2g}" for s in image.GetSpacing())
        hist_ax.set_title(f"intensities · voxel {sp} mm", fontsize=9)
    fig.tight_layout()
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=110, facecolor="white")
        plt.close(fig)
    return fig
