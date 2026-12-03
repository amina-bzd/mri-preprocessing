"""Make the README figure from the MNI152 template bundled with nilearn (no patient data).

We simulate a poor acquisition (4 mm slices, a strong bias field and noise), run the
pipeline, and show what each step fixes. Run from the repo root:  python examples/demo.py
"""

import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
from nilearn.datasets import load_mni152_template, load_mni152_wm_template

from mri_preprocessing import Config, preprocess, resample

OUT = Path(__file__).resolve().parents[1] / "docs" / "demo.png"
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"


def to_sitk(nifti_img) -> sitk.Image:
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "img.nii.gz"
        nifti_img.to_filename(path)
        return sitk.ReadImage(str(path), sitk.sitkFloat32)


def simulate_acquisition(t1: sitk.Image, seed: int = 0) -> tuple[sitk.Image, np.ndarray]:
    """4 mm slices, a smooth multiplicative bias field, and noise. Returns (image, true field)."""
    thick = resample(t1, (1.0, 1.0, 4.0), "linear")
    arr = sitk.GetArrayFromImage(thick)  # (z, y, x)
    z, y, x = np.meshgrid(*[np.linspace(-1, 1, n) for n in arr.shape], indexing="ij")
    field = ((1 + 0.45 * x) * (1 + 0.3 * z)).astype(np.float32)
    rng = np.random.default_rng(seed)
    noisy = arr * field + rng.normal(0, 0.015, arr.shape).astype(np.float32) * (arr > 0.05)
    img = sitk.GetImageFromArray(noisy.astype(np.float32))
    img.CopyInformation(thick)
    return img, field


def coronal(image: sitk.Image, frac: float = 0.45):
    arr = sitk.GetArrayFromImage(image)
    sx, _, sz = image.GetSpacing()
    return arr[:, int(arr.shape[1] * frac), :], sz / sx


def show(ax, sl, aspect, title, cmap="gray", vmin=None, vmax=None):
    if vmin is None:
        vmin, vmax = np.percentile(sl[sl != 0], [1, 99.5]) if np.any(sl != 0) else (0, 1)
    ax.imshow(sl, cmap=cmap, origin="lower", aspect=aspect, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.set_axis_off()


def main(out: Path = OUT) -> None:
    t1 = to_sitk(load_mni152_template(resolution=1))
    wm_prob = to_sitk(load_mni152_wm_template(resolution=1))
    image, true_field = simulate_acquisition(t1)
    wm = sitk.GetArrayFromImage(resample(wm_prob, (1.0, 1.0, 4.0), "linear")) > 0.9

    res = preprocess(image, Config(n4_shrink_factor=2))
    n4 = res.stages["N4 corrected"]
    before, after = sitk.GetArrayFromImage(image)[wm], sitk.GetArrayFromImage(n4)[wm]
    cv_before, cv_after = before.std() / before.mean(), after.std() / after.mean()

    fig, axes = plt.subplots(2, 3, figsize=(12, 8.2), gridspec_kw={"height_ratios": [1.15, 1]})
    sl, asp = coronal(image)
    show(axes[0, 0], sl, asp, "Input: 4 mm slices, bias field, noise")
    sl, asp = coronal(n4)
    show(axes[0, 1], sl, asp, "After N4: bias removed")
    sl, asp = coronal(res.image)
    show(axes[0, 2], sl, asp, "After resampling to 1 mm + z-score")

    field_img = sitk.GetImageFromArray(true_field)
    field_img.CopyInformation(image)
    sl, asp = coronal(field_img)
    show(axes[1, 0], sl * (coronal(image)[0] > 0.05), asp, "Bias field we added", cmap="magma", vmin=0.5,
         vmax=1.6)  # fmt: skip
    sl, asp = coronal(_field_on_input(res, image))
    show(axes[1, 1], sl * (coronal(image)[0] > 0.05), asp, "Bias field N4 estimated", cmap="magma",
         vmin=None, vmax=None)  # fmt: skip

    ax = axes[1, 2]
    brain_b = sitk.GetArrayFromImage(image)[sitk.GetArrayFromImage(res.stage_masks["original"]) > 0]
    brain_a = sitk.GetArrayFromImage(n4)[sitk.GetArrayFromImage(res.stage_masks["original"]) > 0]
    bins = np.linspace(0, 2.2, 120)
    ax.hist(brain_b / np.median(brain_b), bins=bins, histtype="step", lw=2, color=ORANGE, label="input")
    ax.hist(brain_a / np.median(brain_a), bins=bins, histtype="step", lw=2, color=BLUE, label="after N4")
    ax.set_title(f"White-matter CV {cv_before:.2f} → {cv_after:.2f}", color=INK, fontsize=10, loc="left")
    ax.set_xlabel("brain intensity / median", color=MUTED)
    ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)

    fig.suptitle("mri-preprocessing on a simulated poor scan (MNI152 template)", color=INK, fontsize=12,
                 x=0.01, ha="left")  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=3.0)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, facecolor="white")
    print(f"Saved {out}  (WM coefficient of variation {cv_before:.3f} -> {cv_after:.3f})")


def _field_on_input(res, image) -> sitk.Image:
    """The estimated field on the input grid (the pipeline stores it on the output grid)."""
    field = sitk.Resample(res.bias_field, image, sitk.Transform(), sitk.sitkLinear, 1.0)
    return field


if __name__ == "__main__":
    main()
