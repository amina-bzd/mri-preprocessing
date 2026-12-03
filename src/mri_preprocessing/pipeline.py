"""The full pipeline: N4 → resampling → intensity normalisation, for one image or a folder."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from . import __version__
from . import steps as s
from .qc import qc_figure

NORMALIZATIONS = ("zscore", "minmax", "histogram", "none")
EXTENSIONS = (".nii.gz", ".nii", ".mha", ".mhd", ".nrrd")


@dataclass
class Config:
    n4: bool = True
    n4_shrink_factor: int = 4
    spacing: tuple[float, float, float] | None = (1.0, 1.0, 1.0)  # None = keep the original grid
    interpolator: str = "linear"
    normalize: str = "zscore"
    reference: str | None = None  # image path, needed for normalize="histogram"

    def __post_init__(self) -> None:
        if self.normalize not in NORMALIZATIONS:
            raise ValueError(f"normalize must be one of {NORMALIZATIONS}")
        if self.normalize == "histogram" and not self.reference:
            raise ValueError("histogram normalisation needs a reference image")
        if self.interpolator not in s.INTERPOLATORS:
            raise ValueError(f"interpolator must be one of {list(s.INTERPOLATORS)}")


@dataclass
class Result:
    image: sitk.Image
    mask: sitk.Image
    bias_field: sitk.Image | None = None  # on the input grid, so it can be applied to the original
    stages: dict[str, sitk.Image] = field(default_factory=dict)
    stage_masks: dict[str, sitk.Image] = field(default_factory=dict)


def _same_grid(a: sitk.Image, b: sitk.Image, tol: float = 1e-3) -> bool:
    return (
        a.GetSize() == b.GetSize()
        and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=tol)
        and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=tol)
        and np.allclose(a.GetDirection(), b.GetDirection(), atol=tol)
    )


def preprocess(image: sitk.Image, config: Config | None = None, mask: sitk.Image | None = None) -> Result:
    """Run the pipeline on one image. ``mask`` (optional) must be on the image's grid."""
    cfg = config or Config()
    image = s.as_float(image)
    if mask is None:
        mask = s.foreground_mask(image)
    elif not _same_grid(mask, image):
        raise ValueError("mask and image must be on the same grid (size, spacing, origin, direction)")
    mask = sitk.Cast(mask > 0, sitk.sitkUInt8)

    stages, stage_masks = {"original": image}, {"original": mask}
    field_img = None
    if cfg.n4:
        image, field_img = s.n4_bias_correction(image, mask, shrink_factor=cfg.n4_shrink_factor)
        stages["N4 corrected"], stage_masks["N4 corrected"] = image, mask
    if cfg.spacing is not None:
        image = s.resample(image, cfg.spacing, cfg.interpolator)
        mask = s.resample(mask, cfg.spacing, "nearest")
    if cfg.normalize == "zscore":
        image = s.zscore(image, mask)
    elif cfg.normalize == "minmax":
        image = s.minmax(image, mask)
    elif cfg.normalize == "histogram":
        image = s.histogram_match(image, sitk.ReadImage(str(cfg.reference), sitk.sitkFloat32))
    stages["final"], stage_masks["final"] = image, mask
    return Result(image=image, mask=mask, bias_field=field_img, stages=stages, stage_masks=stage_masks)


def stem(path: str | Path) -> str:
    name = Path(path).name
    for ext in EXTENSIONS:
        if name.lower().endswith(ext):
            return name[: -len(ext)]
    return Path(name).stem


def preprocess_file(
    path: str | Path,
    out_dir: str | Path,
    config: Config | None = None,
    mask_path: str | Path | None = None,
    qc: bool = True,
    save_bias_field: bool = False,
) -> dict[str, str]:
    """Preprocess one file and write the image, mask, QC figure and a JSON record.

    The estimated bias field (input grid) is written too when ``save_bias_field`` is set.
    """
    cfg = config or Config()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = stem(path)
    image = sitk.ReadImage(str(path), sitk.sitkFloat32)
    mask = sitk.ReadImage(str(mask_path)) if mask_path else None
    res = preprocess(image, cfg, mask)

    outputs = {"image": out_dir / f"{name}_preproc.nii.gz", "mask": out_dir / f"{name}_mask.nii.gz"}
    sitk.WriteImage(res.image, str(outputs["image"]))
    sitk.WriteImage(res.mask, str(outputs["mask"]))
    if save_bias_field and res.bias_field is not None:
        outputs["bias_field"] = out_dir / f"{name}_biasfield.nii.gz"
        sitk.WriteImage(res.bias_field, str(outputs["bias_field"]))
    if qc:
        outputs["qc"] = out_dir / f"{name}_qc.png"
        qc_figure(res.stages, res.stage_masks, outputs["qc"])

    record = {
        "input": str(path),
        "mask_input": str(mask_path) if mask_path else None,
        "tool": f"mri-preprocessing {__version__}",
        "config": asdict(cfg),
        "input_spacing_mm": list(image.GetSpacing()),
        "output_spacing_mm": list(res.image.GetSpacing()),
        "output_size": list(res.image.GetSize()),
        "outputs": {k: str(v) for k, v in outputs.items()},
    }
    outputs["record"] = out_dir / f"{name}_preproc.json"
    outputs["record"].write_text(json.dumps(record, indent=2))
    return {k: str(v) for k, v in outputs.items()}


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    return sorted(p for p in folder.iterdir() if p.is_file() and p.name.lower().endswith(EXTENSIONS))
