# mri-preprocessing

[![CI](https://github.com/amina-bzd/mri-preprocessing/actions/workflows/ci.yml/badge.svg)](https://github.com/amina-bzd/mri-preprocessing/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Standard MRI preprocessing in one command: **N4 bias field correction, resampling to isotropic voxels, and intensity normalisation**, with a QC figure and a JSON record for every scan.

![A simulated poor scan before and after N4 bias correction and resampling, with the bias field and intensity histograms](docs/demo.png)

*A poor acquisition simulated from the MNI152 template: 4 mm slices, a strong bias field and noise. N4 brings the white-matter coefficient of variation from 0.15 down to 0.03, and the grey- and white-matter peaks separate again. Reproduce with `pip install -e ".[demo]"` then `python examples/demo.py`.*

## Pipeline

| Step | What it does | Default |
|---|---|---|
| Mask | Otsu threshold, largest connected component, holes filled; or pass your own brain mask | automatic |
| 1. N4 bias correction | SimpleITK N4, estimated on a 4× down-sampled copy for speed, applied at full resolution | on |
| 2. Resampling | To the voxel size you choose; origin, direction and physical extent are kept. Linear or B-spline for images, nearest neighbour for masks | 1 × 1 × 1 mm |
| 3. Normalisation | `zscore` inside the mask, `minmax` with 0.5–99.5 percentile clipping, or `histogram` matching to a reference scan | `zscore` |

## Install

```bash
pip install git+https://github.com/amina-bzd/mri-preprocessing.git
```

## Command line

```bash
# One scan or a whole folder (NIfTI, MHA, NRRD)
mri-prep run data/raw/ -o data/preprocessed/

# Your own voxel size, min-max scaling, and your brain mask
mri-prep run sub-01_T1w.nii.gz -o out/ --spacing 1 1 1 --normalize minmax --mask sub-01_brainmask.nii.gz

# Match intensities to a reference scan, skip N4
mri-prep run data/raw/ -o out/ --normalize histogram --reference ref_T1w.nii.gz --no-n4
```

For each input `sub-01_T1w.nii.gz` you get:

| File | Content |
|---|---|
| `sub-01_T1w_preproc.nii.gz` | Preprocessed image |
| `sub-01_T1w_mask.nii.gz` | Mask on the output grid |
| `sub-01_T1w_qc.png` | QC figure: three planes and the histogram at each stage |
| `sub-01_T1w_preproc.json` | Settings, input and output voxel sizes, tool version |
| `sub-01_T1w_biasfield.nii.gz` | Estimated bias field, with `--save-bias-field` |

Example QC figure, produced by the command above on the simulated scan:

![QC figure: axial, coronal and sagittal slices plus histograms for the original, N4-corrected and final images](docs/qc-example.png)

Run `mri-prep run --help` for every option.

## Python

```python
import SimpleITK as sitk
from mri_preprocessing import Config, preprocess, n4_bias_correction, resample, zscore

image = sitk.ReadImage("sub-01_T1w.nii.gz", sitk.sitkFloat32)
result = preprocess(image, Config(spacing=(1.0, 1.0, 1.0), normalize="zscore"))
sitk.WriteImage(result.image, "sub-01_T1w_preproc.nii.gz")

# Or call single steps
corrected, field = n4_bias_correction(image)
iso = resample(corrected, (1.0, 1.0, 1.0), "bspline")
```

## What it does not do

- **Skull stripping:** use a dedicated tool (for example HD-BET or SynthStrip) and pass its mask with `--mask`.
- **Registration** to a template or between sequences.
- **Histogram matching across different contrasts:** match T1 to T1, not T1 to FLAIR.

## Development

```bash
pip install -e ".[dev]"
pytest            # 16 tests on a synthetic phantom with a known bias field
ruff check . && ruff format --check .
```

The tests check, among other things, that N4 halves the coefficient of variation of a tissue with a known bias field and that the estimated field correlates above 0.9 with the true one.

```text
src/mri_preprocessing/
  steps.py      mask, N4, resampling, z-score, min-max, histogram matching
  pipeline.py   Config, preprocess(), preprocess_file() with outputs and JSON record
  qc.py         QC figure
  cli.py        the mri-prep command (Typer)
tests/          synthetic phantom and tests
examples/       script for the README figure
```

The README figures use the MNI152 ICBM 2009a template shipped with nilearn (© McConnell Brain Imaging Centre), only for the demo. No patient data is included.

## License

MIT © 2026 Amina Bouzid
