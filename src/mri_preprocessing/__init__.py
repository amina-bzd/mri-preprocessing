"""MRI preprocessing: N4 bias correction, resampling and intensity normalisation, with QC figures."""

__version__ = "0.1.0"

from .pipeline import Config, Result, preprocess, preprocess_file  # noqa: E402
from .qc import qc_figure  # noqa: E402
from .steps import (  # noqa: E402
    foreground_mask,
    histogram_match,
    minmax,
    n4_bias_correction,
    resample,
    zscore,
)

__all__ = [
    "Config",
    "Result",
    "foreground_mask",
    "histogram_match",
    "minmax",
    "n4_bias_correction",
    "preprocess",
    "preprocess_file",
    "qc_figure",
    "resample",
    "zscore",
]
