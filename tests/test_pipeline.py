import json

import numpy as np
import pytest
import SimpleITK as sitk
from typer.testing import CliRunner

from mri_preprocessing import Config, preprocess, preprocess_file
from mri_preprocessing.cli import app

from .helpers import phantom

FAST = dict(n4_shrink_factor=2)


def test_preprocess_runs_all_stages():
    image, _, _ = phantom(spacing=(1.2, 1.2, 2.0))
    res = preprocess(image, Config(**FAST))
    assert list(res.stages) == ["original", "N4 corrected", "final"]
    assert res.image.GetSpacing() == (1.0, 1.0, 1.0)
    assert res.mask.GetSize() == res.image.GetSize()
    vals = sitk.GetArrayFromImage(res.image)[sitk.GetArrayFromImage(res.mask) > 0]
    assert abs(vals.mean()) < 1e-3


def test_options_can_switch_steps_off():
    image, _, _ = phantom()
    res = preprocess(image, Config(n4=False, spacing=None, normalize="none"))
    assert list(res.stages) == ["original", "final"]
    assert np.allclose(sitk.GetArrayFromImage(res.image), sitk.GetArrayFromImage(image))


def test_mask_must_share_the_grid():
    image, _, _ = phantom()
    other = sitk.Image([5, 5, 5], sitk.sitkUInt8)
    with pytest.raises(ValueError, match="same grid"):
        preprocess(image, Config(**FAST), mask=other)


def test_bad_config():
    with pytest.raises(ValueError):
        Config(normalize="magic")
    with pytest.raises(ValueError):
        Config(normalize="histogram")


def test_preprocess_file_writes_everything(tmp_path):
    image, _, _ = phantom(spacing=(1.0, 1.0, 2.0))
    path = tmp_path / "sub-01_T1w.nii.gz"
    sitk.WriteImage(image, str(path))
    outputs = preprocess_file(path, tmp_path / "out", Config(**FAST), save_bias_field=True)
    for key in ("image", "mask", "bias_field", "qc", "record"):
        assert (tmp_path / "out" / outputs[key].split("/")[-1]).exists(), key
    assert outputs["image"].endswith("sub-01_T1w_preproc.nii.gz")
    record = json.loads((tmp_path / "out" / "sub-01_T1w_preproc.json").read_text())
    assert record["output_spacing_mm"] == [1.0, 1.0, 1.0]
    assert record["config"]["normalize"] == "zscore"
    no_field = preprocess_file(path, tmp_path / "out2", Config(**FAST), qc=False)
    assert "bias_field" not in no_field and "qc" not in no_field


def test_cli_on_a_folder(tmp_path):
    src = tmp_path / "raw"
    src.mkdir()
    for i in range(2):
        image, _, _ = phantom(seed=i)
        sitk.WriteImage(image, str(src / f"sub-0{i}.nii.gz"))
    (src / "notes.txt").write_text("ignored")
    result = CliRunner().invoke(app, ["run", str(src), "-o", str(tmp_path / "out"), "--no-qc", "--no-n4"])
    assert result.exit_code == 0, result.output
    assert "[2/2]" in result.output
    assert len(list((tmp_path / "out").glob("*_preproc.nii.gz"))) == 2


def test_cli_rejects_bad_options(tmp_path):
    image, _, _ = phantom()
    path = tmp_path / "a.nii.gz"
    sitk.WriteImage(image, str(path))
    runner = CliRunner()
    assert (
        runner.invoke(app, ["run", str(path), "-o", str(tmp_path / "o"), "--normalize", "magic"]).exit_code
        == 2
    )
    assert runner.invoke(app, ["run", str(tmp_path / "empty"), "-o", str(tmp_path / "o")]).exit_code != 0
    assert "mri-preprocessing" in runner.invoke(app, ["--version"]).output
