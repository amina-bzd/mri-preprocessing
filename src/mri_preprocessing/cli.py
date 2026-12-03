"""Command line: ``mri-prep run INPUT... -o OUT``."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from . import __version__
from .pipeline import NORMALIZATIONS, Config, list_images, preprocess_file

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="MRI preprocessing: N4 bias correction, resampling and intensity normalisation, with QC figures.",
)


def _version(value: bool) -> None:
    if value:
        typer.echo(f"mri-preprocessing {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool, typer.Option("--version", callback=_version, is_eager=True, help="Show the version.")
    ] = False,
) -> None:
    """MRI preprocessing."""


@app.command()
def run(
    inputs: Annotated[list[Path], typer.Argument(help="Image files (NIfTI, MHA, NRRD) or folders of them.")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Output folder.")],
    spacing: Annotated[tuple[float, float, float], typer.Option(help="Target voxel size in mm (x y z).")] = (
        1.0,
        1.0,
        1.0,
    ),
    keep_grid: Annotated[bool, typer.Option(help="Skip resampling.")] = False,
    n4: Annotated[bool, typer.Option(help="Run N4 bias field correction.")] = True,
    normalize: Annotated[str, typer.Option(help=f"One of: {', '.join(NORMALIZATIONS)}.")] = "zscore",
    reference: Annotated[Path | None, typer.Option(help="Reference image for --normalize histogram.")] = None,
    mask: Annotated[
        Path | None, typer.Option(help="Brain mask on the input grid (single input only).")
    ] = None,
    interpolator: Annotated[str, typer.Option(help="linear, bspline or nearest.")] = "linear",
    qc: Annotated[bool, typer.Option(help="Write a QC figure per image.")] = True,
    save_bias_field: Annotated[bool, typer.Option(help="Also write the estimated bias field.")] = False,
) -> None:
    """Preprocess every image and write *_preproc.nii.gz, a mask, a QC figure and a JSON record."""
    files: list[Path] = []
    for p in inputs:
        files.extend(list_images(p) if p.is_dir() else [p])
    if not files:
        typer.secho("No images found.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    if mask and len(files) > 1:
        typer.secho("--mask works with a single input image.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    try:
        cfg = Config(
            n4=n4,
            spacing=None if keep_grid else spacing,
            interpolator=interpolator,
            normalize=normalize,
            reference=str(reference) if reference else None,
        )
    except ValueError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc

    failed = 0
    for i, f in enumerate(files, 1):
        try:
            outputs = preprocess_file(f, out, cfg, mask, qc, save_bias_field)
            typer.echo(f"[{i}/{len(files)}] {f.name} -> {Path(outputs['image']).name}")
        except Exception as exc:  # noqa: BLE001 - keep going with the other images
            failed += 1
            typer.secho(f"[{i}/{len(files)}] {f.name} failed: {exc}", fg=typer.colors.RED)
    if failed:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
