"""Render the four TikZ diagrams from THESIS/figures/ to 300-dpi PNGs for the deck.

Reuses tikz_preview.tex (this directory), a standalone wrapper that mirrors
THESIS/settings.tex's package order and TUM colour macros without touching THESIS/
itself, following the same approach as DOCS/plots_tkiz/fc_pipeline_diagram/preview.tex.

Requires the project .venv active (tectonic 0.15.0) and pdftoppm (system package,
already present). Fails loudly if either tool is missing or a render errors, rather than
silently skipping a figure.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
BUILD = HERE / "_tikz_build"

FIGURES = [
    "fig_graph_construction_pipeline",
    "fig_spatial_vs_temporal_schematic",
    "fig_tfgn_architecture",
    "fig_ablation_sequence",
]

DRIVER_TEMPLATE = "\\def\\FIGNAME{{{name}}}\n\\input{{tikz_preview.tex}}\n"


def _require(tool: str) -> None:
    if shutil.which(tool) is None:
        raise RuntimeError(
            f"'{tool}' not found on PATH. Activate the project .venv "
            "(source .venv/bin/activate) for tectonic, and ensure pdftoppm "
            "(poppler-utils) is installed."
        )


def render_figure(name: str) -> Path:
    driver = HERE / f"_driver_{name}.tex"
    driver.write_text(DRIVER_TEMPLATE.format(name=name), encoding="utf-8")
    try:
        result = subprocess.run(
            ["tectonic", "-o", str(BUILD), str(driver)],
            cwd=HERE,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"tectonic failed rendering {name}:\n{result.stdout}\n{result.stderr}"
            )
        pdf_path = BUILD / f"_driver_{name}.pdf"
        if not pdf_path.exists():
            raise RuntimeError(f"Expected PDF not produced for {name}: {pdf_path}")

        png_prefix = BUILD / name
        result = subprocess.run(
            ["pdftoppm", "-r", "300", "-png", str(pdf_path), str(png_prefix)],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"pdftoppm failed rendering {name}:\n{result.stdout}\n{result.stderr}"
            )
        produced = sorted(BUILD.glob(f"{name}*.png"))
        if not produced:
            raise RuntimeError(f"pdftoppm produced no PNG for {name}")
        if len(produced) > 1:
            raise RuntimeError(
                f"Expected a single-page figure for {name}, got {len(produced)} pages: "
                f"{produced}"
            )
        dest = ASSETS / f"{name}.png"
        shutil.copy(produced[0], dest)
        return dest
    finally:
        driver.unlink(missing_ok=True)


def main() -> None:
    _require("tectonic")
    _require("pdftoppm")
    ASSETS.mkdir(parents=True, exist_ok=True)
    BUILD.mkdir(parents=True, exist_ok=True)
    for name in FIGURES:
        dest = render_figure(name)
        print(f"rendered {name} -> {dest}")


if __name__ == "__main__":
    main()
