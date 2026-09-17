"""Shared style module for figures embedded in the final TUM presentation.

Single source of truth for the typography, colour palette, and slide-placeholder
sizing mandated by `.claude/rules/plots-presentation.md` /
`.agents/rules/plots-presentation.md`. Every notebook or script under
`DOCS/plots_final_presentation/` imports this module rather than redefining
rcParams or hex colours locally — see that rule for the full contract
(including Part 8 anti-occlusion, carried over unchanged from `plots.md`).

Palette and geometry are extracted directly from `template.potx`
(theme "Inhalt", `ppt/theme/theme4.xml`; layouts "Inhalt" / "zwei Inhalte" /
"große Bilder"). Do not hand-copy hex values elsewhere — import the names.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt

# --- TUM corporate palette (verbatim from template.potx theme "Inhalt") -----
TUM_BLUE = "#0065BD"  # lt2 — primary saturated accent, the default single-series colour
TUM_BLUE_DARK = "#005293"  # accent1
TUM_BLUE_DARKER = "#003359"  # dk2 — darkest, for emphasis markers (e.g. baseline points)
TUM_BLUE_LIGHT = "#64A0C8"  # accent2
TUM_BLUE_LIGHTER = "#98C6EA"  # accent3
TUM_ORANGE = "#E37222"  # accent5 — secondary series colour
TUM_GREEN = "#A2AD00"  # accent4 — tertiary series colour; never pair with orange/red
# as the sole distinguishing cue (both read as mid-saturation to red-green colour
# vision deficiency)
TUM_GREY = "#DAD7CB"  # accent6 — neutral fill
TUM_BLACK = "#000000"
TUM_WHITE = "#FFFFFF"

# Derived, desaturated neutrals for de-emphasised elements (reference lines, muted
# secondary trajectories, axis text). These are tonal variants of the palette above,
# not additional hues — they do not count against the <=3-hue budget in the rule.
TUM_MUTED_TEAL = "#7A8B99"
TUM_PALE_BLUE = "#EEF4FA"
TUM_AXIS_GREY = "#555555"
TUM_TEXT_GREY = "#333333"
TUM_THRESHOLD_GREY = "#A0AAB2"

# Default two/three-series cycle: blue/orange is the colourblind-safe pair; green
# only when a third categorical series is unavoidable.
TUM_CYCLE = [TUM_BLUE, TUM_ORANGE, TUM_GREEN, TUM_BLUE_LIGHT, TUM_BLUE_DARKER]

# --- Slide geometry (EMU -> inches, from template.potx content placeholders) -
SLIDE_SIZE_IN = (10.0, 5.625)  # full 16:9 slide
SLIDE: dict[str, tuple[float, float]] = {
    "full": (9.31, 3.39),  # layout "Inhalt" content placeholder
    "half": (4.57, 3.39),  # layout "zwei Inhalte" — either half
    "banner": (10.0, 3.29),  # layout "große Bilder" picture placeholder
}

# --- Minimum font sizes for projection (rule Part "Typography") -------------
# Kept close together (12-14 pt) rather than spread out: legible from the back of a
# room without axis/tick labels visually dominating over the in-figure annotations.
MIN_TICK_SIZE = 13
MIN_LABEL_SIZE = 14
MIN_ANNOTATION_SIZE = 12

# --- Anti-occlusion helpers (Part 8 of plots.md, carried over unchanged) ----
HALO = [pe.withStroke(linewidth=2.5, foreground="white")]
TEXT_BBOX = dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.9)


def apply_style() -> None:
    """Apply the shared rcParams for presentation figures.

    Arial typography, vector-safe font embedding, inward ticks, frameless
    legends, and the TUM colour cycle. Call once per notebook/script before
    creating any figure.
    """
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": MIN_ANNOTATION_SIZE,
            "axes.labelsize": MIN_LABEL_SIZE,
            "xtick.labelsize": MIN_TICK_SIZE,
            "ytick.labelsize": MIN_TICK_SIZE,
            "legend.fontsize": MIN_ANNOTATION_SIZE,
            "axes.linewidth": 1.2,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "legend.frameon": False,
            "axes.prop_cycle": plt.cycler(color=TUM_CYCLE),
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def slide_fig(kind: str = "full", **kwargs):
    """Create a figure sized to a named slide placeholder.

    `kind` is one of the keys in `SLIDE` ("full", "half", "banner"). Sizing to
    the placeholder up front means the figure is embedded without rescaling,
    so the font sizes set via `apply_style` read at their literal point size
    on the projected slide.
    """
    if kind not in SLIDE:
        raise ValueError(f"slide_fig: kind must be one of {sorted(SLIDE)}, got {kind!r}")
    width_in, height_in = SLIDE[kind]
    return plt.subplots(figsize=(width_in, height_in), **kwargs)


def save_slide_figure(fig, out_dir: Path, stem: str) -> None:
    """Export a presentation figure as PDF + SVG (vector) and PNG (300 dpi raster).

    `out_dir` is typically `DOCS/plots_final_presentation/`; `stem` is the
    basename shared across the three files and the source notebook.
    """
    out_dir = Path(out_dir)
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.svg")
    fig.savefig(out_dir / f"{stem}.png", facecolor="white", edgecolor="none", dpi=300)
