"""Builds the standalone PowerPoint presentation for Graph Construction & k-NN Topology.

Generated files:
- DOCS/plots_final_presentation/graph_construction/graph_construction.pptx
- DOCS/plots_final_presentation/graph_construction.pptx (mirrored to parent)

Contains 2 presentation slides:
- Slide 1: Graph Input Construction: From Functional Coupling to Attributed Graph
  Embeds graph_construction_input.png with dual representation (X node features, A sparse adjacency)
  and explicit Black/White matrix legend (Black = edge present A_ij=1, White = no edge A_ij=0).
- Slide 2: k-NN Neighborhood Choice & Two-Stage Sparsity Budget
  Embeds knn_choice_sweep.png showing k in {4, 8, 16, 32} with explicit matrix key,
  symmetrisation degree guarantee k <= deg(v) <= 2k, and side-by-side cards justifying:
    1. Pretraining budget (k = 16, ~16% density) to prevent link-prediction all-zero collapse.
    2. Supervised budget (k = 8, ~8% density) to guard against over-smoothing on n=248.

Uses template.potx from DOCS/plots_final_presentation/others/ via pptx_common.py.
Run:
    source .venv/bin/activate && python DOCS/plots_final_presentation/graph_construction/build_graph_construction_pptx.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from pptx.enum.shapes import MSO_SHAPE, PP_PLACEHOLDER
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Pt

HERE = Path(__file__).resolve().parent
OTHERS = HERE.parent / "others"
DECK_DIR = HERE.parents[1] / "presentations" / "final_presentation"
sys.path.insert(0, str(OTHERS))
sys.path.insert(0, str(DECK_DIR))

import pptx_common  # noqa: E402
from pptx_common import (  # noqa: E402
    BLACK,
    CONTENT_LAYOUT_NAME,
    CONTENT_MASTER_IDX,
    TUM_BLUE,
    TUM_DARK,
    TUM_GRAY,
    TUM_ORANGE,
    WHITE,
    clear_unused_placeholders,
    emu_in,
    get_layout,
    load_template_as_presentation,
    rgb,
    set_title,
)

TEMPLATE = OTHERS / "template.potx"
OUTPUT_LOCAL = HERE / "graph_construction.pptx"
OUTPUT_PARENT = HERE.parent / "graph_construction.pptx"

TUM_BLUE_HEX = "0065BD"
TUM_DARK_HEX = "003359"
TUM_ORANGE_HEX = "E37222"
TUM_LIGHT_GRAY_HEX = "F2F2F2"


def add_styled_card(
    slide,
    left,
    top,
    width,
    height,
    title: str,
    bullet_points: list[str],
    accent_color_hex: str = TUM_BLUE_HEX,
):
    """Adds a clean card with a colored border, header, and structured bullets."""
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(WHITE)
    shape.line.color.rgb = rgb(accent_color_hex)
    shape.line.width = Pt(1.5)

    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = emu_in(0.18)
    tf.margin_right = emu_in(0.18)
    tf.margin_top = emu_in(0.14)
    tf.margin_bottom = emu_in(0.14)
    tf.vertical_anchor = MSO_ANCHOR.TOP

    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.bold = True
    p0.font.size = Pt(12.5)
    p0.font.color.rgb = rgb(accent_color_hex)
    p0.space_after = Pt(4)

    for bp in bullet_points:
        p = tf.add_paragraph()
        p.text = f"• {bp}"
        p.font.size = Pt(10.5)
        p.font.color.rgb = rgb(BLACK)
        p.space_after = Pt(3)


def build_presentation():
    prs = load_template_as_presentation(TEMPLATE, OUTPUT_LOCAL)
    layout = get_layout(prs, CONTENT_MASTER_IDX, CONTENT_LAYOUT_NAME)

    content_left = emu_in(0.35)
    content_width = emu_in(9.31)

    # =========================================================================
    # SLIDE 1: Graph Input Construction
    # =========================================================================
    slide1 = prs.slides.add_slide(layout)
    set_title(slide1, "Graph Construction: From Functional Coupling to Attributed Graph")
    clear_unused_placeholders(slide1, keep_types={PP_PLACEHOLDER.TITLE})

    fig1_path = HERE / "graph_construction_input.png"
    if fig1_path.exists():
        pic_left = emu_in(0.35)
        pic_top = emu_in(1.50)
        pic_width = emu_in(9.31)
        slide1.shapes.add_picture(str(fig1_path), pic_left, pic_top, width=pic_width)

    pptx_common.add_footnote(
        slide1,
        "Dual representation: Node features X_i = C_i ∈ ℝ^{200} supply global context; sparse binary edges A ∈ {0,1}^{200×200} supply local routing. "
        "Matrix legend: Black = edge present (A_ij = 1), White = no edge (A_ij = 0).",
        content_left,
        emu_in(5.12),
        content_width,
        emu_in(0.28),
    )

    # =========================================================================
    # SLIDE 2: k-NN Neighborhood Choice & Two-Stage Budget
    # =========================================================================
    slide2 = prs.slides.add_slide(layout)
    set_title(slide2, "k-NN Neighborhood Choice: Sparsity Budget & Degree Guarantee")
    clear_unused_placeholders(slide2, keep_types={PP_PLACEHOLDER.TITLE})

    fig2_path = HERE / "knn_choice_sweep.png"
    if fig2_path.exists():
        pic_left = emu_in(0.35)
        pic_top = emu_in(1.50)
        pic_width = emu_in(9.31)
        slide2.shapes.add_picture(str(fig2_path), pic_left, pic_top, width=pic_width)

    pptx_common.add_footnote(
        slide2,
        "Matrix Key: ■ Black = edge present (A_ij = 1), □ White = no edge (A_ij = 0). "
        "Symmetrisation A = max(A, Aᵀ) guarantees degree k ≤ deg(v) ≤ 2k, eliminating isolated parcels (degree 0).",
        content_left,
        emu_in(5.12),
        content_width,
        emu_in(0.28),
    )

    # Save presentation
    prs.save(str(OUTPUT_LOCAL))
    shutil.copy(OUTPUT_LOCAL, OUTPUT_PARENT)
    print(f"Successfully generated presentation with 2 slides:\n  - {OUTPUT_LOCAL}\n  - {OUTPUT_PARENT}")


if __name__ == "__main__":
    build_presentation()
