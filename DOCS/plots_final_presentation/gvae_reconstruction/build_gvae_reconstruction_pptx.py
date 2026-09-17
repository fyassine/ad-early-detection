"""Builds the standalone PowerPoint presentation for GVAE Reconstruction & Edge Topology.

Generated file:
- DOCS/plots_final_presentation/gvae_reconstruction/gvae_reconstruction.pptx
(also mirrored to DOCS/plots_final_presentation/gvae_reconstruction.pptx)

Contains 3 presentation slides:
- Slide 1: Edge Sparsification Comparison Table (Dense vs Global vs Per-Node k-NN)
- Slide 2: Clinical Rationale & Two-Stage Sparsity Budget (Pretraining k=16 vs Supervised k=8)
- Slide 3: Visual Architecture & Link Prediction Workflow (embeds gvae_reconstruction_visual.png)

Uses template.potx from DOCS/plots_final_presentation/others/ via pptx_common.py.
Run:
    source .venv/bin/activate && python DOCS/plots_final_presentation/gvae_reconstruction/build_gvae_reconstruction_pptx.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, PP_PLACEHOLDER
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Pt

HERE = Path(__file__).resolve().parent
OTHERS = HERE.parent / "others"
DECK_DIR = HERE.parents[1] / "presentations" / "final_presentation"

sys.path.insert(0, str(OTHERS))
sys.path.insert(0, str(DECK_DIR))

import pptx_common  # noqa: E402
import textfit  # noqa: E402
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
OUTPUT_LOCAL = HERE / "gvae_reconstruction.pptx"
OUTPUT_PARENT = HERE.parent / "gvae_reconstruction.pptx"

# Colors
TUM_BLUE_HEX = "0065BD"
TUM_DARK_HEX = "003359"
TUM_ORANGE_HEX = "E37222"
TUM_LIGHT_GRAY_HEX = "F2F2F2"
TUM_BORDER_GRAY_HEX = "CCCCCC"


def add_row_highlighted_table(
    slide,
    headers: list[str],
    rows: list[list[str]],
    left,
    top,
    width,
    max_height,
    highlight_row_idx: int = 3,
) -> int:
    """Creates a table where the selected winning row is styled with bold text and TUM_ORANGE."""
    n_rows = len(rows) + 1
    n_cols = len(headers)
    font_pt, col_widths, row_heights = textfit.fit_table_layout(headers, rows, width, max_height)
    gframe = slide.shapes.add_table(n_rows, n_cols, left, top, width, sum(row_heights))
    tbl = gframe.table

    for c, col_width in enumerate(col_widths):
        tbl.columns[c].width = col_width
    for r, row_height in enumerate(row_heights):
        tbl.rows[r].height = row_height

    # Headers
    for c, header in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.text = header
        for para in cell.text_frame.paragraphs:
            for run in para.runs:
                run.font.bold = True
                run.font.size = Pt(font_pt)
                run.font.color.rgb = rgb(WHITE)
        cell.fill.solid()
        cell.fill.fore_color.rgb = rgb(TUM_BLUE)

    # Data rows
    for r, row in enumerate(rows, start=1):
        is_highlight = (r - 1) == highlight_row_idx
        for c, value in enumerate(row):
            cell = tbl.cell(r, c)
            cell.text = value
            for para in cell.text_frame.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(font_pt)
                    run.font.bold = is_highlight
                    run.font.color.rgb = rgb(TUM_ORANGE if is_highlight else BLACK)
            cell.fill.solid()
            if is_highlight:
                cell.fill.fore_color.rgb = rgb("FFF5EE")  # Light warm tint for winning row
            else:
                cell.fill.fore_color.rgb = rgb(TUM_LIGHT_GRAY_HEX if r % 2 == 0 else WHITE)

    return sum(row_heights)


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
    """Adds a neat rounded card with a colored header and clean bullet text."""
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(WHITE)
    shape.line.color.rgb = rgb(accent_color_hex)
    shape.line.width = Pt(1.5)

    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = emu_in(0.20)
    tf.margin_right = emu_in(0.20)
    tf.margin_top = emu_in(0.16)
    tf.margin_bottom = emu_in(0.16)
    tf.vertical_anchor = MSO_ANCHOR.TOP

    # Title paragraph
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.bold = True
    p0.font.size = Pt(13)
    p0.font.color.rgb = rgb(accent_color_hex)
    p0.space_after = Pt(6)

    # Bullets
    for bp in bullet_points:
        p = tf.add_paragraph()
        p.text = f"• {bp}"
        p.font.size = Pt(11)
        p.font.color.rgb = rgb(BLACK)
        p.space_after = Pt(4)


def build_presentation():
    prs = load_template_as_presentation(TEMPLATE, OUTPUT_LOCAL)
    layout = get_layout(prs, CONTENT_MASTER_IDX, CONTENT_LAYOUT_NAME)

    content_left = emu_in(0.35)
    content_width = emu_in(9.31)

    # =========================================================================
    # SLIDE 1: Edge Sparsification Comparison Table
    # =========================================================================
    slide1 = prs.slides.add_slide(layout)
    set_title(slide1, "Graph Topology: Why Symmetrized Per-Node k-NN?")
    clear_unused_placeholders(slide1, keep_types={PP_PLACEHOLDER.TITLE})

    table_top = emu_in(1.55)
    table_max_h = emu_in(2.30)
    headers = ["Strategy", "Mechanism", "Failure Mode / Properties"]
    rows = [
        [
            "Dense / Continuous",
            "Continuous FC matrix C as edge weights",
            "Immediate over-smoothing: nodes collapse to graph mean in layer 1",
        ],
        [
            "Global Absolute Threshold",
            "|C_ij| > τ (fixed cutoff)",
            "Leaves low-amplitude regions with degree 0 (isolated nodes)",
        ],
        [
            "Global Top-k (Brain-TokenGT)",
            "Top M entries across whole matrix",
            "Hub hoarding: DMN monopolizes edges, leaving limbic nodes isolated",
        ],
        [
            "Per-Node k-NN (Our Choice)",
            "Top-k per ROI on |C|, max(A, Aᵀ)",
            "Guaranteed degree ≥ k: balanced gradients, no isolated nodes",
        ],
    ]

    table_h = add_row_highlighted_table(
        slide1, headers, rows, content_left, table_top, content_width, table_max_h, highlight_row_idx=3
    )

    # Takeaway box below table
    takeaway_top = table_top + table_h + emu_in(0.18)
    takeaway_h = emu_in(0.95)
    takeaway_shape = slide1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, content_left, takeaway_top, content_width, takeaway_h)
    takeaway_shape.fill.solid()
    takeaway_shape.fill.fore_color.rgb = rgb("F4F8FC")
    takeaway_shape.line.color.rgb = rgb(TUM_BLUE_HEX)
    takeaway_shape.line.width = Pt(1.2)

    tf_t = takeaway_shape.text_frame
    tf_t.word_wrap = True
    tf_t.margin_left = emu_in(0.20)
    tf_t.margin_right = emu_in(0.20)
    tf_t.margin_top = emu_in(0.12)
    tf_t.margin_bottom = emu_in(0.12)

    p_title = tf_t.paragraphs[0]
    p_title.text = "Key Takeaway for Alzheimer's Connectomes:"
    p_title.font.bold = True
    p_title.font.size = Pt(11.5)
    p_title.font.color.rgb = rgb(TUM_BLUE_HEX)
    p_title.space_after = Pt(2)

    p_body = tf_t.add_paragraph()
    p_body.text = (
        "Early AD pathology targets non-hub structures (medial temporal lobe, hippocampus). "
        "Global sparsification cuts these regions off (degree 0). Per-node k-NN guarantees all 200 parcels "
        "maintain degree ≥ k, ensuring gradient flow and preserving essential DMN vs. Task-Positive anti-correlations via |C|."
    )
    p_body.font.size = Pt(10.5)
    p_body.font.color.rgb = rgb(BLACK)

    # Footnote
    pptx_common.add_footnote(
        slide1,
        "Attributed graph formulation: G = (V, A, X). Symmetrization A = max(A, Aᵀ) enforces undirected physical coupling.",
        content_left,
        emu_in(5.12),
        content_width,
        emu_in(0.25),
    )

    # =========================================================================
    # SLIDE 2: Clinical Rationale & Two-Stage Sparsity Budget
    # =========================================================================
    slide2 = prs.slides.add_slide(layout)
    set_title(slide2, "GVAE Sparsity: Clinical Rationale & Two-Stage Budget")
    clear_unused_placeholders(slide2, keep_types={PP_PLACEHOLDER.TITLE})

    cards_top = emu_in(1.55)
    cards_h = emu_in(3.05)
    card_w = emu_in(4.55)
    gap = emu_in(0.21)

    # Left Card: Clinical Rationale
    card1_title = "1. Clinical Rationale: Non-Hub Sub-Networks"
    card1_bullets = [
        "Pathology Targeting: Early AD affects the medial temporal lobe and hippocampus, which lack high global hub centrality.",
        "Non-Isolation Guarantee: Global thresholding isolates quieter parcels; per-node k-NN guarantees they remain connected and gradient-active.",
        "Anti-Correlation Preservation: Ranking by absolute correlation |C| retains critical functional anti-correlations (e.g. DMN vs. Task-Positive) as active edges.",
        "Physical Symmetry: Symmetrization max(A, Aᵀ) reflects undirected BOLD cross-correlation and satisfies GNN convolution assumptions.",
    ]
    add_styled_card(
        slide2, content_left, cards_top, card_w, cards_h,
        card1_title, card1_bullets, accent_color_hex=TUM_BLUE_HEX
    )

    # Right Card: Two-Stage Sparsity Budget
    card2_title = "2. Two-Stage Sparsity: Pretraining vs. Classification"
    card2_bullets = [
        "VGAE Pretraining (k = 16, ~15–20% density): Link-prediction objective L_adj = BCE(σ(ZZᵀ), A) requires sufficient positive edges to prevent trivial all-zero collapse.",
        "Stable Latent Space: k = 16 provides the inner-product decoder with dense enough topology to learn non-trivial node representations Z ∈ ℝ^{200×64}.",
        "Supervised Classifiers (k = 8, sparser): Evaluated on small clinical cohorts (n ≈ 100–250); restricts receptive fields to prevent cross-network signal dilution.",
        "Guarding Over-Smoothing: Tighter k = 8 prevents message propagation from blurring disease-critical boundaries during temporal trajectory modelling.",
    ]
    add_styled_card(
        slide2, content_left + card_w + gap, cards_top, card_w, cards_h,
        card2_title, card2_bullets, accent_color_hex=TUM_ORANGE_HEX
    )

    # Footnote
    pptx_common.add_footnote(
        slide2,
        "Node features X ∈ ℝ^{200×200} (full Fisher-z FC row) supply global context; sparse edges A supply local routing.",
        content_left,
        emu_in(5.12),
        content_width,
        emu_in(0.25),
    )

    # =========================================================================
    # SLIDE 3: Visual Architecture & Link Prediction Workflow
    # =========================================================================
    slide3 = prs.slides.add_slide(layout)
    set_title(slide3, "GVAE Reconstruction: Pretraining & Link Prediction")
    clear_unused_placeholders(slide3, keep_types={PP_PLACEHOLDER.TITLE})

    fig_path = HERE / "gvae_reconstruction_visual.png"
    if fig_path.exists():
        pic_left = emu_in(0.35)
        pic_top = emu_in(1.50)
        pic_width = emu_in(9.31)
        slide3.shapes.add_picture(str(fig_path), pic_left, pic_top, width=pic_width)

    # Footnote
    pptx_common.add_footnote(
        slide3,
        "Reconstruction target Â = σ(ZZᵀ) optimizes binary link prediction. RQ2 finding: adjacency fidelity reaches r ≈ 0.34 while feature fidelity is poor (r ≈ 0.05).",
        content_left,
        emu_in(5.12),
        content_width,
        emu_in(0.25),
    )

    # Save presentation
    prs.save(str(OUTPUT_LOCAL))
    shutil.copy(OUTPUT_LOCAL, OUTPUT_PARENT)
    print(f"Successfully generated presentation with 3 slides:\n  - {OUTPUT_LOCAL}\n  - {OUTPUT_PARENT}")


if __name__ == "__main__":
    build_presentation()
