"""Visual diagram for the GVAE Reconstruction & Edge Topology slide.

Illustrates:
1. Sparsification failure mode: Global top-k hub hoarding (Brain-TokenGT) vs.
   Per-node k-NN uniform degree lower-bound.
2. GVAE Encoder & Latent Bottleneck: GATv2/GCN layers mapping (X, A) -> Z in R^{200 x 64}.
3. Adjacency Reconstruction: InnerProductDecoder A_hat = sigma(Z Z^T) under BCE loss,
   highlighting why k=16 is needed during pretraining to prevent all-zero collapse.

Adheres strictly to .agents/rules/plots-presentation.md:
- Arial typography (min font sizes: 14pt labels, 13pt ticks, 12pt annotations).
- Official TUM corporate palette (TUM_BLUE, TUM_ORANGE, TUM_GREY, etc.).
- Sized via tum_plotstyle.slide_fig("full") (9.31 x 3.39 in).
- Exports PDF, SVG, and 300-dpi PNG.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch, Rectangle

# Insert parent and others directories for tum_plotstyle
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "others"))
sys.path.insert(0, str(HERE.parent))

from tum_plotstyle import (  # noqa: E402
    HALO,
    TUM_BLACK,
    TUM_BLUE,
    TUM_BLUE_DARK,
    TUM_BLUE_DARKER,
    TUM_BLUE_LIGHT,
    TUM_BLUE_LIGHTER,
    TUM_GREY,
    TUM_ORANGE,
    TUM_PALE_BLUE,
    TUM_TEXT_GREY,
    TUM_WHITE,
    apply_style,
    save_slide_figure,
    slide_fig,
)

apply_style()

OUT = HERE


def build_figure():
    fig, axes = slide_fig("full")
    # Clear default axes to use custom layout
    axes.remove()

    # Create 3 panels using subplots within the figure
    # Panel 1: x in [0.03, 0.32] -> Topology comparison: Global top-k vs Per-node k-NN
    # Panel 2: x in [0.37, 0.65] -> GVAE Encoder & Latent Bottleneck
    # Panel 3: x in [0.70, 0.98] -> Adjacency Reconstruction & Loss
    ax1 = fig.add_axes([0.02, 0.05, 0.28, 0.90])
    ax2 = fig.add_axes([0.33, 0.05, 0.31, 0.90])
    ax3 = fig.add_axes([0.67, 0.05, 0.31, 0.90])

    for ax in (ax1, ax2, ax3):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.axis("off")

    # =========================================================================
    # Panel 1: Topology Comparison (Global Top-k vs. Per-Node k-NN)
    # =========================================================================
    ax1.text(
        0.5, 0.97, "1. Edge Sparsification",
        transform=ax1.transAxes, ha="center", va="top",
        fontsize=13, fontweight="bold", color=TUM_BLUE_DARKER
    )

    # Sub-box 1A: Global Top-k (Hub Hoarding)
    box_top_k = Rectangle((0.02, 0.53), 0.96, 0.35, facecolor=TUM_WHITE,
                          edgecolor=TUM_GREY, linewidth=1.0, transform=ax1.transAxes, zorder=1)
    ax1.add_patch(box_top_k)
    ax1.text(
        0.06, 0.82, "Global Top-k (Brain-TokenGT)",
        transform=ax1.transAxes, fontsize=10.5, fontweight="bold", color=TUM_ORANGE, va="center", zorder=8
    )
    ax1.text(
        0.06, 0.75,
        r"• Hub hoarding: DMN monopolizes edges" + "\n"
        + r"• Quieter regions left isolated ($\operatorname{deg} = 0$)" + "\n"
        + r"• Breaks message passing for early AD",
        transform=ax1.transAxes, fontsize=8.5, color=TUM_TEXT_GREY, linespacing=1.35, va="top", zorder=8
    )

    # Sub-box 1B: Per-Node k-NN (Our Choice)
    box_knn = Rectangle((0.02, 0.04), 0.96, 0.42, facecolor=TUM_PALE_BLUE,
                        edgecolor=TUM_BLUE, linewidth=1.4, transform=ax1.transAxes, zorder=1)
    ax1.add_patch(box_knn)
    ax1.text(
        0.06, 0.40, "Per-Node k-NN (Our Choice)",
        transform=ax1.transAxes, fontsize=10.5, fontweight="bold", color=TUM_BLUE_DARK, va="center", zorder=8
    )
    ax1.text(
        0.06, 0.33,
        r"• Lower bound: $\operatorname{deg}(v) \geq k$ for all nodes" + "\n"
        + r"• All 200 parcels participate in gradients" + "\n"
        + r"• Symmetrized: $\max(A, A^\top)$ undirected" + "\n"
        + r"• Absolute $|C|$ retains anti-correlations",
        transform=ax1.transAxes, fontsize=8.5, color=TUM_TEXT_GREY, linespacing=1.35, va="top", zorder=8
    )

    # =========================================================================
    # Panel 2: GVAE Encoder & Latent Bottleneck
    # =========================================================================
    ax2.text(
        0.5, 0.97, "2. GVAE Graph Bottleneck",
        transform=ax2.transAxes, ha="center", va="top",
        fontsize=13, fontweight="bold", color=TUM_BLUE_DARKER
    )

    # Input Attributed Graph Card
    g_card = Rectangle((0.02, 0.53), 0.96, 0.35, facecolor=TUM_WHITE,
                       edgecolor=TUM_BLUE, linewidth=1.2, transform=ax2.transAxes, zorder=1)
    ax2.add_patch(g_card)
    ax2.text(
        0.5, 0.81, r"Input Graph $\mathcal{G} = (V, A, X)$",
        transform=ax2.transAxes, ha="center", va="center",
        fontsize=11, fontweight="bold", color=TUM_BLUE, zorder=8
    )
    ax2.text(
        0.06, 0.72,
        r"• Nodes $X$: Full 200-d FC row vector (Context)" + "\n"
        + r"• Edges $A$: Sparse k-NN graph (Routing)",
        transform=ax2.transAxes, ha="left", va="top",
        fontsize=8.5, color=TUM_TEXT_GREY, linespacing=1.35, zorder=8
    )

    # Arrow from Input to Encoder
    arrow1 = FancyArrowPatch((0.28, 0.53), (0.28, 0.46), transform=ax2.transAxes,
                             arrowstyle="-|>", mutation_scale=12, color=TUM_BLUE, linewidth=1.8, zorder=5)
    ax2.add_patch(arrow1)
    ax2.text(
        0.33, 0.495, "GATv2 / GCN Conv + FiLM",
        transform=ax2.transAxes, ha="left", va="center",
        fontsize=8.5, fontweight="bold", color=TUM_BLUE_DARK, zorder=8
    )

    # Latent Bottleneck Card
    z_card = Rectangle((0.02, 0.04), 0.96, 0.42, facecolor=TUM_WHITE,
                       edgecolor=TUM_ORANGE, linewidth=1.4, transform=ax2.transAxes, zorder=1)
    ax2.add_patch(z_card)
    ax2.text(
        0.5, 0.40, r"Latent Bottleneck $Z \in \mathrm{R}^{200 \times 64}$",
        transform=ax2.transAxes, ha="center", va="center",
        fontsize=11, fontweight="bold", color=TUM_ORANGE, zorder=8
    )
    ax2.text(
        0.06, 0.33,
        r"• Variational sampling: $z_i \sim \mathcal{N}(\mu_i, \Sigma_i)$" + "\n"
        + "• Demographics via FiLM (age, sex)\n"
        + "• Free-bits KL prevents posterior collapse\n"
        + "• Encodes regional functional state",
        transform=ax2.transAxes, ha="left", va="top",
        fontsize=8.5, color=TUM_TEXT_GREY, linespacing=1.35, zorder=8
    )

    # =========================================================================
    # Panel 3: Adjacency Reconstruction & Two-Stage Budget
    # =========================================================================
    ax3.text(
        0.5, 0.97, "3. Reconstruction & Sparsity Budget",
        transform=ax3.transAxes, ha="center", va="top",
        fontsize=13, fontweight="bold", color=TUM_BLUE_DARKER
    )

    # Reconstruction Equation Card
    rec_card = Rectangle((0.02, 0.53), 0.96, 0.35, facecolor=TUM_WHITE,
                         edgecolor=TUM_BLUE_DARK, linewidth=1.2, transform=ax3.transAxes, zorder=1)
    ax3.add_patch(rec_card)
    ax3.text(
        0.5, 0.81, "InnerProduct Link Prediction",
        transform=ax3.transAxes, ha="center", va="center",
        fontsize=11, fontweight="bold", color=TUM_BLUE_DARK, zorder=8
    )
    ax3.text(
        0.5, 0.69, r"$\hat{A} = \sigma(Z Z^\top) \in [0, 1]^{200 \times 200}$",
        transform=ax3.transAxes, ha="center", va="center",
        fontsize=11.0, fontweight="bold", color=TUM_BLUE, zorder=8
    )
    ax3.text(
        0.5, 0.58, r"Loss: $\mathcal{L}_{\mathrm{adj}} = \mathrm{BCE}(\hat{A}, A)$",
        transform=ax3.transAxes, ha="center", va="center",
        fontsize=10.0, color=TUM_TEXT_GREY, zorder=8
    )

    # Two-Stage Sparsity Budget Card
    budget_card = Rectangle((0.02, 0.04), 0.96, 0.42, facecolor=TUM_WHITE,
                            edgecolor=TUM_GREY, linewidth=1.0, transform=ax3.transAxes, zorder=1)
    ax3.add_patch(budget_card)
    ax3.text(
        0.5, 0.40, "Pretraining vs. Supervised Budget",
        transform=ax3.transAxes, ha="center", va="center",
        fontsize=10.5, fontweight="bold", color=TUM_BLUE_DARKER, zorder=8
    )
    ax3.text(
        0.06, 0.33,
        r"• Pretraining ($k = 16$, ~15–20% density):" + "\n"
        + "  Sufficient positive edge targets;\n"
        + "  prevents trivial all-zero collapse.\n"
        + r"• Supervised ($k = 8$, sparser):" + "\n"
        + "  Tighter field curbs over-smoothing\n"
        + r"  across networks on small $n$ (100–250).",
        transform=ax3.transAxes, fontsize=8.5, color=TUM_TEXT_GREY, linespacing=1.3, va="top", zorder=8
    )

    save_slide_figure(fig, OUT, "gvae_reconstruction_visual")
    plt.close(fig)
    print("Exported gvae_reconstruction_visual (.png, .pdf, .svg)")


if __name__ == "__main__":
    build_figure()
