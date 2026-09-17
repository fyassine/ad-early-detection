"""Quick, low-effort DRAFT sketches for the "FC matrix -> graph" slide ideas.

Purpose: let the user pick a layout before any polishing happens. All data here
is synthetic / illustrative (no DELCODE data touched), so this script does not
belong in DOCS/plots_notebooks/ (that folder is for real-data figure generation).
Once a layout is chosen, it gets rebuilt properly with real data if needed and
promoted to a real script/notebook per plots-presentation.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "others"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tum_plotstyle import (  # noqa: E402
    HALO,
    TUM_AXIS_GREY,
    TUM_BLACK,
    TUM_BLUE,
    TUM_BLUE_DARKER,
    TUM_BLUE_LIGHTER,
    TUM_GREY,
    TUM_ORANGE,
    TUM_TEXT_GREY,
    TUM_WHITE,
    apply_style,
)

OUT = Path(__file__).resolve().parent
rng = np.random.default_rng(7)

apply_style()


def synthetic_fc(n: int = 24) -> np.ndarray:
    """A small synthetic FC-like matrix with block structure, for illustration only."""
    base = rng.normal(0, 0.15, size=(n, n))
    c = (base + base.T) / 2
    # two loose "networks" so block structure is visible
    c[: n // 2, : n // 2] += 0.5
    c[n // 2 :, n // 2 :] += 0.5
    np.fill_diagonal(c, 1.0)
    return np.clip(c, -1, 1)


def knn_adjacency(c: np.ndarray, k: int) -> np.ndarray:
    n = c.shape[0]
    a = np.zeros_like(c)
    absc = np.abs(c.copy())
    np.fill_diagonal(absc, -np.inf)
    for i in range(n):
        idx = np.argpartition(absc[i], -k)[-k:]
        a[i, idx] = 1
    a = np.maximum(a, a.T)  # symmetrise
    np.fill_diagonal(a, 0)
    return a


def proportional_adjacency(c: np.ndarray, density: float) -> np.ndarray:
    n = c.shape[0]
    absc = np.abs(c.copy())
    np.fill_diagonal(absc, 0)
    flat = absc[np.triu_indices(n, k=1)]
    n_keep = int(len(flat) * density)
    thresh = np.sort(flat)[::-1][n_keep - 1]
    a = (absc >= thresh).astype(float)
    np.fill_diagonal(a, 0)
    return a


# =====================================================================
# Idea 1 — fork figure: FC matrix -> (node features row) + (sparse A) -> graph
# =====================================================================
def idea1_fork():
    c = synthetic_fc(24)
    a = knn_adjacency(c, k=4)
    highlight_row = 3

    fig = plt.figure(figsize=(10.0, 5.2))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.1, 0.55, 1.1, 1.3], height_ratios=[1, 1], hspace=0.5, wspace=0.55)

    # FC matrix, centered vertically spanning both rows
    ax_c = fig.add_subplot(gs[:, 0])
    ax_c.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    ax_c.axhline(highlight_row, color=TUM_ORANGE, lw=2)
    ax_c.axhspan(highlight_row - 0.5, highlight_row + 0.5, color=TUM_ORANGE, alpha=0.25)
    ax_c.set_title("$C$\nFC matrix", fontsize=13)
    ax_c.set_xticks([])
    ax_c.set_yticks([])

    # top arrow label
    ax_arrow_top = fig.add_subplot(gs[0, 1])
    ax_arrow_top.axis("off")
    ax_arrow_top.annotate(
        "", xy=(0.95, 0.5), xytext=(0.05, 0.5),
        arrowprops=dict(arrowstyle="-|>", color=TUM_BLUE, lw=2),
    )
    ax_arrow_top.text(0.5, 0.75, "row $i$", ha="center", fontsize=11, color=TUM_TEXT_GREY)

    # bottom arrow label
    ax_arrow_bot = fig.add_subplot(gs[1, 1])
    ax_arrow_bot.axis("off")
    ax_arrow_bot.annotate(
        "", xy=(0.95, 0.5), xytext=(0.05, 0.5),
        arrowprops=dict(arrowstyle="-|>", color=TUM_BLUE, lw=2),
    )
    ax_arrow_bot.text(0.5, 0.75, "top-$k$ per row,\nsymmetrise", ha="center", fontsize=11, color=TUM_TEXT_GREY)

    # node feature vector strip
    ax_x = fig.add_subplot(gs[0, 2])
    row = c[highlight_row][None, :]
    ax_x.imshow(row, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax_x.set_title("$x_i = C_i$\nnode features", fontsize=13)
    ax_x.set_xticks([])
    ax_x.set_yticks([])

    # sparse adjacency
    ax_a = fig.add_subplot(gs[1, 2])
    ax_a.imshow(a, cmap="Greys", vmin=0, vmax=1)
    ax_a.set_title("$A$\nsparse adjacency", fontsize=13)
    ax_a.set_xticks([])
    ax_a.set_yticks([])

    # converge arrow
    ax_arrow2 = fig.add_subplot(gs[:, 3])
    ax_arrow2.axis("off")
    g = nx.from_numpy_array(a)
    pos = nx.spring_layout(g, seed=3)
    node_colors = [TUM_ORANGE if n_ == highlight_row else TUM_BLUE_LIGHTER for n_ in g.nodes()]
    nx.draw_networkx_edges(g, pos, ax=ax_arrow2, edge_color=TUM_GREY, width=1.0)
    nx.draw_networkx_nodes(g, pos, ax=ax_arrow2, node_color=node_colors, node_size=120, edgecolors=TUM_AXIS_GREY, linewidths=0.6)
    ax_arrow2.set_title("$\\mathcal{G} = (V, A, X)$", fontsize=13)
    ax_arrow2.text(
        0.5, -0.08, "GAAE input", ha="center", va="top", transform=ax_arrow2.transAxes,
        fontsize=11, color=TUM_TEXT_GREY, path_effects=HALO,
    )

    fig.suptitle("DRAFT 1 — fork layout: matrix splits into features + adjacency, converges into graph", fontsize=11, color=TUM_AXIS_GREY, y=0.99)
    fig.savefig(OUT / "draft_1_fork.png", dpi=150, facecolor="white")
    plt.close(fig)


# =====================================================================
# Idea 2 — toy 6-node worked example with real-looking numbers, k=2
# =====================================================================
def idea2_toy_example():
    n = 6
    c = np.array(
        [
            [1.00, 0.72, -0.15, 0.61, 0.08, -0.42],
            [0.72, 1.00, 0.05, 0.19, -0.33, 0.55],
            [-0.15, 0.05, 1.00, -0.68, 0.44, 0.12],
            [0.61, 0.19, -0.68, 1.00, -0.09, 0.27],
            [0.08, -0.33, 0.44, -0.09, 1.00, 0.58],
            [-0.42, 0.55, 0.12, 0.27, 0.58, 1.00],
        ]
    )
    k = 2
    absc = np.abs(c.copy())
    np.fill_diagonal(absc, -np.inf)
    mask = np.zeros_like(c)
    for i in range(n):
        idx = np.argpartition(absc[i], -k)[-k:]
        mask[i, idx] = 1
    sym_mask = np.maximum(mask, mask.T)
    np.fill_diagonal(sym_mask, 0)

    fig, axes = plt.subplots(1, 4, figsize=(10.0, 2.9))
    titles = [
        "$C$\n(6x6 example)",
        f"keep top-$k$={k}\nper row (|value|)",
        "symmetrise\n$A=\\max(M,M^T)$",
        "resulting graph",
    ]

    ax = axes[0]
    im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{c[i, j]:.2f}", ha="center", va="center", fontsize=7, color=TUM_TEXT_GREY)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(titles[0], fontsize=11)

    ax = axes[1]
    ax.imshow(mask, cmap="Greys", vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(titles[1], fontsize=11)

    ax = axes[2]
    ax.imshow(sym_mask, cmap="Greys", vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(titles[2], fontsize=11)

    ax = axes[3]
    g = nx.from_numpy_array(sym_mask)
    pos = nx.circular_layout(g)
    nx.draw_networkx_edges(g, pos, ax=ax, edge_color=TUM_BLUE, width=1.8)
    nx.draw_networkx_nodes(g, pos, ax=ax, node_color=TUM_BLUE_LIGHTER, node_size=350, edgecolors=TUM_AXIS_GREY, linewidths=0.8)
    nx.draw_networkx_labels(g, pos, ax=ax, font_size=10)
    ax.set_title(titles[3], fontsize=11)
    ax.axis("off")

    fig.suptitle("DRAFT 2 — toy 6-node worked example (k=2), audience can verify the rule by eye", fontsize=11, color=TUM_AXIS_GREY, y=1.04)
    fig.tight_layout()
    fig.savefig(OUT / "draft_2_toy_example.png", dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


# =====================================================================
# Idea 3 — why k-NN over thresholds: degree distribution comparison
# =====================================================================
def idea3_sparsification_compare():
    c = synthetic_fc(60)
    density = 60 * 4 / (60 * 59)  # match average degree ~4 as with k=4
    methods = {
        "proportional\nthreshold": proportional_adjacency(c, density),
        "absolute\nthreshold": (np.abs(c) > 0.55).astype(float) - np.eye(60),
        "k-NN (k=4)\n[chosen]": knn_adjacency(c, 4),
    }

    fig, axes = plt.subplots(2, 3, figsize=(10.0, 4.6))
    for col, (name, a) in enumerate(methods.items()):
        a = np.clip(a, 0, 1)
        np.fill_diagonal(a, 0)
        deg = a.sum(axis=1)

        ax_top = axes[0, col]
        color = TUM_ORANGE if "chosen" in name else TUM_GREY
        ax_top.imshow(a, cmap="Greys", vmin=0, vmax=1)
        ax_top.set_xticks([])
        ax_top.set_yticks([])
        ax_top.set_title(name, fontsize=11, color=TUM_BLUE_DARKER if "chosen" in name else TUM_TEXT_GREY)
        for spine in ax_top.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2.5 if "chosen" in name else 1)

        ax_bot = axes[1, col]
        ax_bot.hist(deg, bins=10, color=TUM_BLUE, edgecolor="white")
        ax_bot.set_xlabel("node degree", fontsize=10)
        if col == 0:
            ax_bot.set_ylabel("# nodes", fontsize=10)
        ax_bot.spines[["top", "right"]].set_visible(False)

    fig.suptitle("DRAFT 3 — why k-NN: degree distribution stays flat vs. hub/isolate under fixed threshold", fontsize=11, color=TUM_AXIS_GREY, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "draft_3_sparsification_compare.png", dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


# =====================================================================
# Idea 4 — node feature convention comparison (vector strips)
# =====================================================================
def idea4_feature_choices():
    c = synthetic_fc(24)
    row = c[3]

    fig, axes = plt.subplots(3, 1, figsize=(10.0, 3.6))

    ax = axes[0]
    ax.imshow(row[None, :], cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_yticks([0], ["connectivity row\n(chosen)"], fontsize=10)
    ax.set_xticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(TUM_ORANGE)
        spine.set_linewidth(2.5)
    ax.text(1.01, 0.5, "$x_i = C_i \\in \\mathbb{R}^{200}$", transform=ax.transAxes, va="center", fontsize=10, color=TUM_TEXT_GREY)

    ax = axes[1]
    stats = rng.normal(0.5, 0.2, size=5)
    ax.imshow(stats[None, :], cmap="Greens", aspect="auto", extent=[0, 24, 0, 1])
    ax.set_yticks([0.5], ["graph-theoretic stats"], fontsize=10)
    ax.set_xticks([])
    ax.text(1.01, 0.5, "degree, clustering, ... $\\in \\mathbb{R}^{5}$", transform=ax.transAxes, va="center", fontsize=10, color=TUM_TEXT_GREY)

    ax = axes[2]
    ident = np.zeros(24)
    ident[3] = 1
    ax.imshow(ident[None, :], cmap="Greys", aspect="auto")
    ax.set_yticks([0], ["identity / one-hot"], fontsize=10)
    ax.set_xticks([])
    ax.text(1.01, 0.5, "no scan information", transform=ax.transAxes, va="center", fontsize=10, color=TUM_TEXT_GREY)

    fig.suptitle("DRAFT 4 — node feature convention comparison (vector length ~ information content)", fontsize=11, color=TUM_AXIS_GREY, y=1.05)
    fig.tight_layout()
    fig.savefig(OUT / "draft_4_feature_choices.png", dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


# =====================================================================
# Idea 5 — k sweep thumbnails
# =====================================================================
def idea5_k_sweep():
    c = synthetic_fc(40)
    ks = [4, 8, 16, 32]
    fig, axes = plt.subplots(1, len(ks), figsize=(10.0, 3.2))
    
    # Legend swatches at top
    fig.text(0.12, 0.96, "■ Black: Edge present ($A_{ij} = 1$)", fontsize=11, fontweight="bold", color=TUM_BLACK)
    fig.text(0.42, 0.96, "□ White: No edge ($A_{ij} = 0$)", fontsize=11, fontweight="bold", color=TUM_TEXT_GREY)
    fig.text(0.72, 0.96, "Symmetrised: $A = \\max(M, M^T)$", fontsize=11, color=TUM_BLUE_DARKER)

    for ax, k in zip(axes, ks):
        a = knn_adjacency(c, min(k, 39))
        density = a.sum() / (40 * 39)
        ax.imshow(a, cmap="Greys", vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        
        is_sup = (k == 8)
        is_pre = (k == 16)
        
        if is_sup:
            border_color = TUM_BLUE
            title_color = TUM_BLUE
            sub = "Supervised (k=8)"
        elif is_pre:
            border_color = TUM_ORANGE
            title_color = TUM_ORANGE
            sub = "Pretraining (k=16)"
        else:
            border_color = TUM_GREY
            title_color = TUM_TEXT_GREY
            sub = "Under-connected" if k == 4 else "Over-connected"

        ax.set_title(f"k={k}\n{density:.0%} density\n({sub})", fontsize=11, color=title_color)
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(3 if (is_sup or is_pre) else 1)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT / "draft_5_k_sweep.png", dpi=150, facecolor="white")
    plt.close(fig)


# =====================================================================
# Idea 6 — compact handoff box: G=(V,A,X) -> GAAE encoder
# =====================================================================
def idea6_handoff():
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)

    # G box
    ax.add_patch(plt.Rectangle((0.5, 1.2), 3.2, 2.6, facecolor=TUM_BLUE_LIGHTER, edgecolor=TUM_AXIS_GREY, lw=1))
    ax.text(2.1, 3.2, "$\\mathcal{G} = (V, A, X)$", ha="center", fontsize=13)
    ax.text(2.1, 2.5, "$A \\in \\{0,1\\}^{200\\times200}$", ha="center", fontsize=10, color=TUM_TEXT_GREY)
    ax.text(2.1, 2.0, "$X \\in \\mathbb{R}^{200\\times200}$", ha="center", fontsize=10, color=TUM_TEXT_GREY)

    ax.annotate("", xy=(5.8, 2.5), xytext=(3.9, 2.5), arrowprops=dict(arrowstyle="-|>", color=TUM_BLUE, lw=2.5))

    # GAAE box
    ax.add_patch(plt.Rectangle((5.9, 1.2), 3.6, 2.6, facecolor=TUM_ORANGE, alpha=0.25, edgecolor=TUM_AXIS_GREY, lw=1))
    ax.text(7.7, 3.2, "GAAE encoder", ha="center", fontsize=13)
    ax.text(7.7, 2.5, "graph attention", ha="center", fontsize=10, color=TUM_TEXT_GREY)
    ax.text(7.7, 2.0, "+ autoencoder", ha="center", fontsize=10, color=TUM_TEXT_GREY)

    fig.suptitle("DRAFT 6 — compact handoff box (pairs well as the right edge of draft 1)", fontsize=10, color=TUM_AXIS_GREY, y=1.05)
    fig.savefig(OUT / "draft_6_handoff.png", dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    idea1_fork()
    idea2_toy_example()
    idea3_sparsification_compare()
    idea4_feature_choices()
    idea5_k_sweep()
    idea6_handoff()
    print("wrote drafts to", OUT)
