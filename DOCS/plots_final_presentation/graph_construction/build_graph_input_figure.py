"""FC matrix -> graph input figure for the GAAE/GVAE construction slide.

Rebuilds the layout the user prototyped by hand (FC matrix -> node-feature row +
sparse adjacency -> brain-shaped attributed graph), in TUM presentation style:
TUM-only diverging colormap (blue-white-orange, not a generic red/blue scheme),
the highlight arrow anchored at the highlighted row itself, a clean title/caption
hierarchy, and no blue connector arrows between panels.

All data is synthetic / illustrative (two-block toy correlation matrix, schematic
brain-shaped node scatter) -- this is not a real-data figure, so it lives here
rather than in DOCS/plots_notebooks/, matching the existing sketch drafts in this
directory.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "others"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tum_plotstyle import (  # noqa: E402
    HALO,
    TUM_BLACK,
    TUM_BLUE_DARKER,
    TUM_GREY,
    TUM_ORANGE,
    TUM_PALE_BLUE,
    TUM_TEXT_GREY,
    TUM_WHITE,
    apply_style,
    save_slide_figure,
    slide_fig,
)

OUT = Path(__file__).resolve().parent
rng = np.random.default_rng(7)

apply_style()

# TUM-only diverging colormap for every signed quantity (correlation, node features).
# Blue/orange is the rule's own sanctioned two-hue pair (see plots-presentation.md S3).
TUM_DIVERGING = LinearSegmentedColormap.from_list(
    "tum_diverging", [TUM_BLUE_DARKER, TUM_WHITE, TUM_ORANGE], N=256
)


# --------------------------------------------------------------------------- #
# Synthetic data (illustrative only, no real subject data)
# --------------------------------------------------------------------------- #
def synthetic_fc(n: int) -> np.ndarray:
    base = rng.normal(0, 0.15, size=(n, n))
    c = (base + base.T) / 2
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
    a = np.maximum(a, a.T)
    np.fill_diagonal(a, 0)
    return a


def brain_silhouette(cx: float, cy: float, rx: float, ry: float, seed: int, n_pts: int = 400) -> np.ndarray:
    """A mildly irregular closed polygon approximating a hemisphere outline."""
    local_rng = np.random.default_rng(seed)
    theta = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    # low-frequency radius perturbation so the outline looks organic, not a perfect ellipse
    wobble = sum(
        local_rng.uniform(0.02, 0.06) * np.sin(f * theta + local_rng.uniform(0, 2 * np.pi))
        for f in range(2, 6)
    )
    r = 1.0 + wobble
    x = cx + rx * r * np.cos(theta)
    y = cy + ry * r * np.sin(theta)
    return np.column_stack([x, y])


def sample_in_polygon(poly: np.ndarray, n_points: int, seed: int) -> np.ndarray:
    from matplotlib.path import Path as MplPath

    path = MplPath(poly)
    xmin, ymin = poly.min(axis=0)
    xmax, ymax = poly.max(axis=0)
    local_rng = np.random.default_rng(seed)
    pts: list[tuple[float, float]] = []
    while len(pts) < n_points:
        cand = local_rng.uniform([xmin, ymin], [xmax, ymax], size=(n_points * 3, 2))
        inside = cand[path.contains_points(cand)]
        pts.extend(inside.tolist())
    return np.array(pts[:n_points])


# --------------------------------------------------------------------------- #
# Build the figure
# --------------------------------------------------------------------------- #
def build() -> None:
    n_toy = 28
    c = synthetic_fc(n_toy)
    highlight_row = 4
    k_toy = 6
    a_toy = knn_adjacency(c, k_toy)

    fig, stray_ax = slide_fig("full")  # sized to the "Inhalt" content placeholder (9.31 x 3.39 in)
    stray_ax.remove()  # slide_fig() creates one default axes; this figure builds its own grid instead
    gs = fig.add_gridspec(
        3, 4, width_ratios=[1.0, 0.95, 0.35, 1.75], height_ratios=[0.55, 1.20, 1.25], hspace=0.45, wspace=0.3,
        left=0.05, right=0.985, top=0.76, bottom=0.15,
    )

    # --- Panel: FC matrix -------------------------------------------------
    ax_c = fig.add_subplot(gs[:, 0])
    ax_c.imshow(c, cmap=TUM_DIVERGING, vmin=-1, vmax=1)
    row_frac = 1 - (highlight_row + 0.5) / n_toy  # axes-fraction y for annotate, imshow row 0 is at top
    ax_c.axhspan(highlight_row - 0.5, highlight_row + 0.5, color=TUM_ORANGE, alpha=0.85, lw=0)
    ax_c.set_title("$C$\nFC matrix", fontsize=14, color=TUM_BLACK, pad=8)
    ax_c.set_xticks([])
    ax_c.set_yticks([])
    for spine in ax_c.spines.values():
        spine.set_edgecolor(TUM_BLACK)
        spine.set_linewidth(1.0)

    # --- Panel: node-feature strip -----------------------------------------
    ax_x = fig.add_subplot(gs[0, 1])
    row = c[highlight_row][None, :]
    ax_x.imshow(row, cmap=TUM_DIVERGING, vmin=-1, vmax=1, aspect="auto")
    ax_x.set_xticks([])
    ax_x.set_yticks([])
    for spine in ax_x.spines.values():
        spine.set_edgecolor(TUM_BLACK)
        spine.set_linewidth(1.0)
    ax_x.text(
        0.5, 1.55, "$X_i = C_i$", transform=ax_x.transAxes, ha="center", va="bottom",
        fontsize=15, color=TUM_ORANGE, fontweight="bold",
    )
    ax_x.text(
        0.5, 1.12, "node features (row $i$), 1×200", transform=ax_x.transAxes, ha="center", va="bottom",
        fontsize=12, color=TUM_TEXT_GREY,
    )

    # arrow: FC matrix highlighted row -> node-feature strip.
    # xytext starts exactly at the right edge of the matrix axes, at the highlighted row's height.
    ax_x.annotate(
        "",
        xy=(0.0, 0.5), xycoords=ax_x.transAxes,
        xytext=(1.0, row_frac), textcoords=ax_c.transAxes,
        arrowprops=dict(arrowstyle="-|>", color=TUM_ORANGE, lw=2.0, shrinkA=2, shrinkB=2),
    )

    # --- Explanatory caption (own dedicated row, between the two panels) ---
    ax_note = fig.add_subplot(gs[1, 1])
    ax_note.axis("off")
    ax_note.text(
        0.5, 0.70,
        "edge retained if connected node is\namong top-$k$ neighbours ($k = 16$)",
        transform=ax_note.transAxes, ha="center", va="center", fontsize=11, color=TUM_ORANGE,
        linespacing=1.30,
    )

    # --- Panel: sparse adjacency matrix ------------------------------------
    ax_a = fig.add_subplot(gs[2, 1])
    ax_a.imshow(a_toy, cmap="Greys", vmin=0, vmax=1)
    ax_a.set_xticks([])
    ax_a.set_yticks([])
    ax_a.set_title("$A$\nsparse adjacency", fontsize=13.5, color=TUM_BLACK, pad=4)
    for spine in ax_a.spines.values():
        spine.set_edgecolor(TUM_BLACK)
        spine.set_linewidth(1.0)

    # Explicit Matrix Legend directly under matrix A
    ax_a.text(
        0.5, -0.22,
        r"■ $A_{ij}=1$ (edge)   □ $A_{ij}=0$ (no edge)",
        transform=ax_a.transAxes, ha="center", va="top",
        fontsize=11, color=TUM_BLACK, fontweight="bold",
    )

    # --- Panel: brain-shaped attributed graph -------------------------------
    ax_g = fig.add_subplot(gs[:, 3])
    ax_g.set_xlim(-2.3, 2.3)
    ax_g.set_ylim(-1.5, 1.5)
    ax_g.axis("off")
    ax_g.set_aspect("equal")

    left_poly = brain_silhouette(-0.95, 0.0, 1.05, 1.15, seed=11)
    right_poly = brain_silhouette(0.95, 0.0, 1.05, 1.15, seed=12)

    n_left, n_right = 85, 85
    left_pts = sample_in_polygon(left_poly, n_left, seed=21)
    right_pts = sample_in_polygon(right_poly, n_right, seed=22)
    pts = np.vstack([left_pts, right_pts])
    n_nodes = len(pts)

    # feature value per node: warm on the left lobe, cool on the right, plus noise --
    # schematic stand-in for the two-block structure shown in the FC matrix.
    lobe_bias = np.concatenate([np.full(n_left, 0.55), np.full(n_right, -0.55)])
    node_val = np.clip(lobe_bias + rng.normal(0, 0.35, n_nodes), -1, 1)

    # k-NN edges among the sampled points, for the dense light-grey web
    dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    np.fill_diagonal(dists, np.inf)
    k_graph = 5
    edge_idx = np.argsort(dists, axis=1)[:, :k_graph]
    segs = []
    for i in range(n_nodes):
        for j in edge_idx[i]:
            segs.append([pts[i], pts[j]])
    ax_g.add_collection(LineCollection(segs, colors=TUM_GREY, linewidths=0.5, alpha=0.6, zorder=1))

    ax_g.scatter(
        pts[:, 0], pts[:, 1], c=node_val, cmap=TUM_DIVERGING, vmin=-1, vmax=1,
        s=42, edgecolors=TUM_WHITE, linewidths=0.5, zorder=2,
    )

    # highlighted node + radiating spokes to its retained neighbours
    hi = int(np.argmin(pts[:, 0] ** 2 + (pts[:, 1] - 0.55) ** 2))  # a node near the upper-left lobe
    hi_neighbors = edge_idx[hi]
    spoke_segs = [[pts[hi], pts[j]] for j in hi_neighbors]
    ax_g.add_collection(LineCollection(spoke_segs, colors=TUM_ORANGE, linewidths=1.3, alpha=0.9, zorder=3))
    ax_g.scatter(
        [pts[hi, 0]], [pts[hi, 1]], c=[node_val[hi]], cmap=TUM_DIVERGING, vmin=-1, vmax=1,
        s=150, edgecolors=TUM_ORANGE, linewidths=2.2, zorder=4,
    )

    # arrow: node-feature strip -> highlighted node
    ax_g.annotate(
        "",
        xy=(pts[hi, 0], pts[hi, 1]), xycoords=ax_g.transData,
        xytext=(1.0, 0.5), textcoords=ax_x.transAxes,
        arrowprops=dict(arrowstyle="-|>", color=TUM_ORANGE, lw=2.0, shrinkA=2, shrinkB=8),
    )

    ax_g.text(
        0.5, 1.10, "$\\mathcal{G} = (V, A, X)$", transform=ax_g.transAxes, ha="center", va="bottom",
        fontsize=15, color=TUM_BLACK, fontweight="bold",
    )
    ax_g.text(
        0.5, -0.02,
        "$|V| = 200$,  $x_i \\in \\mathbb{R}^{200}$\nup to 16 edges per node",
        transform=ax_g.transAxes, ha="center", va="top", fontsize=12, color=TUM_TEXT_GREY,
        linespacing=1.4, path_effects=HALO,
    )

    save_slide_figure(fig, OUT, "graph_construction_input")
    plt.close(fig)


if __name__ == "__main__":
    build()
    print("wrote", OUT / "graph_construction_input.png")
