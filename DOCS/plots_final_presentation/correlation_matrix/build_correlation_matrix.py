"""build_correlation_matrix.py — Schaefer-200 Functional Connectivity Presentation Figures.

Generates the actual resting-state fMRI Schaefer-200 functional connectivity matrices
and educational ordering comparison figures for the defense slide deck, compliant with
`.agents/rules/plots-presentation.md` and `.agents/rules/plots.md` (Part 8 anti-occlusion).

Key conceptual points illustrated:
  1. FC clusters along the diagonal are NOT an artifact of the matrix being 200x200;
     they are an emergent property of biological functional coupling aligned with
     atlas ordering.
  2. Diagonal elements (R_ii = 1) represent self-correlation, not functional clusters;
     under Fisher z-transformation Z = atanh(R), the infinite diagonal is masked (set to 0/NaN).
  3. The real Schaefer-200 FC matrix contains continuous gradual variations and cross-hemispheric
     homology, not artificially partitioned uniform blocks.
  4. Permuting ROI ordering completely scatters diagonal blocks into diffuse noise, proving
     that block appearance reflects parcel indexing.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

# Setup path for tum_plotstyle
REPO_ROOT = Path(__file__).resolve().parents[3]
PRESENTATION_DIR = REPO_ROOT / "DOCS" / "plots_final_presentation"
sys.path.insert(0, str(PRESENTATION_DIR))

from tum_plotstyle import (  # noqa: E402
    HALO,
    TEXT_BBOX,
    TUM_BLACK,
    TUM_BLUE,
    TUM_BLUE_DARK,
    TUM_BLUE_DARKER,
    TUM_GREY,
    TUM_ORANGE,
    TUM_TEXT_GREY,
    TUM_WHITE,
    apply_style,
    save_slide_figure,
    slide_fig,
)

OUT = Path(__file__).resolve().parent

# Apply TUM presentation typography and layout rules
apply_style()

# TUM corporate diverging colormap for signed connectivity
TUM_DIVERGING = LinearSegmentedColormap.from_list(
    "tum_diverging", [TUM_BLUE_DARKER, TUM_WHITE, TUM_ORANGE], N=256
)

# Canonical Schaefer-200 / Yeo 7-network definitions
NETWORK_ORDER: list[str] = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
NETWORK_COLORS: dict[str, str] = {
    "Vis": "#781286",       # Purple (Yeo standard)
    "SomMot": "#4682B4",    # Steel Blue (Yeo standard)
    "DorsAttn": "#00760E",  # Green (Yeo standard)
    "SalVentAttn": "#C43AFA",# Violet (Yeo standard)
    "Limbic": "#DCF8A4",    # Cream / Pale Lime (Yeo standard)
    "Cont": "#E69422",      # Orange (Yeo standard)
    "Default": "#CD3E4E",   # Red / Brick (Yeo standard)
}
NETWORK_FULL_NAMES: dict[str, str] = {
    "Vis": "Visual",
    "SomMot": "Somatomotor",
    "DorsAttn": "Dorsal Attention",
    "SalVentAttn": "Salience / Ventral Attn",
    "Limbic": "Limbic",
    "Cont": "Control / Frontoparietal",
    "Default": "Default Mode (DMN)",
}

NET_CMAP = ListedColormap([NETWORK_COLORS[n] for n in NETWORK_ORDER])
HEMI_CMAP = ListedColormap([TUM_BLUE, TUM_ORANGE])


# --------------------------------------------------------------------------- #
# Data Ingestion Helpers
# --------------------------------------------------------------------------- #
def load_atlas() -> list[dict]:
    atlas_path = REPO_ROOT / "DASHBOARD" / "app" / "static" / "data" / "schaefer_200_coords.json"
    if not atlas_path.is_file():
        raise FileNotFoundError(f"Atlas not found: {atlas_path}")
    with open(atlas_path) as f:
        data = json.load(f)
    return data["rois"] if isinstance(data, dict) and "rois" in data else data


def load_delcode_matrices(max_scans: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Load an exemplary subject FC matrix and compute group-average matrix."""
    matrix_dir = REPO_ROOT / "DATA" / "DELCODE" / "__fc_wholebrain_sch200_flat__" / "matrices"
    files = sorted(matrix_dir.glob("*_whole_brain_correlation_matrix.npz"))
    if not files:
        raise FileNotFoundError(f"No correlation matrices found in {matrix_dir}")

    # Exemplary single participant scan
    subject_raw = np.load(files[0])["array"]

    # Group average across baseline participants
    n_load = min(max_scans, len(files))
    accum = np.zeros((200, 200), dtype=np.float64)
    for f in files[:n_load]:
        accum += np.load(f)["array"]
    group_raw = accum / n_load

    return subject_raw, group_raw


def to_fisher_z(corr_mat: np.ndarray) -> np.ndarray:
    """Compute Fisher z-transformation Z = arctanh(R) and mask infinite diagonal."""
    c = np.clip(corr_mat.copy(), -0.999, 0.999)
    z = np.arctanh(c)
    np.fill_diagonal(z, np.nan)
    return z


# --------------------------------------------------------------------------- #
# Exact Physical Geometry Helper for Matrices and Ribbons
# --------------------------------------------------------------------------- #
def add_matrix_with_ribbons(
    fig: plt.Figure,
    fig_w: float,
    fig_h: float,
    left_inch: float,
    bot_inch: float,
    size_inch: float,
    mat: np.ndarray,
    net_indices: np.ndarray,
    hemis: np.ndarray | None = None,
    vmin: float = -0.6,
    vmax: float = 0.6,
    show_boundaries: bool = True,
    boundaries: Sequence[int] | None = None,
    cmap: LinearSegmentedColormap = TUM_DIVERGING,
    ribbon_thick_inch: float = 0.08,
    gap_inch: float = 0.02,
):
    """Adds a physically square matrix axes with pixel-aligned top and left ribbons."""
    left = left_inch / fig_w
    bot = bot_inch / fig_h
    w = size_inch / fig_w
    h = size_inch / fig_h

    r_thick_h = ribbon_thick_inch / fig_h
    r_thick_w = ribbon_thick_inch / fig_w
    g_h = gap_inch / fig_h
    g_w = gap_inch / fig_w

    # 1. Main Matrix Axes
    ax_mat = fig.add_axes([left, bot, w, h])
    im = ax_mat.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal", origin="upper")
    ax_mat.set_xlim(-0.5, 199.5)
    ax_mat.set_ylim(199.5, -0.5)
    ax_mat.set_xticks([])
    ax_mat.set_yticks([])
    for s in ax_mat.spines.values():
        s.set_edgecolor(TUM_BLACK)
        s.set_linewidth(1.0)

    # Subtle boundary lines
    if show_boundaries and boundaries is not None:
        for b in boundaries[1:-1]:
            lw = 1.0 if b == 100 else 0.4
            color = TUM_BLACK if b == 100 else TUM_TEXT_GREY
            alpha = 0.85 if b == 100 else 0.35
            ax_mat.axvline(b - 0.5, color=color, lw=lw, alpha=alpha, zorder=3)
            ax_mat.axhline(b - 0.5, color=color, lw=lw, alpha=alpha, zorder=3)

    # 2. Top Network Ribbon
    top_net_y = bot + h + g_h
    ax_top_net = fig.add_axes([left, top_net_y, w, r_thick_h])
    ax_top_net.imshow(net_indices[None, :], cmap=NET_CMAP, vmin=0, vmax=6, aspect="auto")
    ax_top_net.set_xlim(-0.5, 199.5)
    ax_top_net.axis("off")

    # 3. Left Network Ribbon
    left_net_x = left - g_w - r_thick_w
    ax_left_net = fig.add_axes([left_net_x, bot, r_thick_w, h])
    ax_left_net.imshow(net_indices[:, None], cmap=NET_CMAP, vmin=0, vmax=6, aspect="auto")
    ax_left_net.set_ylim(199.5, -0.5)
    ax_left_net.axis("off")

    # 4. Optional Hemisphere Ribbons
    if hemis is not None:
        top_hemi_y = top_net_y + r_thick_h + g_h
        ax_top_hemi = fig.add_axes([left, top_hemi_y, w, r_thick_h])
        ax_top_hemi.imshow(hemis[None, :], cmap=HEMI_CMAP, vmin=0, vmax=1, aspect="auto")
        ax_top_hemi.set_xlim(-0.5, 199.5)
        ax_top_hemi.axis("off")
        ax_top_hemi.text(50, 0, "LH (100 ROIs)", ha="center", va="center", fontsize=9.5, color=TUM_WHITE, fontweight="bold")
        ax_top_hemi.text(150, 0, "RH (100 ROIs)", ha="center", va="center", fontsize=9.5, color=TUM_WHITE, fontweight="bold")

        left_hemi_x = left_net_x - g_w - r_thick_w
        ax_left_hemi = fig.add_axes([left_hemi_x, bot, r_thick_w, h])
        ax_left_hemi.imshow(hemis[:, None], cmap=HEMI_CMAP, vmin=0, vmax=1, aspect="auto")
        ax_left_hemi.set_ylim(199.5, -0.5)
        ax_left_hemi.axis("off")
        ax_left_hemi.text(0, 50, "LH", ha="center", va="center", fontsize=9.5, color=TUM_WHITE, fontweight="bold", rotation=90)
        ax_left_hemi.text(0, 150, "RH", ha="center", va="center", fontsize=9.5, color=TUM_WHITE, fontweight="bold", rotation=90)

    return ax_mat, im


# --------------------------------------------------------------------------- #
# Figure Builders
# --------------------------------------------------------------------------- #
def build_figure_canonical(atlas: list[dict], group_z: np.ndarray) -> None:
    """Figure 1: Full-slide canonical Schaefer-200 matrix with network legend and statistics."""
    W, H = 9.31, 3.39
    fig = plt.figure(figsize=(W, H), constrained_layout=False)

    net_to_idx = {net: i for i, net in enumerate(NETWORK_ORDER)}
    roi_net_indices = np.array([net_to_idx[r["network"]] for r in atlas])
    roi_hemis = np.array([0 if r["hemisphere"] == "LH" else 1 for r in atlas])

    net_boundaries = [0]
    for i in range(1, len(atlas)):
        if atlas[i]["network"] != atlas[i - 1]["network"] or atlas[i]["hemisphere"] != atlas[i - 1]["hemisphere"]:
            net_boundaries.append(i)
    net_boundaries.append(200)

    left_inch = 0.95
    bot_inch = 0.25
    size_inch = 2.45

    ax_mat, im = add_matrix_with_ribbons(
        fig, W, H, left_inch, bot_inch, size_inch,
        group_z, roi_net_indices, hemis=roi_hemis,
        vmin=-0.6, vmax=0.6, show_boundaries=True, boundaries=net_boundaries,
    )

    # Colorbar
    cbar_left = (left_inch + size_inch + 0.15) / W
    cbar_w = 0.14 / W
    cbar_bot = bot_inch / H
    cbar_h = size_inch / H
    cax = fig.add_axes([cbar_left, cbar_bot, cbar_w, cbar_h])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Fisher $z$", fontsize=12, color=TUM_BLACK, labelpad=10)
    cb.ax.tick_params(labelsize=11)

    # Legend & Details on Right
    right_left = (left_inch + size_inch + 0.65) / W
    right_w = 1.0 - right_left - 0.02
    ax_right = fig.add_axes([right_left, 0.04, right_w, 0.92])
    ax_right.axis("off")

    ax_right.text(
        0.0, 0.98, "Schaefer-200 Functional Connectivity",
        fontsize=14, fontweight="bold", color=TUM_BLACK, va="top"
    )
    ax_right.text(
        0.0, 0.88, "$Z_{ij} = \\operatorname{atanh}(R_{ij})$,  diagonal masked ($R_{ii}=1 \\rightarrow Z_{ii}=0$)",
        fontsize=11.5, color=TUM_TEXT_GREY, va="top"
    )

    y_cursor = 0.77
    ax_right.text(0.0, y_cursor, "Yeo 7 Large-Scale Functional Networks:", fontsize=12, fontweight="bold", color=TUM_BLACK, va="top")
    y_cursor -= 0.065

    for net in NETWORK_ORDER:
        color = NETWORK_COLORS[net]
        full_name = NETWORK_FULL_NAMES[net]
        count = sum(1 for r in atlas if r["network"] == net)

        ax_right.add_patch(
            plt.Rectangle((0.01, y_cursor - 0.032), 0.035, 0.038, facecolor=color, edgecolor="none", transform=ax_right.transAxes)
        )
        ax_right.text(0.065, y_cursor - 0.013, f"{full_name} ({net})", fontsize=11, color=TUM_BLACK, va="center")
        ax_right.text(0.85, y_cursor - 0.013, f"{count} ROIs", fontsize=11, color=TUM_TEXT_GREY, va="center", ha="right")
        y_cursor -= 0.058

    y_cursor -= 0.02
    ax_right.text(
        0.0, y_cursor,
        "• Diagonal blocks emerge from ROI ordering by network\n"
        "• Off-diagonal quadrants show cross-hemispheric homology\n"
        "• Continuous gradual variations reflect dense BOLD coupling",
        fontsize=10.5, color=TUM_TEXT_GREY, va="top", linespacing=1.35
    )

    save_slide_figure(fig, OUT, "fc_matrix_canonical")
    plt.close(fig)
    print("  -> Wrote fc_matrix_canonical (.pdf, .svg, .png)")


def build_figure_ordering_comparison(atlas: list[dict], group_z: np.ndarray) -> None:
    """Figure 2: 2-panel comparison showing Standard vs Network-Grouped atlas ordering."""
    W, H = 9.31, 3.39
    fig = plt.figure(figsize=(W, H), constrained_layout=False)

    net_to_idx = {net: i for i, net in enumerate(NETWORK_ORDER)}
    roi_net_indices = np.array([net_to_idx[r["network"]] for r in atlas])

    net_boundaries = [0]
    for i in range(1, len(atlas)):
        if atlas[i]["network"] != atlas[i - 1]["network"] or atlas[i]["hemisphere"] != atlas[i - 1]["hemisphere"]:
            net_boundaries.append(i)
    net_boundaries.append(200)

    # 1. Standard atlas order
    z_standard = group_z.copy()

    # 2. Network-ordered (LH + RH merged per network)
    sort_by_network = np.argsort([net_to_idx[r["network"]] for r in atlas])
    z_network_ordered = group_z[np.ix_(sort_by_network, sort_by_network)]
    net_indices_ordered = roi_net_indices[sort_by_network]
    net_counts = [sum(1 for r in atlas if r["network"] == net) for net in NETWORK_ORDER]
    net_ordered_boundaries = np.cumsum([0] + net_counts)

    size_inch = 2.45
    bot_inch = 0.22

    panels = [
        ("A. Standard Schaefer-200 Order\n(LH 100 ROIs, RH 100 ROIs)", z_standard, roi_net_indices, net_boundaries, 1.15),
        ("B. Grouped by 7 Networks\n(LH + RH merged per network)", z_network_ordered, net_indices_ordered, net_ordered_boundaries, 5.00),
    ]

    last_im = None
    for title, mat, net_arr, bounds, left_in in panels:
        ax_m, im = add_matrix_with_ribbons(
            fig, W, H, left_in, bot_inch, size_inch,
            mat, net_arr, hemis=None, vmin=-0.6, vmax=0.6,
            show_boundaries=(bounds is not None), boundaries=bounds,
            ribbon_thick_inch=0.08, gap_inch=0.02,
        )
        last_im = im
        ax_m.text(
            0.5, 1.15, title, transform=ax_m.transAxes, ha="center", va="bottom",
            fontsize=12, fontweight="bold", color=TUM_BLACK, linespacing=1.2
        )

    # Shared colorbar on the right of Panel B
    cbar_left = 7.75 / W
    cbar_w = 0.14 / W
    cbar_bot = bot_inch / H
    cbar_h = size_inch / H
    cax = fig.add_axes([cbar_left, cbar_bot, cbar_w, cbar_h])
    cb = fig.colorbar(last_im, cax=cax)
    cb.set_label("Fisher $z$", fontsize=12, color=TUM_BLACK, labelpad=10)
    cb.ax.tick_params(labelsize=11)

    save_slide_figure(fig, OUT, "fc_matrix_ordered_comparison")
    plt.close(fig)
    print("  -> Wrote fc_matrix_ordered_comparison (.pdf, .svg, .png)")


def build_figure_subject_vs_group(atlas: list[dict], subject_z: np.ndarray, group_z: np.ndarray) -> None:
    """Figure 3: Single participant scan vs Group-average FC matrix."""
    W, H = 9.31, 3.39
    fig = plt.figure(figsize=(W, H), constrained_layout=False)

    net_to_idx = {net: i for i, net in enumerate(NETWORK_ORDER)}
    roi_net_indices = np.array([net_to_idx[r["network"]] for r in atlas])
    roi_hemis = np.array([0 if r["hemisphere"] == "LH" else 1 for r in atlas])

    net_boundaries = [0]
    for i in range(1, len(atlas)):
        if atlas[i]["network"] != atlas[i - 1]["network"] or atlas[i]["hemisphere"] != atlas[i - 1]["hemisphere"]:
            net_boundaries.append(i)
    net_boundaries.append(200)

    size_inch = 2.35
    bot_inch = 0.22

    panels = [
        ("A. Single Participant Scan (DELCODE Baseline)\nSubject-level biological variability & noise", subject_z, 0.85),
        ("B. Group-Average FC Matrix ($N=50$ Scans)\nCanonical topology with gradual continuous coupling", group_z, 4.95),
    ]

    last_im = None
    for title, mat, left_in in panels:
        ax_m, im = add_matrix_with_ribbons(
            fig, W, H, left_in, bot_inch, size_inch,
            mat, roi_net_indices, hemis=roi_hemis, vmin=-0.7, vmax=0.7,
            show_boundaries=True, boundaries=net_boundaries,
            ribbon_thick_inch=0.07, gap_inch=0.015,
        )
        last_im = im
        ax_m.text(
            0.5, 1.15, title, transform=ax_m.transAxes, ha="center", va="bottom",
            fontsize=11.5, fontweight="bold", color=TUM_BLACK, linespacing=1.2
        )

    # Colorbar
    cbar_left = 8.45 / W
    cbar_w = 0.12 / W
    cbar_bot = bot_inch / H
    cbar_h = size_inch / H
    cax = fig.add_axes([cbar_left, cbar_bot, cbar_w, cbar_h])
    cb = fig.colorbar(last_im, cax=cax)
    cb.set_label("Fisher $z$", fontsize=11, color=TUM_BLACK, labelpad=8)
    cb.ax.tick_params(labelsize=10)

    save_slide_figure(fig, OUT, "fc_matrix_subject_vs_group")
    plt.close(fig)
    print("  -> Wrote fc_matrix_subject_vs_group (.pdf, .svg, .png)")


def build_figure_standalone(atlas: list[dict], group_z: np.ndarray) -> None:
    """Figure 4: Standalone slide asset sized to half-slide placeholder (4.57 x 3.39 in)."""
    W, H = 4.57, 3.39
    fig = plt.figure(figsize=(W, H), constrained_layout=False)

    net_to_idx = {net: i for i, net in enumerate(NETWORK_ORDER)}
    roi_net_indices = np.array([net_to_idx[r["network"]] for r in atlas])
    roi_hemis = np.array([0 if r["hemisphere"] == "LH" else 1 for r in atlas])

    net_boundaries = [0]
    for i in range(1, len(atlas)):
        if atlas[i]["network"] != atlas[i - 1]["network"] or atlas[i]["hemisphere"] != atlas[i - 1]["hemisphere"]:
            net_boundaries.append(i)
    net_boundaries.append(200)

    left_inch = 0.70
    bot_inch = 0.25
    size_inch = 2.45

    ax_mat, im = add_matrix_with_ribbons(
        fig, W, H, left_inch, bot_inch, size_inch,
        group_z, roi_net_indices, hemis=roi_hemis,
        vmin=-0.6, vmax=0.6, show_boundaries=True, boundaries=net_boundaries,
    )

    cbar_left = (left_inch + size_inch + 0.14) / W
    cbar_w = 0.14 / W
    cbar_bot = bot_inch / H
    cbar_h = size_inch / H
    cax = fig.add_axes([cbar_left, cbar_bot, cbar_w, cbar_h])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Fisher $z$", fontsize=11, color=TUM_BLACK, labelpad=8)
    cb.ax.tick_params(labelsize=10)

    save_slide_figure(fig, OUT, "fc_matrix_standalone")
    plt.close(fig)
    print("  -> Wrote fc_matrix_standalone (.pdf, .svg, .png)")


# --------------------------------------------------------------------------- #
# Main Entrypoint
# --------------------------------------------------------------------------- #
def main() -> None:
    print("Loading Schaefer-200 atlas and DELCODE FC matrices...")
    atlas = load_atlas()
    subject_raw, group_raw = load_delcode_matrices(max_scans=50)

    subject_z = to_fisher_z(subject_raw)
    group_z = to_fisher_z(group_raw)

    print(f"Loaded {len(atlas)} ROIs across {len(NETWORK_ORDER)} Yeo networks.")
    print(f"Group average matrix range: [{np.nanmin(group_z):.3f}, {np.nanmax(group_z):.3f}]")

    print("\nRendering presentation figures:")
    build_figure_canonical(atlas, group_z)
    build_figure_ordering_comparison(atlas, group_z)
    build_figure_subject_vs_group(atlas, subject_z, group_z)
    build_figure_standalone(atlas, group_z)
    print("\nAll figures generated successfully in:", OUT)


if __name__ == "__main__":
    main()
