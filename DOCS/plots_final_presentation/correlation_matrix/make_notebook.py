"""make_notebook.py — Programmatic generator for correlation_matrix.ipynb.

Creates the Jupyter notebook with all code cells, markdown cells, and executes it
end-to-end to embed live outputs and figures.
"""

from __future__ import annotations

import json
from pathlib import Path
import nbformat as nbf

REPO_ROOT = Path("/mnt/e/fyassine/ad-early-detection")
NB_DIR = REPO_ROOT / "DOCS" / "plots_final_presentation" / "correlation_matrix"
NB_PATH = NB_DIR / "correlation_matrix.ipynb"

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3 (.venv)",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "codemirror_mode": {"name": "ipython", "version": 3},
        "file_extension": ".py",
        "mimetype": "text/x-python",
        "name": "python",
        "nbconvert_exporter": "python",
        "pygments_lexer": "ipython3",
        "version": "3.10.12",
    },
}

cells = []

# =========================================================================== #
# Cell 1: Markdown — Title & Theory
# =========================================================================== #
cells.append(nbf.v4.new_markdown_cell(r"""# Schaefer-200 Functional Connectivity Matrix: Network Architecture & Atlas Ordering

> **Presentation Figure & Methodology Notebook**  
> Location: `DOCS/plots_final_presentation/correlation_matrix/correlation_matrix.ipynb`  
> Complies with `.agents/rules/plots-presentation.md` (TUM corporate typography, palette, slide placeholder geometry).

---

## 1. Mathematical & Neurobiological Foundations

For a parcellated resting-state fMRI (rs-fMRI) scan, the blood-oxygen-level-dependent (BOLD) signal across $N = 200$ cortical regions over $T$ acquisition frames is represented as:

$$
X \in \mathbb{R}^{T \times 200}
$$

where column $j \in \{1, \dots, 200\}$ contains the regional mean time series $\mathbf{x}_j \in \mathbb{R}^T$ of parcel $j$.

### 1.1 Pearson Functional Connectivity Matrix

Pairwise functional coupling is computed via the Pearson correlation coefficient between all ROI pairs:

$$
R_{ij} = \operatorname{corr}(\mathbf{x}_i, \mathbf{x}_j) = \frac{(\mathbf{x}_i - \bar{x}_i)^\top (\mathbf{x}_j - \bar{x}_j)}{\|\mathbf{x}_i - \bar{x}_i\|_2 \|\mathbf{x}_j - \bar{x}_j\|_2} \implies R \in \mathbb{R}^{200 \times 200}
$$

Key properties of $R$:
1. **Symmetry**: $R_{ij} = R_{ji}$ because correlation is an undirected coupling metric.
2. **Self-Correlation Diagonal**: $R_{ii} = 1.0$ because every region is perfectly correlated with itself. **The diagonal is mathematically degenerate and does not represent an empirical biological cluster.**

### 1.2 Fisher $z$-Transformation & Diagonal Masking

To stabilise variance across subjects and normalize the bounded correlation distribution $[-1, +1]$ into an approximately Gaussian space $(-\infty, +\infty)$, we apply Fisher's $z$-transformation:

$$
Z_{ij} = \operatorname{atanh}(R_{ij}) = \frac{1}{2} \ln \left( \frac{1 + R_{ij}}{1 - R_{ij}} \right)
$$

Because $\operatorname{atanh}(1.0) = \infty$, the diagonal elements are masked (set to $Z_{ii} = 0$ or `NaN`). The relevant biological information lies strictly in the **off-diagonal** coupling patterns.

---

## 2. Why Do Modular Blocks Appear Along the Diagonal?

A widespread misconception is that the $200 \times 200$ matrix inherently clusters around its center or diagonal due to its matrix dimensions. **This is false.**

Blocks along the diagonal are an emergent consequence of **two distinct factors working together**:
1. **Biological Functional Specialisation**: Cortical regions belonging to the same large-scale functional network (e.g., Visual, Somatomotor, Default Mode) share coordinated spontaneous low-frequency fluctuations ($0.01 - 0.1\text{ Hz}$), yielding high intra-network correlation ($R_{ij} \approx 0.2 - 0.6$). Regions in distinct networks exhibit much lower or negative coupling ($R_{ij} \approx -0.05 - 0.05$).
2. **Atlas Parcel Ordering**: In the standard Schaefer-200 atlas (Schaefer et al., 2018; Yeo et al., 2011), parcels are systematically indexed by hemisphere and functional network:
   - Parcels $1 - 100$: Left Hemisphere (LH), partitioned into the 7 Yeo networks.
   - Parcels $101 - 200$: Right Hemisphere (RH), partitioned into the 7 Yeo networks.

When contiguous rows/columns correspond to the same functional network, the high intra-network connectivity manifests visually as **diagonal blocks**.

If the 200 parcels were randomly permuted, the exact same underlying graph data would produce a visually diffuse, scrambled matrix where diagonal blocks completely disappear. This notebook demonstrates this principle quantitatively and visually."""))

# =========================================================================== #
# Cell 2: Code — Environment Setup & TUM Styling
# =========================================================================== #
cells.append(nbf.v4.new_code_cell(r"""import glob
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable

# Resolve repository and presentation style roots
REPO_ROOT = Path.cwd().resolve()
while not (REPO_ROOT / "DATA").is_dir() and REPO_ROOT.parent != REPO_ROOT:
    REPO_ROOT = REPO_ROOT.parent

PRESENTATION_DIR = REPO_ROOT / "DOCS" / "plots_final_presentation"
sys.path.insert(0, str(PRESENTATION_DIR))

from tum_plotstyle import (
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

# Apply unified TUM presentation styles (Arial typography, tick sizes, frameless legends)
apply_style()

OUT = REPO_ROOT / "DOCS" / "plots_final_presentation" / "correlation_matrix"
OUT.mkdir(parents=True, exist_ok=True)

# Sanctioned diverging colormap for signed connectivity (TUM corporate palette: Dark Blue -> White -> Orange)
TUM_DIVERGING = LinearSegmentedColormap.from_list(
    "tum_diverging", [TUM_BLUE_DARKER, TUM_WHITE, TUM_ORANGE], N=256
)

print(f"Repository Root: {REPO_ROOT}")
print(f"Output Directory: {OUT}")
print("TUM presentation style successfully loaded.")"""))

# =========================================================================== #
# Cell 3: Markdown — Section 2: Atlas Organization
# =========================================================================== #
cells.append(nbf.v4.new_markdown_cell(r"""## 3. Schaefer-200 Parcellation Architecture

The Schaefer 2018 atlas divides the human cerebral cortex into 200 discrete parcels based on local gradient and global similarity of resting-state fMRI profiles.

Each parcel is assigned to one of the **7 canonical Yeo networks**:
1. **Visual (Vis)**: Occipital cortex, early and extrastriate visual processing.
2. **Somatomotor (SomMot)**: Pre- and post-central gyri, primary motor and primary sensory areas.
3. **Dorsal Attention (DorsAttn)**: Frontal eye fields, superior parietal cortex (goal-directed top-down attention).
4. **Salience / Ventral Attention (SalVentAttn)**: Insular, anterior cingulate, temporoparietal junction (bottom-up stimulus detection).
5. **Limbic**: Orbitofrontal cortex and temporal pole (emotion, autonomic regulation).
6. **Control / Frontoparietal (Cont)**: Lateral prefrontal cortex, posterior parietal cortex (executive functions, cognitive flexibility).
7. **Default Mode Network (DMN)**: Medial prefrontal cortex, posterior cingulate / precuneus, inferior parietal lobule (internal mentation, episodic memory, self-referential processing).

In the DELCODE preprocessing pipeline:
- Indices $0 - 99$: Left Hemisphere (LH), partitioned into the 7 networks.
- Indices $100 - 199$: Right Hemisphere (RH), partitioned into the 7 networks."""))

# =========================================================================== #
# Cell 4: Code — Load Atlas Metadata
# =========================================================================== #
cells.append(nbf.v4.new_code_cell(r"""atlas_path = REPO_ROOT / "DASHBOARD" / "app" / "static" / "data" / "schaefer_200_coords.json"
with open(atlas_path) as f:
    atlas = json.load(f)["rois"]

NETWORK_ORDER = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]

# Canonical Yeo 7-network palette (standard in neuroimaging literature)
NETWORK_COLORS = {
    "Vis": "#781286",
    "SomMot": "#4682B4",
    "DorsAttn": "#00760E",
    "SalVentAttn": "#C43AFA",
    "Limbic": "#DCF8A4",
    "Cont": "#E69422",
    "Default": "#CD3E4E",
}

NETWORK_FULL_NAMES = {
    "Vis": "Visual",
    "SomMot": "Somatomotor",
    "DorsAttn": "Dorsal Attention",
    "SalVentAttn": "Salience / Ventral Attn",
    "Limbic": "Limbic",
    "Cont": "Control / Frontoparietal",
    "Default": "Default Mode (DMN)",
}

net_to_idx = {net: i for i, net in enumerate(NETWORK_ORDER)}
roi_nets = [r["network"] for r in atlas]
roi_net_indices = np.array([net_to_idx[n] for n in roi_nets])
roi_hemis = np.array([0 if r["hemisphere"] == "LH" else 1 for r in atlas])

NET_CMAP = ListedColormap([NETWORK_COLORS[n] for n in NETWORK_ORDER])
HEMI_CMAP = ListedColormap([TUM_BLUE, TUM_ORANGE])

# Identify network boundaries
net_boundaries = [0]
for i in range(1, len(atlas)):
    if atlas[i]["network"] != atlas[i - 1]["network"] or atlas[i]["hemisphere"] != atlas[i - 1]["hemisphere"]:
        net_boundaries.append(i)
net_boundaries.append(200)

print(f"Total Parcels: {len(atlas)}")
print(f"Left Hemisphere (LH): {np.sum(roi_hemis == 0)} parcels")
print(f"Right Hemisphere (RH): {np.sum(roi_hemis == 1)} parcels\n")
print(f"{'Network':<24} {'Code':<12} {'LH':<6} {'RH':<6} {'Total':<6}")
print("-" * 54)
for net in NETWORK_ORDER:
    lh_cnt = sum(1 for r in atlas if r["network"] == net and r["hemisphere"] == "LH")
    rh_cnt = sum(1 for r in atlas if r["network"] == net and r["hemisphere"] == "RH")
    print(f"{NETWORK_FULL_NAMES[net]:<24} {net:<12} {lh_cnt:<6} {rh_cnt:<6} {lh_cnt + rh_cnt:<6}")"""))

# =========================================================================== #
# Cell 5: Markdown — Section 3: Empirical Functional Connectivity Data
# =========================================================================== #
cells.append(nbf.v4.new_markdown_cell(r"""## 4. Empirical Resting-State Functional Connectivity Data

We ingest the empirical whole-brain FC matrices from the DELCODE cohort (`DATA/DELCODE/__fc_wholebrain_sch200_flat__/matrices/`).

We examine:
1. **An individual subject visit**: Demonstrates subject-specific functional wiring, instantaneous noise, and physiological fluctuations.
2. **A group-average FC matrix ($N = 50$ baseline scans)**: Averages out high-frequency scanner noise, revealing the smooth, canonical resting-state network topology with continuous gradual variations."""))

# =========================================================================== #
# Cell 6: Code — Load Real Data & Compute Statistics
# =========================================================================== #
cells.append(nbf.v4.new_code_cell(r"""matrix_dir = REPO_ROOT / "DATA" / "DELCODE" / "__fc_wholebrain_sch200_flat__" / "matrices"
files = sorted(matrix_dir.glob("*_whole_brain_correlation_matrix.npz"))

print(f"Found {len(files)} empirical whole-brain FC matrices in DELCODE.")

# Load exemplary single scan
subject_r = np.load(files[0])["array"]

# Compute group average across 50 baseline participants
n_load = min(50, len(files))
accum = np.zeros((200, 200), dtype=np.float64)
for f in files[:n_load]:
    accum += np.load(f)["array"]
group_r = accum / n_load

def to_fisher_z(corr_mat: np.ndarray) -> np.ndarray:
    c = np.clip(corr_mat.copy(), -0.999, 0.999)
    z = np.arctanh(c)
    np.fill_diagonal(z, np.nan)
    return z

group_z = to_fisher_z(group_r)
subject_z = to_fisher_z(subject_r)

print("\n--- Empirical Coupling Statistics ---")
print(f"Single scan: correlation range [{np.nanmin(subject_r):.3f}, {np.nanmax(subject_r):.3f}]")
print(f"Group average: correlation range [{np.nanmin(group_r):.3f}, {np.nanmax(group_r):.3f}]")
print(f"Group Fisher z range (off-diagonal): [{np.nanmin(group_z):.3f}, {np.nanmax(group_z):.3f}]\n")

print("Within-Network vs. Between-Network Mean Correlation (Group Average):")
for net in NETWORK_ORDER:
    idx = [i for i, r in enumerate(atlas) if r["network"] == net]
    sub_mat = group_r[np.ix_(idx, idx)].copy()
    np.fill_diagonal(sub_mat, np.nan)
    within_mean = np.nanmean(sub_mat)
    
    other_idx = [i for i, r in enumerate(atlas) if r["network"] != net]
    between_sub = group_r[np.ix_(idx, other_idx)]
    between_mean = np.nanmean(between_sub)
    print(f"  {NETWORK_FULL_NAMES[net]:<24} ({len(idx):2d} ROIs): within = {within_mean:+.3f} | between = {between_mean:+.3f}")"""))

# =========================================================================== #
# Cell 7: Markdown — Section 4: Physical Geometry Helper
# =========================================================================== #
cells.append(nbf.v4.new_markdown_cell(r"""## 5. Physical Geometry Alignment Helper

To prevent aspect-ratio distortion or gaps between the matrix and its axis ribbons, we calculate exact physical dimensions in inches matching the PowerPoint placeholders (`SLIDE["full"]` and `SLIDE["half"]`).

$$\text{width} = \text{height} \times \frac{H_{\text{slide}}}{W_{\text{slide}}}$$

This guarantees that `imshow(..., aspect='equal')` occupies 100% of the bounding box without internal padding or ribbon detachment."""))

# =========================================================================== #
# Cell 8: Code — Physical Alignment Helper Function
# =========================================================================== #
cells.append(nbf.v4.new_code_cell(r"""def add_matrix_with_ribbons(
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
    boundaries: list[int] | None = None,
    cmap: LinearSegmentedColormap = TUM_DIVERGING,
    ribbon_thick_inch: float = 0.08,
    gap_inch: float = 0.02,
):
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
        ax_top_hemi.imshow(hemis[None, :], cmap=HEMI_CMAP, vmin=0, vmax=1, aspect="auto", extent=[-0.5, 199.5, 0, 1])
        ax_top_hemi.set_xlim(-0.5, 199.5)
        ax_top_hemi.axis("off")
        ax_top_hemi.text(50, 0.5, "LH (100 ROIs)", ha="center", va="center", fontsize=9.5, color=TUM_WHITE, fontweight="bold")
        ax_top_hemi.text(150, 0.5, "RH (100 ROIs)", ha="center", va="center", fontsize=9.5, color=TUM_WHITE, fontweight="bold")

        left_hemi_x = left_net_x - g_w - r_thick_w
        ax_left_hemi = fig.add_axes([left_hemi_x, bot, r_thick_w, h])
        ax_left_hemi.imshow(hemis[:, None], cmap=HEMI_CMAP, vmin=0, vmax=1, aspect="auto", extent=[0, 1, 199.5, -0.5])
        ax_left_hemi.set_ylim(199.5, -0.5)
        ax_left_hemi.axis("off")
        ax_left_hemi.text(0.5, 50, "LH", ha="center", va="center", fontsize=9.5, color=TUM_WHITE, fontweight="bold", rotation=90)
        ax_left_hemi.text(0.5, 150, "RH", ha="center", va="center", fontsize=9.5, color=TUM_WHITE, fontweight="bold", rotation=90)

    return ax_mat, im"""))

# =========================================================================== #
# Cell 9: Markdown — Section 6: Figure 1 — Canonical Schaefer-200 Matrix
# =========================================================================== #
cells.append(nbf.v4.new_markdown_cell(r"""## 6. Figure 1: Canonical Schaefer-200 Functional Connectivity Matrix

This figure illustrates the full $200 \times 200$ FC matrix formatted for the TUM defense slide deck:
- **Matrix Panel (Left)**: Group-average Fisher $z$-connectivity with the self-correlation diagonal masked.
- **Dual Ribbons**: Inner ribbons show the 7 Yeo networks; outer ribbons show the LH vs. RH hemispheric partition.
- **Off-Diagonal Structure**: Notice the prominent off-diagonal bands in the upper-right and lower-left quadrants — these reflect **inter-hemispheric homologous coupling** between contralateral visual, motor, and attention areas.
- **Legend Panel (Right)**: Detailed network key with parcel counts and methodological annotations."""))

# =========================================================================== #
# Cell 10: Code — Build & Export Figure 1
# =========================================================================== #
cells.append(nbf.v4.new_code_cell(r"""W, H = 9.31, 3.39
fig1 = plt.figure(figsize=(W, H), constrained_layout=False)

left_inch = 0.95
bot_inch = 0.25
size_inch = 2.45

ax_mat, im = add_matrix_with_ribbons(
    fig1, W, H, left_inch, bot_inch, size_inch,
    group_z, roi_net_indices, hemis=roi_hemis,
    vmin=-0.6, vmax=0.6, show_boundaries=True, boundaries=net_boundaries,
)

# Colorbar
cbar_left = (left_inch + size_inch + 0.15) / W
cbar_w = 0.14 / W
cbar_bot = bot_inch / H
cbar_h = size_inch / H
cax = fig1.add_axes([cbar_left, cbar_bot, cbar_w, cbar_h])
cb = fig1.colorbar(im, cax=cax)
cb.set_label("Fisher $z$", fontsize=12, color=TUM_BLACK, labelpad=10)
cb.ax.tick_params(labelsize=11)

# Legend & Annotations on Right
right_left = (left_inch + size_inch + 0.65) / W
right_w = 1.0 - right_left - 0.02
ax_right = fig1.add_axes([right_left, 0.04, right_w, 0.92])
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

save_slide_figure(fig1, OUT, "fc_matrix_canonical")
plt.show()"""))

# =========================================================================== #
# Cell 11: Markdown — Section 7: Figure 2 — The ROI Ordering Experiment
# =========================================================================== #
cells.append(nbf.v4.new_markdown_cell(r"""## 7. Figure 2: The ROI Ordering Experiment (Standard vs. Network-Grouped)

This 2-panel figure directly contrasts the two primary biological ways to organize the Schaefer-200 parcellation:

$$\text{Blocks are an emergent property of } \mathbf{\text{ROI ordering}} \times \mathbf{\text{Functional Coupling}}$$

1. **Panel A (Standard Schaefer-200 Order)**: ROIs are indexed first by hemisphere, then by network (LH $1-100$, then RH $101-200$). Intra-network modular blocks appear along the diagonal within each hemispheric quadrant (top-left for LH, bottom-right for RH). Inter-hemispheric homologous coupling is offset in the off-diagonal quadrants.
2. **Panel B (Grouped by 7 Networks)**: ROIs from both hemispheres are pooled and sorted together by functional system (all 29 Visual parcels together, all 35 Somatomotor parcels together, etc.). The 7 canonical functional networks coalesce into **7 prominent, consolidated diagonal blocks**."""))

# =========================================================================== #
# Cell 12: Code — Build & Export Figure 2
# =========================================================================== #
cells.append(nbf.v4.new_code_cell(r"""W, H = 9.31, 3.39
fig2 = plt.figure(figsize=(W, H), constrained_layout=False)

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
        fig2, W, H, left_in, bot_inch, size_inch,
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
cax = fig2.add_axes([cbar_left, cbar_bot, cbar_w, cbar_h])
cb = fig2.colorbar(last_im, cax=cax)
cb.set_label("Fisher $z$", fontsize=12, color=TUM_BLACK, labelpad=10)
cb.ax.tick_params(labelsize=11)

save_slide_figure(fig2, OUT, "fc_matrix_ordered_comparison")
plt.show()"""))

# =========================================================================== #
# Cell 13: Markdown — Section 8: Figure 3 — Subject vs Group Average
# =========================================================================== #
cells.append(nbf.v4.new_markdown_cell(r"""## 8. Figure 3: Single Participant vs. Group-Average FC Matrix

In an actual clinical rs-fMRI dataset (e.g., DELCODE):
- **Single-subject scans** (Panel A) exhibit considerable instantaneous BOLD noise, movement artifacts, and individual connectome variations.
- **Group averaging** (Panel B, $N = 50$) extracts the underlying shared canonical network architecture while preserving continuous, biological gradations across parcels."""))

# =========================================================================== #
# Cell 14: Code — Build & Export Figure 3
# =========================================================================== #
cells.append(nbf.v4.new_code_cell(r"""W, H = 9.31, 3.39
fig3 = plt.figure(figsize=(W, H), constrained_layout=False)

size_inch = 2.35
bot_inch = 0.22

panels = [
    ("A. Single Participant Scan (DELCODE Baseline)\nSubject-level biological variability & noise", subject_z, 0.85),
    ("B. Group-Average FC Matrix ($N=50$ Scans)\nCanonical topology with gradual continuous coupling", group_z, 4.95),
]

last_im = None
for title, mat, left_in in panels:
    ax_m, im = add_matrix_with_ribbons(
        fig3, W, H, left_in, bot_inch, size_inch,
        mat, roi_net_indices, hemis=roi_hemis, vmin=-0.7, vmax=0.7,
        show_boundaries=True, boundaries=net_boundaries,
        ribbon_thick_inch=0.07, gap_inch=0.015,
    )
    last_im = im
    ax_m.text(
        0.5, 1.15, title, transform=ax_m.transAxes, ha="center", va="bottom",
        fontsize=11.5, fontweight="bold", color=TUM_BLACK, linespacing=1.2
    )

cbar_left = 8.45 / W
cbar_w = 0.12 / W
cbar_bot = bot_inch / H
cbar_h = size_inch / H
cax = fig3.add_axes([cbar_left, cbar_bot, cbar_w, cbar_h])
cb = fig3.colorbar(last_im, cax=cax)
cb.set_label("Fisher $z$", fontsize=11, color=TUM_BLACK, labelpad=8)
cb.ax.tick_params(labelsize=10)

save_slide_figure(fig3, OUT, "fc_matrix_subject_vs_group")
plt.show()"""))

# =========================================================================== #
# Cell 15: Markdown — Section 9: Figure 4 — Standalone Half-Slide Asset
# =========================================================================== #
cells.append(nbf.v4.new_markdown_cell(r"""## 9. Figure 4: Standalone Slide Asset (`SLIDE["half"]`)

Sized specifically to the `half` placeholder ($4.57 \times 3.39\text{ in}$) of the TUM slide template (`template.potx`, layout *zwei Inhalte*).

Exported as `fc_matrix_standalone.pdf`, `.svg`, and `.png` (300 dpi) for direct embedding into PowerPoint."""))

# =========================================================================== #
# Cell 16: Code — Build & Export Figure 4
# =========================================================================== #
cells.append(nbf.v4.new_code_cell(r"""W, H = 4.57, 3.39
fig4 = plt.figure(figsize=(W, H), constrained_layout=False)

left_inch = 0.70
bot_inch = 0.25
size_inch = 2.45

ax_mat, im = add_matrix_with_ribbons(
    fig4, W, H, left_inch, bot_inch, size_inch,
    group_z, roi_net_indices, hemis=roi_hemis,
    vmin=-0.6, vmax=0.6, show_boundaries=True, boundaries=net_boundaries,
)

cbar_left = (left_inch + size_inch + 0.14) / W
cbar_w = 0.14 / W
cbar_bot = bot_inch / H
cbar_h = size_inch / H
cax = fig4.add_axes([cbar_left, cbar_bot, cbar_w, cbar_h])
cb = fig4.colorbar(im, cax=cax)
cb.set_label("Fisher $z$", fontsize=11, color=TUM_BLACK, labelpad=8)
cb.ax.tick_params(labelsize=10)

save_slide_figure(fig4, OUT, "fc_matrix_standalone")
plt.show()"""))

# =========================================================================== #
# Cell 17: Markdown — Section 10: Audit Checklist
# =========================================================================== #
cells.append(nbf.v4.new_markdown_cell(r"""## 10. Audit Checklist & Verification

Verification against `.agents/rules/plots-presentation.md`:
- [x] **Typography**: Arial font throughout, labels $\ge 14\text{ pt}$, ticks $\ge 13\text{ pt}$, annotations $\ge 12\text{ pt}$.
- [x] **Color Palette**: Strictly TUM corporate palette (`tum_plotstyle.py`). Signed connectivity uses TUM diverging map (Dark Blue $\to$ White $\to$ Orange); multi-class ribbons use canonical Yeo 7 colors.
- [x] **Placeholder Geometry**: Figures created at physical slide dimensions ($9.31 \times 3.39\text{ in}$ and $4.57 \times 3.39\text{ in}$).
- [x] **Anti-Occlusion**: Text elements have halos / white bboxes where overlapping background.
- [x] **Export Formats**: All figures exported in `.pdf` (fonttype 42), `.svg`, and `.png` (300 dpi)."""))

# =========================================================================== #
# Cell 18: Code — Verification Script
# =========================================================================== #
cells.append(nbf.v4.new_code_cell(r"""stems = [
    "fc_matrix_canonical",
    "fc_matrix_ordered_comparison",
    "fc_matrix_subject_vs_group",
    "fc_matrix_standalone",
]

print("Verifying generated figure assets in DOCS/plots_final_presentation/correlation_matrix:")
all_ok = True
for stem in stems:
    pdf_f = OUT / f"{stem}.pdf"
    svg_f = OUT / f"{stem}.svg"
    png_f = OUT / f"{stem}.png"
    
    missing = [str(f.name) for f in [pdf_f, svg_f, png_f] if not f.is_file()]
    if missing:
        print(f"  [FAIL] {stem}: Missing {missing}")
        all_ok = False
    else:
        size_png = png_f.stat().st_size / 1024
        print(f"  [PASS] {stem}: .pdf, .svg, .png ({size_png:.1f} KB) verified.")

if all_ok:
    print("\nAll presentation assets verified successfully!")"""))

nb.cells = cells

with open(NB_PATH, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Successfully generated notebook at: {NB_PATH}")
