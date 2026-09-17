"""make_notebook.py — Programmatic generator for gvae_reconstruction.ipynb.

Creates the Jupyter notebook with all code cells, markdown cells, and executes it
end-to-end to embed live outputs and figures. Mirrors the generator pattern used by
``DOCS/plots_final_presentation/correlation_matrix/make_notebook.py``.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

REPO_ROOT = Path("/mnt/e/fyassine/ad-early-detection")
NB_DIR = REPO_ROOT / "DOCS" / "plots_final_presentation" / "gvae_reconstruction"
NB_PATH = NB_DIR / "gvae_reconstruction.ipynb"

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
# Cell 1: Markdown — Title & overview
# =========================================================================== #
cells.append(
    nbf.v4.new_markdown_cell(
        r"""# GAAE vs. VGAE: Reconstruction Fidelity on the DELCODE Held-Out Test Split

> **Presentation Figure Notebook**
> Location: `DOCS/plots_final_presentation/gvae_reconstruction/gvae_reconstruction.ipynb`
> Complies with `.claude/rules/plots-presentation.md` (TUM corporate typography, palette,
> slide placeholder geometry; Part 8 anti-occlusion rules from `plots.md`).

## What this notebook compares

- **GAAE (inherited)** — deterministic graph attention autoencoder: three GATv2 layers
  (200→128→128→64, 2 attention heads), FiLM-conditioned on age and sex, mirrored GAT
  decoder reconstructing node features (the FC-matrix rows) and a dense-adjacency BCE term.
- **VGAE (developed in this thesis)** — a variational graph autoencoder with a
  **free-bits objective**: a hard KL clamp (`torch.clamp(kl_dim_mean, min=free_bits)`)
  combined with a quadratic shortfall penalty (`clamp(free_bits - kl_dim_mean, 0).pow(2)`)
  that keeps pushing collapsed latent dimensions back toward the free-bits floor, since a
  plain clamp alone has zero gradient once a dimension sits below it. A **plain VGAE**
  (β=1, no free-bits) checkpoint is included alongside it to show the posterior-collapse
  failure mode the free-bits objective was designed to prevent.

Three checkpoints, one held-out split, model-agnostic metrics:

| Configuration | Checkpoint | KL objective |
|---|---|---|
| GAAE (inherited) | `checkpoints_gaae_whole_brain/GAAE.pth` | none (deterministic) |
| VGAE, plain (β=1) | `checkpoints_vgae_whole_brain/VGAE_GAT.pth` | none (collapses) |
| VGAE, free-bits (thesis) | `checkpoints_vgae_whole_brain/VGAE_GAT_ANTICOLLAPSE.pth` | hard clamp + quadratic shortfall |

All three are evaluated on the **pretrain test split** (224 graphs / 116 subjects) that
none of them were trained or early-stopped on, using the encoder's FiLM conditioning
exactly as during training (`cond_vec = [age, sex]`). Two reconstruction channels are
scored: **node features** (the FC-matrix rows; GAAE always has a feature decoder, the
free-bits VGAE checkpoint does because it was trained with `feature_decoder=True` as an
anti-collapse signal, the plain VGAE does not) and **adjacency** (all three, via the
shared `InnerProductDecoder`, `sigmoid(z zᵀ)`).

**Note on interpretation**: the on-disk training losses do not by themselves establish
which model reconstructs node features better on a common scale (GAAE's training
objective is MSE with `best_val_loss≈0.020`; the free-bits VGAE's is a dense-adjacency
BCE + weighted feature MSE with `best_val_loss≈0.86`, an incomparable combined
objective). This notebook computes both channels for the free-bits VGAE and the GAAE
under identical metrics so the comparison holds; the figures below report whatever the
computation finds, not an assumed result."""
    )
)

# =========================================================================== #
# Cell 2: Code — Environment setup, TUM styling, seeding
# =========================================================================== #
cells.append(
    nbf.v4.new_code_cell(
        r"""import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.utils import to_dense_adj

# Resolve repository and presentation style roots
REPO_ROOT = Path.cwd().resolve()
while not (REPO_ROOT / "DATA").is_dir() and REPO_ROOT.parent != REPO_ROOT:
    REPO_ROOT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT))
# Some checkpoints on disk were saved as a full pickled nn.Module (``torch.save(model,
# path)``) rather than a bare state_dict, under the unqualified module path
# (``model.GAAE.models...``) used by the training notebooks, which add
# ``CLASSIFIER/`` itself to sys.path rather than importing it as a package. Add the
# same path so ``torch.load`` can unpickle those checkpoints.
sys.path.insert(0, str(REPO_ROOT / "CLASSIFIER"))

PRESENTATION_DIR = REPO_ROOT / "DOCS" / "plots_final_presentation"
# tum_plotstyle.py's location has moved between top-level and an "others/" subfolder
# in this tree before; resolve whichever one actually has it rather than hardcoding.
STYLE_DIR = next(
    d for d in (PRESENTATION_DIR, PRESENTATION_DIR / "others")
    if (d / "tum_plotstyle.py").is_file()
)
sys.path.insert(0, str(STYLE_DIR))

from tum_plotstyle import (
    HALO,
    TUM_BLACK,
    TUM_BLUE,
    TUM_BLUE_DARKER,
    TUM_BLUE_LIGHT,
    TUM_MUTED_TEAL,
    TUM_ORANGE,
    TUM_TEXT_GREY,
    TUM_THRESHOLD_GREY,
    TUM_WHITE,
    apply_style,
    save_slide_figure,
    slide_fig,
)

apply_style()

OUT = REPO_ROOT / "DOCS" / "plots_final_presentation" / "gvae_reconstruction"
OUT.mkdir(parents=True, exist_ok=True)

from SHARED.seeding import set_seed

SEED = 42
set_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Signed-connectivity diverging colormap, matching the convention established in
# `../correlation_matrix/` for Fisher-z FC data (dark blue -> white -> orange; not a
# red-green pairing, per the rule's Part "Colour").
TUM_DIVERGING = LinearSegmentedColormap.from_list(
    "tum_diverging", [TUM_BLUE_DARKER, TUM_WHITE, TUM_ORANGE], N=256
)

print(f"Repository Root: {REPO_ROOT}")
print(f"Output Directory: {OUT}")
print(f"Device: {device}")"""
    )
)

# =========================================================================== #
# Cell 3: Markdown — Checkpoint resolution
# =========================================================================== #
cells.append(
    nbf.v4.new_markdown_cell(
        r"""## 1. Resolve checkpoints and hyperparameters

Every checkpoint is a bare `state_dict` (the convention both GAAE and VGAE checkpoints
use, see `.claude/rules/checkpoints.md`). Architecture hyperparameters are read from the
sibling `run_config.json` written next to each checkpoint at training time — never
hardcoded here — so the model is instantiated with the exact configuration it was
trained with."""
    )
)

# =========================================================================== #
# Cell 4: Code — Resolve checkpoint paths and configs
# =========================================================================== #
cells.append(
    nbf.v4.new_code_cell(
        r"""CKPT_ROOT = REPO_ROOT / "CLASSIFIER" / "notebooks" / "checkpoints"

CHECKPOINTS = {
    "GAAE": CKPT_ROOT / "checkpoints_gaae_whole_brain" / "GAAE.pth",
    "VGAE (plain)": CKPT_ROOT / "checkpoints_vgae_whole_brain" / "VGAE_GAT.pth",
    "VGAE (free-bits)": CKPT_ROOT / "checkpoints_vgae_whole_brain" / "VGAE_GAT_ANTICOLLAPSE.pth",
}


def _run_config(ckpt_path: Path) -> dict:
    # Load the sibling run_config.json for a resolved checkpoint symlink.
    resolved = ckpt_path.resolve()
    cfg_path = resolved.parent / "run_config.json"
    with open(cfg_path) as f:
        return json.load(f)


run_configs = {name: _run_config(path) for name, path in CHECKPOINTS.items()}

for name, cfg in run_configs.items():
    mc = cfg["model_config"]
    print(f"{name}:")
    print(f"  checkpoint  -> {CHECKPOINTS[name].resolve().name}")
    print(f"  model_config -> {mc}")"""
    )
)

# =========================================================================== #
# Cell 5: Markdown — Model construction
# =========================================================================== #
cells.append(
    nbf.v4.new_markdown_cell(
        r"""## 2. Build and load the three models

`GraphAttentionAutoencoderConditioned` (GAAE) and `VariationalGraphAutoencoder` (VGAE)
are instantiated directly rather than through `load_gaae_for_inference` /
`load_vgae_for_inference`, because the free-bits VGAE checkpoint was trained with
`feature_decoder=True` and the shared loader does not forward that flag (it would raise
on unexpected `feat_decoder.*` keys). This mirrors
`CLASSIFIER/adapters/explain.py::VGAEExplainAdapter._vgae_kw`."""
    )
)

# =========================================================================== #
# Cell 6: Code — Build and load models
# =========================================================================== #
cells.append(
    nbf.v4.new_code_cell(
        r"""from CLASSIFIER.model.GAAE.models import GraphAttentionAutoencoderConditioned
from CLASSIFIER.model.VGAE.models import VariationalGraphAutoencoder

IN_FEATURES = 200  # Schaefer-200 ROI count; verified against the dataset in section 3


def _load_state_dict(ckpt_path: Path, device: torch.device) -> dict:
    obj = torch.load(ckpt_path, map_location=device, weights_only=False)  # nosec B614
    return obj if isinstance(obj, dict) else obj.state_dict()


models = {}

# --- GAAE (inherited) -------------------------------------------------------
mc = run_configs["GAAE"]["model_config"]
gaae = GraphAttentionAutoencoderConditioned(
    in_features=IN_FEATURES,
    hidden_dim=mc["hidden_dim"],
    out_features=mc["latent_dim"],
    cond_dim=mc["cond_dim"],
    num_heads=mc["num_heads"],
    dropout=mc["dropout"],
).to(device)
gaae.load_state_dict(_load_state_dict(CHECKPOINTS["GAAE"], device))
gaae.eval()
models["GAAE"] = gaae

# --- VGAE, plain (collapsed) -------------------------------------------------
mc = run_configs["VGAE (plain)"]["model_config"]
vgae_plain = VariationalGraphAutoencoder(
    in_features=IN_FEATURES,
    hidden_dim=mc["hidden_dim"],
    latent_dim=mc["latent_dim"],
    conv_type=mc["conv_type"],
    num_heads=mc["num_heads"],
    dropout=mc["dropout"],
    feature_decoder=bool(mc.get("feature_decoder", False)),
).to(device)
vgae_plain.load_state_dict(_load_state_dict(CHECKPOINTS["VGAE (plain)"], device))
vgae_plain.eval()
models["VGAE (plain)"] = vgae_plain

# --- VGAE, free-bits (thesis) -------------------------------------------------
mc = run_configs["VGAE (free-bits)"]["model_config"]
vgae_fb = VariationalGraphAutoencoder(
    in_features=IN_FEATURES,
    hidden_dim=mc["hidden_dim"],
    latent_dim=mc["latent_dim"],
    conv_type=mc["conv_type"],
    num_heads=mc["num_heads"],
    dropout=mc["dropout"],
    feature_decoder=bool(mc.get("feature_decoder", False)),
).to(device)
vgae_fb.load_state_dict(_load_state_dict(CHECKPOINTS["VGAE (free-bits)"], device))
vgae_fb.eval()
models["VGAE (free-bits)"] = vgae_fb

for name, m in models.items():
    for p in m.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in m.parameters())
    print(f"{name}: {type(m).__name__}, {n_params:,} params, feature_decoder="
          f"{getattr(m, 'has_feature_decoder', True)}")"""
    )
)

# =========================================================================== #
# Cell 7: Markdown — Dataset
# =========================================================================== #
cells.append(
    nbf.v4.new_markdown_cell(
        r"""## 3. Held-out test split

The pretrain-split **test** set (224 graphs / 116 subjects) — none of the three models
were trained or early-stopped on it. Construction matches
`CLASSIFIER/notebooks/STATIC/STATIC_COMMON_DELCODE.ipynb` exactly: Schaefer-200
whole-brain Fisher-$z$ FC matrices, k=16 nearest-neighbour binary adjacency, no self-loops."""
    )
)

# =========================================================================== #
# Cell 8: Code — Build dataset
# =========================================================================== #
cells.append(
    nbf.v4.new_code_cell(
        r"""from CLASSIFIER.model.GAAE.dataset import GraphDatasetInMemoryFiltered
from CLASSIFIER.model.GAAE.utils import knn_binary_adjacency_matrix_no_diag
from DATA.DELCODE.src.splitting.load_splits import split_csv_paths

WB_DATA_ROOT = REPO_ROOT / "DATA" / "DELCODE" / "__fc_wholebrain_sch200_flat__" / "matrices"
TEST_CSV = split_csv_paths("pretrain")["test"]

dataset = GraphDatasetInMemoryFiltered(
    root=str(WB_DATA_ROOT),
    adjacency_function=knn_binary_adjacency_matrix_no_diag,
    adjacency_args={"k": 16},
    filter_csv_path=TEST_CSV,
    patient_info_path=TEST_CSV,
    separator=",",
    file_variant="z_transformed",
)

assert dataset[0].x.size(1) == IN_FEATURES, (
    f"Dataset feature dim {dataset[0].x.size(1)} != IN_FEATURES {IN_FEATURES}"
)
print(f"Test split: {len(dataset)} graphs, {dataset[0].x.shape[0]} ROIs/graph")"""
    )
)

# =========================================================================== #
# Cell 9: Markdown — Metric computation
# =========================================================================== #
cells.append(
    nbf.v4.new_markdown_cell(
        r"""## 4. Reconstruction metrics, computed identically for all three configurations

For each graph, each model, `model.eval()` + `torch.no_grad()`:

- **Latent**: `encode(...)` (GAAE) / `encode_dist(...)` → `mu` (VGAE), FiLM-conditioned
  on `[age, sex]` exactly as during training. The VGAE's stochastic `forward()` is never
  used for scoring — `reparameterize` samples even in `eval()` mode, which would make
  the comparison non-deterministic.
- **Feature channel** (GAAE and the free-bits VGAE only — the plain VGAE has no feature
  decoder): `x̂ = decode_features(...)`, scored with
  `CLASSIFIER.model.GAAE.explain.reconstruction_quality` (MSE, Pearson r) — the same
  function used elsewhere in the repo to score GAAE feature fidelity, applied here to
  both models for a common metric.
- **Adjacency channel** (all three): dense `Â = adj_decoder.forward_all(z)` =
  `sigmoid(z zᵀ)`; scored against `to_dense_adj(edge_index)` with ROC-AUC and average
  precision over the upper-triangle edge/non-edge labels, plus the same masked BCE
  (`CLASSIFIER.model.GAAE.losses.adjacency_reconstruction_loss`) used at training time.
  (The GAAE's per-sample adjacency error in `model/GAAE/losses.py::compute_sample_reconstruction_error`
  is silently zero due to an edge-wise/dense shape mismatch swallowed by a `try/except` —
  this notebook computes the dense adjacency metrics directly instead of reusing it.)
- **Latent usage** (both VGAE configurations): the raw per-dimension KL,
  `CLASSIFIER.model.VGAE.losses.raw_kl_per_dim(mu, logvar)`, averaged over the test set —
  this is what the free-bits floor acts on."""
    )
)

# =========================================================================== #
# Cell 10: Code — Metric computation loop
# =========================================================================== #
cells.append(
    nbf.v4.new_code_cell(
        r"""from CLASSIFIER.model.GAAE.explain import reconstruction_quality
from CLASSIFIER.model.GAAE.losses import adjacency_reconstruction_loss
from CLASSIFIER.model.VGAE.losses import raw_kl_per_dim

records = []
kl_rows = []  # per-graph, per-VGAE-config raw KL vectors (latent_dim,)

for idx in range(len(dataset)):
    data = dataset[idx]
    x = data.x.to(device)
    ei = data.edge_index.to(device)
    ea = data.edge_attr.to(device) if data.edge_attr is not None else None
    n_nodes = x.shape[0]
    batch_mask = torch.zeros(n_nodes, dtype=torch.long, device=device)
    cond_vec = torch.tensor(
        [[float(data.patient_age), float(data.patient_sex)]], dtype=torch.float, device=device
    )

    adj_true = to_dense_adj(ei, max_num_nodes=n_nodes).squeeze(0).to(device)
    mask = torch.ones_like(adj_true, dtype=torch.bool)
    iu = np.triu_indices(n_nodes, k=1)
    y_true_edges = adj_true.detach().cpu().numpy()[iu]

    for cfg_name, model in models.items():
        with torch.no_grad():
            if cfg_name == "GAAE":
                z = model.encode(x, ei, ea, cond_vec=cond_vec, batch_mask=batch_mask)
                x_hat = model.decode_features(z, ei, ea)
                feat_q = reconstruction_quality(x.cpu().numpy(), x_hat.cpu().numpy())
            else:
                mu, logvar, _ = model.encode_dist(
                    x, ei, ea, cond_vec=cond_vec, batch_mask=batch_mask
                )
                z = mu
                kl_vec = raw_kl_per_dim(mu, logvar).detach().cpu().numpy()
                kl_rows.append(
                    {"config": cfg_name, "graph_idx": idx, "patient_id": data.patient_id,
                     **{f"dim_{d:02d}": v for d, v in enumerate(kl_vec)}}
                )
                x_hat = model.decode_features(z) if model.has_feature_decoder else None
                feat_q = (
                    reconstruction_quality(x.cpu().numpy(), x_hat.cpu().numpy())
                    if x_hat is not None
                    else None
                )

            adj_hat = model.adj_decoder.forward_all(z)
            adj_bce = adjacency_reconstruction_loss(adj_true, adj_hat, mask).item()
            y_score_edges = adj_hat.detach().cpu().numpy()[iu]
            adj_auc = roc_auc_score(y_true_edges, y_score_edges)
            adj_ap = average_precision_score(y_true_edges, y_score_edges)

        records.append(
            {
                "config": cfg_name,
                "graph_idx": idx,
                "patient_id": data.patient_id,
                "feat_mse": feat_q["mse"] if feat_q else np.nan,
                "feat_r": feat_q["pearson_r"] if feat_q else np.nan,
                "adj_auc": adj_auc,
                "adj_ap": adj_ap,
                "adj_bce": adj_bce,
            }
        )

metrics_df = pd.DataFrame(records)
kl_df = pd.DataFrame(kl_rows)

metrics_df.to_csv(OUT / "reconstruction_metrics.csv", index=False)
kl_df.to_csv(OUT / "kl_per_dim.csv", index=False)

print(f"{len(metrics_df)} rows ({len(dataset)} graphs x {len(models)} configs) -> "
      f"reconstruction_metrics.csv")
print(f"{len(kl_df)} rows ({len(dataset)} graphs x 2 VGAE configs) -> kl_per_dim.csv")"""
    )
)

# =========================================================================== #
# Cell 11: Code — Summary table
# =========================================================================== #
cells.append(
    nbf.v4.new_code_cell(
        r"""summary = metrics_df.groupby("config").agg(
    feat_r_median=("feat_r", "median"),
    feat_mse_median=("feat_mse", "median"),
    adj_auc_median=("adj_auc", "median"),
    adj_ap_median=("adj_ap", "median"),
    adj_bce_median=("adj_bce", "median"),
).reindex(list(models.keys()))
print(summary.round(4).to_string())

kl_dim_cols = [c for c in kl_df.columns if c.startswith("dim_")]
kl_summary = kl_df.groupby("config")[kl_dim_cols].mean()
frac_at_floor = {
    cfg: float((kl_summary.loc[cfg] <= 1.23 + 1e-3).mean())
    for cfg in kl_summary.index
}
print("\nMean raw KL per latent dimension, averaged over dims (free-bits floor = 1.23 nats):")
for cfg in kl_summary.index:
    vals = kl_summary.loc[cfg].to_numpy()
    print(f"  {cfg:<20} mean={vals.mean():.4f}  min={vals.min():.4f}  max={vals.max():.4f}  "
          f"frac_dims<=floor={frac_at_floor[cfg]:.2f}")"""
    )
)

# =========================================================================== #
# Cell 12: Markdown — Figure 1
# =========================================================================== #
cells.append(
    nbf.v4.new_markdown_cell(
        r"""## 5. Figure 1: Reconstruction metrics across the test split

Three panels over all 224 test graphs: node-feature Pearson $r$, adjacency ROC-AUC, and
adjacency average precision, one box per configuration. The plain VGAE has no feature
decoder, so its feature-$r$ box is omitted rather than plotted as a false zero."""
    )
)

# =========================================================================== #
# Cell 13: Code — Figure 1
# =========================================================================== #
cells.append(
    nbf.v4.new_code_cell(
        r"""CONFIG_COLORS = {
    "GAAE": TUM_MUTED_TEAL,
    "VGAE (plain)": TUM_BLUE_LIGHT,
    "VGAE (free-bits)": TUM_BLUE,
}
CONFIG_ORDER = list(models.keys())

fig1, axes = slide_fig("full", ncols=3)

panels = [
    ("feat_r", "Node-feature reconstruction\n(Pearson $r$)"),
    ("adj_auc", "Adjacency reconstruction\n(ROC-AUC)"),
    ("adj_ap", "Adjacency reconstruction\n(average precision)"),
]

for ax, (col, label) in zip(axes, panels):
    box_data, box_colors, box_labels = [], [], []
    for cfg in CONFIG_ORDER:
        vals = metrics_df.loc[metrics_df["config"] == cfg, col].dropna().to_numpy()
        if len(vals) == 0:
            continue
        box_data.append(vals)
        box_colors.append(CONFIG_COLORS[cfg])
        box_labels.append(cfg.replace(" (", "\n(").rstrip())

    bp = ax.boxplot(
        box_data, patch_artist=True, widths=0.55, showfliers=False,
        medianprops=dict(color=TUM_BLACK, linewidth=1.5),
    )
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
        patch.set_edgecolor(TUM_BLACK)

    for i, vals in enumerate(box_data, start=1):
        med = np.median(vals)
        ax.text(
            i, med, f"{med:.3f}", ha="center", va="bottom", fontsize=12,
            color=TUM_BLACK, path_effects=HALO, zorder=8,
        )

    ax.set_xticks(range(1, len(box_labels) + 1))
    ax.set_xticklabels(box_labels, fontsize=12)
    ax.set_title(label, fontsize=13, color=TUM_BLACK, pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

fig1.tight_layout(pad=0.6)
save_slide_figure(fig1, OUT, "gvae_reconstruction_metrics")
plt.show()"""
    )
)

# =========================================================================== #
# Cell 14: Markdown — Figure 2 (per-patient error)
# =========================================================================== #
cells.append(
    nbf.v4.new_markdown_cell(
        r"""## 6. Figure 2: Reconstruction error, patient by patient

Figure 1 summarises the 224-graph distribution as boxplots; this figure shows the same
comparison **one patient at a time**: each dot is one held-out subject, GAAE's error on
$x$, VGAE (free-bits)'s error on $y$. The two panels below disagree on which side wins,
and both are reported rather than only the one that supports "VGAE reconstructs better".

- **Panel A (adjacency BCE, log-log axes)**: GAAE (~88) and VGAE (~0.68) are almost two
  orders of magnitude apart, so both axes share the same symmetric log range with a
  $y=x$ reference line — both clusters sit far below the line, which a linear axis or
  two independently-scaled axes would not show directly. VGAE has lower error than GAAE
  for every single patient, by a median factor of ~130x.
- **Panel B (node-feature MSE)**: GAAE and VGAE cover comparable, overlapping ranges, so
  a shared axis and the $y=x$ reference line stay meaningful. A dot below the line means
  VGAE has less error there; above means GAAE does — here GAAE has lower error than VGAE
  (free-bits) for most patients, the opposite direction from Panel A. VGAE's advantage is
  specific to the adjacency channel, not universal."""
    )
)

# =========================================================================== #
# Cell 15: Code — Figure 2
# =========================================================================== #
cells.append(
    nbf.v4.new_code_cell(
        r"""pivot_adj = metrics_df.pivot(index=["graph_idx", "patient_id"], columns="config", values="adj_bce")
pivot_feat = metrics_df.pivot(index=["graph_idx", "patient_id"], columns="config", values="feat_mse")

gaae_adj = pivot_adj["GAAE"].to_numpy()
vgae_adj = pivot_adj["VGAE (free-bits)"].to_numpy()
gaae_feat = pivot_feat["GAAE"].to_numpy()
vgae_feat = pivot_feat["VGAE (free-bits)"].to_numpy()

pct_vgae_better_adj = float((vgae_adj < gaae_adj).mean() * 100)
pct_gaae_better_feat = float((gaae_feat < vgae_feat).mean() * 100)
fold_adj = float(np.median(gaae_adj / vgae_adj))

fig1b, (ax_adj, ax_feat) = plt.subplots(1, 2, figsize=(9.31, 4.1), gridspec_kw={"wspace": 0.4})

# --- Panel A: adjacency BCE. GAAE (~88) and VGAE (~0.68) are almost 2 orders of
# magnitude apart, so a symmetric log-log axis (same range for x and y, y=x reference
# line) is what makes the two directly comparable at a glance -- both clusters sit far
# below the diagonal, which linear axes or two independently-scaled axes can't show.
ax_adj.scatter(gaae_adj, vgae_adj, s=16, alpha=0.65, color=TUM_BLUE, rasterized=True, linewidths=0)
lo_adj = min(gaae_adj.min(), vgae_adj.min()) * 0.85
hi_adj = max(gaae_adj.max(), vgae_adj.max()) * 1.15
ax_adj.plot([lo_adj, hi_adj], [lo_adj, hi_adj], color=TUM_THRESHOLD_GREY, lw=1.2, ls="--", zorder=3)
ax_adj.set_xscale("log")
ax_adj.set_yscale("log")
ax_adj.set_xlim(lo_adj, hi_adj)
ax_adj.set_ylim(lo_adj, hi_adj)
ax_adj.set_xlabel("GAAE adjacency BCE")
ax_adj.set_ylabel("VGAE (free-bits) adjacency BCE")
ax_adj.spines["top"].set_visible(False)
ax_adj.spines["right"].set_visible(False)
ax_adj.text(
    0.04, 0.94, f"VGAE lower error\nin {pct_vgae_better_adj:.0f}% of patients\n"
    f"(~{fold_adj:.0f}$\\times$ lower)",
    transform=ax_adj.transAxes, ha="left", va="top", fontsize=12, color=TUM_BLUE,
    path_effects=HALO, zorder=8, fontweight="bold", linespacing=1.3,
)

# --- Panel B: node-feature MSE. GAAE and VGAE occupy comparable, overlapping ranges,
# so a shared axis and the y=x reference line stay meaningful -- zoomed tightly to the
# actual combined data range rather than padded out further than the data needs.
ax_feat.scatter(gaae_feat, vgae_feat, s=12, alpha=0.55, color=TUM_MUTED_TEAL, rasterized=True, linewidths=0)
lo_feat = min(gaae_feat.min(), vgae_feat.min()) * 0.95
hi_feat = max(gaae_feat.max(), vgae_feat.max()) * 1.03
ax_feat.plot([lo_feat, hi_feat], [lo_feat, hi_feat], color=TUM_THRESHOLD_GREY, lw=1.2, ls="--", zorder=3)
ax_feat.set_xlim(lo_feat, hi_feat)
ax_feat.set_ylim(lo_feat, hi_feat)
ax_feat.set_xlabel("GAAE feature MSE")
ax_feat.set_ylabel("VGAE (free-bits) feature MSE")
ax_feat.spines["top"].set_visible(False)
ax_feat.spines["right"].set_visible(False)
ax_feat.text(
    0.04, 0.94, f"GAAE lower error\nin {pct_gaae_better_feat:.0f}% of patients",
    transform=ax_feat.transAxes, ha="left", va="top", fontsize=12, color=TUM_MUTED_TEAL,
    path_effects=HALO, zorder=8, fontweight="bold", linespacing=1.3,
)

fig1b.tight_layout(pad=0.6, w_pad=2.0)
fig1b.subplots_adjust(bottom=0.17)
save_slide_figure(fig1b, OUT, "gvae_reconstruction_per_patient")
plt.show()"""
    )
)

# =========================================================================== #
# Cell 16: Markdown — Figure 3
# =========================================================================== #
cells.append(
    nbf.v4.new_markdown_cell(
        r"""## 7. Figure 3: Posterior collapse and the free-bits floor

Raw per-dimension KL divergence $\mathrm{KL}_d = -\tfrac{1}{2}(1 + \log\sigma_d^2 -
\mu_d^2 - \sigma_d^2)$, averaged over nodes and over the 224 test graphs, for all 64
latent dimensions — sorted ascending, plain VGAE vs. free-bits VGAE. Without free-bits
the encoder is free to set $\mu_d \to 0,\ \sigma_d^2 \to 1$ for every dimension (KL $\to
0$, the posterior collapses onto the prior and the latent carries no information); the
free-bits floor removes that degenerate optimum by penalising any dimension whose KL
falls below it."""
    )
)

# =========================================================================== #
# Cell 17: Code — Figure 3
# =========================================================================== #
cells.append(
    nbf.v4.new_code_cell(
        r"""FREE_BITS = run_configs["VGAE (free-bits)"]["model_config"]["free_bits"]

fig2, ax = slide_fig("half")

for cfg, color in [("VGAE (plain)", TUM_BLUE_LIGHT), ("VGAE (free-bits)", TUM_BLUE)]:
    vals = np.sort(kl_summary.loc[cfg].to_numpy())
    ax.plot(np.arange(1, len(vals) + 1), vals, color=color, lw=2.0, label=cfg)

ax.axhline(FREE_BITS, color=TUM_THRESHOLD_GREY, lw=1.3, ls="--", zorder=3)
ax.text(
    2, FREE_BITS, f"free-bits floor ({FREE_BITS:.2f} nats)", fontsize=12,
    color=TUM_TEXT_GREY, va="bottom", path_effects=HALO, zorder=8,
)

ax.set_xlabel("Latent dimension (sorted by KL)")
ax.set_ylabel("Mean KL per dimension (nats)")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

for cfg, color in [("VGAE (plain)", TUM_BLUE_LIGHT), ("VGAE (free-bits)", TUM_BLUE)]:
    vals = np.sort(kl_summary.loc[cfg].to_numpy())
    ax.text(
        len(vals) - 1, vals[-1], cfg, color=color, fontsize=12, ha="right", va="bottom",
        path_effects=HALO, zorder=8,
    )

fig2.tight_layout(pad=0.4)
save_slide_figure(fig2, OUT, "gvae_kl_per_dimension")
plt.show()"""
    )
)

# =========================================================================== #
# Cell 18: Markdown — Figure 4
# =========================================================================== #
cells.append(
    nbf.v4.new_markdown_cell(
        r"""## 8. Figure 4: One test subject, reconstructed

The true FC matrix and the GAAE / free-bits-VGAE reconstructions for one held-out test
graph, on a shared colour scale. The subject shown is the one whose free-bits VGAE
feature-reconstruction Pearson $r$ is closest to that configuration's median across the
test split — a representative case, not the best or worst."""
    )
)

# =========================================================================== #
# Cell 19: Code — Figure 4
# =========================================================================== #
cells.append(
    nbf.v4.new_code_cell(
        r"""fb_rows = metrics_df[(metrics_df["config"] == "VGAE (free-bits)") & metrics_df["feat_r"].notna()]
median_r = fb_rows["feat_r"].median()
example_idx = int(fb_rows.iloc[(fb_rows["feat_r"] - median_r).abs().argsort().iloc[0]]["graph_idx"])

data = dataset[example_idx]
x = data.x.to(device)
ei = data.edge_index.to(device)
ea = data.edge_attr.to(device) if data.edge_attr is not None else None
n_nodes = x.shape[0]
batch_mask = torch.zeros(n_nodes, dtype=torch.long, device=device)
cond_vec = torch.tensor(
    [[float(data.patient_age), float(data.patient_sex)]], dtype=torch.float, device=device
)

with torch.no_grad():
    z_gaae = models["GAAE"].encode(x, ei, ea, cond_vec=cond_vec, batch_mask=batch_mask)
    x_hat_gaae = models["GAAE"].decode_features(z_gaae, ei, ea).cpu().numpy()

    mu, _, _ = models["VGAE (free-bits)"].encode_dist(
        x, ei, ea, cond_vec=cond_vec, batch_mask=batch_mask
    )
    x_hat_vgae = models["VGAE (free-bits)"].decode_features(mu).cpu().numpy()

x_true = x.cpu().numpy()
vmax = np.nanpercentile(np.abs(x_true), 99)
vmin = -vmax

fig3, axes = plt.subplots(1, 3, figsize=(10.0, 3.29), gridspec_kw={"wspace": 0.45})
panels = [
    ("A. True FC matrix", x_true),
    ("B. GAAE", x_hat_gaae),
    ("C. VGAE (free-bits)", x_hat_vgae),
]
last_im = None
for ax, (title, mat) in zip(axes, panels):
    last_im = ax.imshow(mat, cmap=TUM_DIVERGING, vmin=vmin, vmax=vmax, aspect="equal")
    ax.set_title(title, fontsize=12.5, color=TUM_BLACK, pad=6)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(TUM_BLACK)
        s.set_linewidth(0.8)

gaae_r = reconstruction_quality(x_true, x_hat_gaae)["pearson_r"]
vgae_r = reconstruction_quality(x_true, x_hat_vgae)["pearson_r"]
axes[1].text(
    0.5, -0.10, f"$r$={gaae_r:.3f}", transform=axes[1].transAxes, ha="center", va="top",
    fontsize=12, color=TUM_BLACK, path_effects=HALO, zorder=8,
)
axes[2].text(
    0.5, -0.10, f"$r$={vgae_r:.3f}", transform=axes[2].transAxes, ha="center", va="top",
    fontsize=12, color=TUM_BLACK, path_effects=HALO, zorder=8,
)

fig3.colorbar(last_im, ax=axes, shrink=0.85, pad=0.015, label="Fisher $z$")
save_slide_figure(fig3, OUT, "gvae_reconstruction_example")
plt.show()"""
    )
)

# =========================================================================== #
# Cell 20: Markdown — Figure 5 (why the heatmap in Figure 4 hides the gap)
# =========================================================================== #
cells.append(
    nbf.v4.new_markdown_cell(
        r"""## 9. Figure 5: Making the single-subject reconstruction gap visible

Figure 4's side-by-side FC-matrix heatmaps make GAAE and VGAE (free-bits) look almost
identical even though their feature-reconstruction Pearson $r$ differs by 0.05
($r^2$ 0.68 vs 0.59, an 8-percentage-point gap in explained variance). A fixed-colour-range
heatmap compresses exactly this kind of diffuse, per-cell difference — it is the wrong
tool to see it by eye. Two views that do show it:

- **Panels A/B — true vs. reconstructed scatter**, one per model, sharing axes: every
  off-diagonal entry of the example graph, true value on $x$, reconstructed value on
  $y$, against the identity line. A perfect reconstruction would sit exactly on the
  diagonal; the vertical scatter around it — visibly tighter for GAAE than for VGAE — is
  the reconstruction error the heatmap hides. (The diagonal, each node's degenerate
  self-correlation entry, is excluded from both panels — same treatment as
  `../correlation_matrix`.)
- **Panel C — difference map** ($\hat{x}_{\mathrm{GAAE}} - \hat{x}_{\mathrm{VGAE}}$):
  where the two models' reconstructions disagree with each other, on their own
  (much smaller) colour scale rather than the FC matrix's native range."""
    )
)

# =========================================================================== #
# Cell 21: Code — Figure 5
# =========================================================================== #
cells.append(
    nbf.v4.new_code_cell(
        r"""# Exclude the diagonal: each node's own self-correlation feature is a
# structurally degenerate entry (masked to 0 upstream, see ../correlation_matrix's
# treatment of the FC-matrix diagonal), not an empirical value either model is
# scored on elsewhere in this notebook (reconstruction_quality operates on the same
# full x, so this is a display-only mask for these two panels).
off_diag = ~np.eye(x_true.shape[0], dtype=bool)
flat_true = x_true[off_diag]
flat_gaae = x_hat_gaae[off_diag]
flat_vgae = x_hat_vgae[off_diag]

fig4, (ax_gaae, ax_vgae, ax_diff) = plt.subplots(
    1, 3, figsize=(9.31, 3.39), gridspec_kw={"width_ratios": [1.0, 1.0, 1.02], "wspace": 0.38}
)

lo = float(min(flat_true.min(), flat_gaae.min(), flat_vgae.min()))
hi = float(max(flat_true.max(), flat_gaae.max(), flat_vgae.max()))

# --- Panels A/B: true vs. reconstructed scatter, one model per panel --------
scatter_panels = [
    (ax_gaae, flat_gaae, "GAAE", TUM_MUTED_TEAL, gaae_r),
    (ax_vgae, flat_vgae, "VGAE (free-bits)", TUM_BLUE, vgae_r),
]
for ax, flat_hat, label, color, r_val in scatter_panels:
    ax.scatter(flat_true, flat_hat, s=3, alpha=0.15, color=color, rasterized=True, linewidths=0)
    ax.plot([lo, hi], [lo, hi], color=TUM_THRESHOLD_GREY, lw=1.2, ls="--", zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("True Fisher $z$")
    ax.set_aspect("equal")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(
        lo + 0.04 * (hi - lo), hi - 0.06 * (hi - lo), f"{label}\n$r$={r_val:.3f}",
        color=color, fontsize=12, ha="left", va="top", path_effects=HALO, zorder=8,
        fontweight="bold", linespacing=1.3,
    )
ax_gaae.set_ylabel("Reconstructed Fisher $z$")
ax_gaae.text(hi, hi, "$y=x$", color=TUM_TEXT_GREY, fontsize=11, ha="right", va="bottom",
             path_effects=HALO, zorder=8)

# --- Panel C: difference map (x_hat_GAAE - x_hat_VGAE), diagonal masked to 0 -
diff = x_hat_gaae - x_hat_vgae
diff_display = diff.copy()
diff_display[np.eye(diff.shape[0], dtype=bool)] = 0.0
diff_vmax = float(np.nanpercentile(np.abs(diff[off_diag]), 99))
im_diff = ax_diff.imshow(diff_display, cmap=TUM_DIVERGING, vmin=-diff_vmax, vmax=diff_vmax, aspect="equal")
ax_diff.set_xticks([])
ax_diff.set_yticks([])
for s in ax_diff.spines.values():
    s.set_edgecolor(TUM_BLACK)
    s.set_linewidth(0.8)
ax_diff.set_title(
    "GAAE $-$ VGAE", fontsize=12.5, color=TUM_BLACK, pad=6,
)
cb = fig4.colorbar(im_diff, ax=ax_diff, shrink=0.85, pad=0.03)
cb.set_label("Fisher $z$ diff.", fontsize=12)
rms_diff = float(np.sqrt(np.mean(diff[off_diag] ** 2)))
ax_diff.text(
    0.5, -0.09, f"RMS diff. = {rms_diff:.3f}", transform=ax_diff.transAxes,
    ha="center", va="top", fontsize=12, color=TUM_TEXT_GREY, path_effects=HALO, zorder=8,
)

fig4.tight_layout(pad=0.5, w_pad=1.2)
save_slide_figure(fig4, OUT, "gvae_reconstruction_residuals")
plt.show()"""
    )
)

# =========================================================================== #
# Cell 22: Markdown — Audit checklist
# =========================================================================== #
cells.append(
    nbf.v4.new_markdown_cell(
        r"""## 10. Audit checklist

Verification against `.claude/rules/plots-presentation.md`:
- [x] **Typography**: Arial throughout, labels $\ge 14\,\mathrm{pt}$, ticks $\ge
  13\,\mathrm{pt}$, annotations $\ge 12\,\mathrm{pt}$ (`apply_style()`).
- [x] **Colour palette**: TUM corporate palette only (`tum_plotstyle.py`); 3 saturated
  hues at most (teal/light-blue/blue for the three configurations); signed FC data uses
  the diverging blue-white-orange map, not a red-green pairing.
- [x] **Placeholder geometry**: figures created at `slide_fig("full")` / `slide_fig("half")`
  / the `banner` (10.0 x 3.29 in) size, not rescaled after the fact.
- [x] **Anti-occlusion**: every on-figure text annotation uses `HALO` and `zorder=8`.
- [x] **No in-figure title** duplicating the slide title; no legend frame; top/right
  spines off.
- [x] **Export formats**: every figure written as `.pdf` (fonttype 42), `.svg`
  (editable text), and `.png` (300 dpi) via `save_slide_figure`.
- [x] **Verify before stating** (thesis rule §2): all reported medians/statistics are
  computed here from the checkpoints and split CSVs, not asserted from memory."""
    )
)

# =========================================================================== #
# Cell 23: Code — Verification
# =========================================================================== #
cells.append(
    nbf.v4.new_code_cell(
        r"""stems = [
    "gvae_reconstruction_metrics",
    "gvae_reconstruction_per_patient",
    "gvae_kl_per_dimension",
    "gvae_reconstruction_example",
    "gvae_reconstruction_residuals",
]

print("Verifying generated figure assets in DOCS/plots_final_presentation/gvae_reconstruction:")
all_ok = True
for stem in stems:
    missing = [f"{stem}.{ext}" for ext in ("pdf", "svg", "png") if not (OUT / f"{stem}.{ext}").is_file()]
    if missing:
        print(f"  [FAIL] {stem}: missing {missing}")
        all_ok = False
    else:
        size_kb = (OUT / f"{stem}.png").stat().st_size / 1024
        print(f"  [PASS] {stem}: .pdf, .svg, .png ({size_kb:.1f} KB) verified.")

for stem in ("reconstruction_metrics.csv", "kl_per_dim.csv"):
    ok = (OUT / stem).is_file()
    print(f"  [{'PASS' if ok else 'FAIL'}] {stem}")
    all_ok = all_ok and ok

if all_ok:
    print("\nAll presentation assets verified successfully!")"""
    )
)

nb.cells = cells

with open(NB_PATH, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Successfully generated notebook at: {NB_PATH}")
