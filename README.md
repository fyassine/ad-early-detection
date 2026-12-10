# Early Detection of Alzheimer's Disease from Longitudinal Brain Graphs

> 📘 Looking for setup, environment and per-module developer docs? See the **[Technical README](TECHNICAL_README.md)**.

**Predicting MCI → Alzheimer's conversion from repeated resting-state fMRI connectomes: a time-conditioned graph-embedding LSTM reaches 0.88 held-out AUC (4 seeds), versus 0.62 for the published Brain-TokenGT baseline, with a reproducible experiment framework and a survival-analysis extension.**

<p align="center">
  <img src="DOCS/readme-assets/bold_timeseries_demo_animated.gif" alt="Raw EPI slice and regional BOLD fluctuation at the posterior cingulate cortex (ADNI3 rs-fMRI)" width="800">
</p>

<p align="center"><sub>Input signal: regional BOLD fluctuations (0.01–0.1 Hz) at a default-mode-network hub. A dashboard demo GIF is still TODO.</sub></p>

![python](https://img.shields.io/badge/python-3.10-blue) ![pytorch](https://img.shields.io/badge/PyTorch-2.10-red) ![license](https://img.shields.io/badge/license-TODO-lightgrey)

## Why this matters

Mild cognitive impairment (MCI) is the clinical decision point: some patients convert to Alzheimer's dementia, others stay stable. This project asks whether **how a patient's brain network changes across visits** predicts conversion, using resting-state fMRI from the DELCODE cohort (with ADNI and OASIS-3 for cross-cohort transfer).

## Key results

Held-out test subjects, same split and preprocessing for both models:

| Model | Test AUC | Trainable params | Notes |
|---|---|---|---|
| **GELSTM** (frozen GAAE embeddings → time-conditioned LSTM) | **0.878 ± 0.026** (4 seeds) | ~521 k | This work's spatial-first model |
| Brain-TokenGT (published spatiotemporal graph transformer) | 0.667 ± 0.101 | ~604 k | Stabilised re-implementation |
| Chance | 0.50 | | Test prevalence 0.44 |

Architecture finding (**TFGN**, temporal-first graph network): modelling each of the 200 regions' own trajectory *before* pooling, with a 68,417-parameter node-shared LSTM, beats the matched spatial-first baseline by **+0.186 pooled out-of-fold AUC at 14× fewer parameters**, and the pretrained variant by +0.030 AUC at 7.6× fewer trainable parameters.

<p align="center">
  <img src="DOCS/readme-assets/param_efficiency_frontier.png" alt="AUC vs model size" width="800">
</p>

> **Read these numbers with care.** Cohorts are small (133 subjects in cross-validation), keep-or-drop decisions are screening heuristics at four seeds rather than significance tests, and the cross-cohort transfer result is the main negative finding (see [Limitations](#limitations-and-future-work)).

## Architecture

**Input representation: from fMRI to a time-augmented graph sequence**

<p align="center">
  <img src="DOCS/readme-assets/graph_construction_pipeline.png" alt="Pipeline: rs-fMRI, parcellation, ROI time series, functional connectivity, node features and sparse topology, attributed graph per visit, longitudinal graph sequence" width="620">
</p>

**Model and tooling data flow**

```mermaid
flowchart LR
    A[Resting-state fMRI<br/>per visit] --> B[Preprocessing<br/>200-region connectome]
    B --> C[GAAE<br/>graph autoencoder<br/>64-d embedding / visit]
    C --> D[GELSTM<br/>time-conditioned LSTM<br/>conversion classifier]
    C --> E[PROGNOSER<br/>Cox / RSF / DeepSurv<br/>time-to-conversion]
    B --> F[TFGN<br/>per-region LSTM, then pool]
    D --> G[DASHBOARD<br/>FastAPI + Vite]
    D --> H[Latent analysis<br/>disease axis, steering, Fisher ratio]
```

| Module | What it does |
|---|---|
| [`CLASSIFIER/`](CLASSIFIER/README.md) | Graph classifiers (GAAE, GEC, GELSTM, VGAE, GEP) and the reproducibility framework: seeding, configs, splits, checkpoints, experiment registry |
| [`PROGNOSER/`](PROGNOSER/README.md) | Survival analysis (Kaplan-Meier, Cox, RSF, DeepSurv, LSTM-Surv) on GAAE embeddings, restricted to each subject's at-risk window to avoid look-ahead bias |
| [`DASHBOARD/`](DASHBOARD/README.md) | FastAPI backend + Vite frontend for cohort browsing and GELSTM inference |
| `DATA/DELCODE/src/processing/` | Preprocessing pipeline (atlas/subcortex extraction) |
| [`THESIS/`](THESIS/) | LaTeX thesis sources |
| `ABI/`, `DCI/` | Legacy notebook baselines (read-only) |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -r PROGNOSER/requirements.txt          # lifelines, scikit-survival
pytest CLASSIFIER/tests/ PROGNOSER/tests/          # unit tests (no data needed)
python CLASSIFIER/run_experiment.py --dry-run --id gelstm-trajectory-whole-brain   # preview a run
```

Training needs the DELCODE data, which is access-controlled and **not included**. Each run snapshots its code, config, git commit and RNG state, so any past result is reconstructable from its own directory. Full runner docs: [CLASSIFIER/EXPERIMENTS.md](CLASSIFIER/EXPERIMENTS.md), [PROGNOSER/EXPERIMENTS.md](PROGNOSER/EXPERIMENTS.md).

Tested with: Python 3.10.12, torch 2.10.0, torch_geometric 2.7.0, numpy 1.26.4, pandas 2.2.0, scikit-learn 1.7.2.

## Design decisions and trade-offs

- **Embed-then-classify instead of anomaly detection.** The graph autoencoder (GAAE) failed as a direct classifier: within-cohort between-patient variation swamps the disease signal, so a reconstruction objective spends capacity on subject idiosyncrasy. That pivoted the project to frozen embeddings plus a small supervised head.
- **Small heads, because the sample size is subjects, not scans.** One binary label per subject means 133 effective samples. The original GELSTM carried ~1,800 trainable parameters per subject, which motivated shrinking the head and adding a GRU variant.
- **Temporal-first (TFGN) over spatial-first.** Published longitudinal classifiers pool each visit's graph to one vector before the temporal model sees it, discarding region identity. TFGN models each region's trajectory first.
- **Time-conditioned gates.** The recurrent update is conditioned on the inter-visit interval, since follow-up spacing varies.
- **Patient-level splits and an executable leakage audit.** Isolated test manifest, post-conversion visits excluded, thresholds derived from validation only. No implicit `threshold=0.5`; errors raise instead of silently falling back.
- **Interpretability beyond saliency.** A linear *disease axis* in latent space gives each scan a scalar score; *latent steering* decodes the axis back to connectivity to check it is anatomically meaningful rather than classifier geometry.
- **VGAE with a custom free-bits loss** (hard clamp plus quadratic shortfall): a plain clamp gives zero gradient below the floor, and a softplus relaxation collapsed the posterior. Headline result: negative.

## Limitations and future work

<p align="center">
  <img src="DOCS/readme-assets/cross_cohort_transfer.png" alt="Cross-cohort AUC: 0.793 in-domain on DELCODE, 0.497 on ADNI, 0.489 on OASIS-3; sensitivity collapse under simulated scanner drift" width="850">
</p>

- **Cross-cohort transfer fails.** In-domain AUC of 0.793 on DELCODE drops to chance on ADNI (0.497) and OASIS-3 (0.489). Under simulated scanner drift, converter sensitivity collapses to ~0 while specificity goes to 1, i.e. the model predicts "stable" for everyone. Cohort identity is also highly decodable from the embeddings. OASIS-3 is treated as a transfer test, not a validation of an identically defined target.
- **Small test set and few seeds.** Confidence intervals are wide; verdicts are screening-level.
- **DELCODE follow-up is more regular** than the irregular-sampling literature assumes, so the benefit of time conditioning is not isolated on a truly irregular cohort.
- **Not a normative-reference model.** The project evaluates supervised conversion prediction; it does not claim individualised abnormality detection.
- **Future work:** harmonised clinical targets across cohorts, deviation from a healthy reference population, time-to-event heads on TFGN, multimodal fusion, a parcellation ablation.

## Role and context

<!-- TODO: fill in -->
Master's thesis, **<chair / lab>**, **<university>**, **<start>–<end>**. Built on a pre-existing lab framework for DELCODE preprocessing and the spatial-first GAAE/GELSTM stack. **My contributions:** TFGN architecture and implementation, ADNI/OASIS-3 processing and the pooled-cohort protocol, capacity analysis, VGAE variants, PROGNOSER survival pipeline, latent-space analyses (disease axis, steering, Fisher ratio), the experiment runner and leakage audit, and the dashboard.

## Repository layout

```
CLASSIFIER/   models, configs, notebooks, experiment runner, tests
PROGNOSER/    survival models, embedding cache CLI, tests
DASHBOARD/    FastAPI + Vite app
DATA/         preprocessing and split definitions (data not included)
SHARED/       seeding, tracking, provenance, plotting
THESIS/       LaTeX sources
DOCS/         design notes, figures, meeting slides
scripts/      GPU/host dispatch helpers
```

## Citation and license

<!-- TODO: add LICENSE file (MIT or Apache-2.0) and CITATION.cff after thesis submission. -->
Data: DELCODE, ADNI and OASIS-3 are governed by their own data-use agreements and are not redistributed here.
