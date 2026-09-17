"""All slide content for the final defense deck, as plain data.

Every number and claim here is sourced from THESIS/ (chapters/03_data.tex,
04_methodology.tex, 05_baselines.tex, 06_results.tex, 07_discussion.tex,
08_conclusion.tex, OUTLINE.md) and cross-checked against the source tables before being
written down here, per the thesis's own "verify before stating" rule. No PROGNOSER, ABI
or dashboard content appears anywhere below: none of it is part of THESIS/.

Each Slide carries: a title, body content, an optional figure, a `refs` list of bib keys
(rendered as numbered callouts resolved by references.py), speaker notes, and a target
`seconds` budget so the 10-minute time budget is checkable mechanically (see audit.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets"
FIGURES = Path(__file__).resolve().parents[3] / "THESIS" / "figures"


@dataclass
class Figure:
    path: Path
    takeaway: str  # one spelled-out line, per the kickoff "write out the takeaways" note


@dataclass
class Table:
    headers: list[str]
    rows: list[list[str]]
    highlight_row: int | None = None  # row index to render in TUM orange


@dataclass
class Slide:
    title: str
    bullets: list[str] = field(default_factory=list)
    table: Table | None = None
    figure: Figure | None = None
    refs: list[str] = field(default_factory=list)
    notes: str = ""
    seconds: int = 40
    layout: str = "content"  # content | two_col | title | section | full_image


TITLE_SLIDE = Slide(
    title="Longitudinal Graph Representation Learning for\nMCI-to-AD Conversion Prediction",
    bullets=[
        "Master's Thesis Final Presentation",
        "Fraj Yassine Lakhal",
        "Examiner: Prof. Dr. Nassir Navab",
        "Supervisors: Dr. med. Stephan Wunderlich (LMU), "
        "M.Sc. Chantal Pellegrini (TUM), Dr. Shahrooz Faghihroohi (TUM)",
        "Munich, «TBD»",
    ],
    layout="title",
    seconds=20,
    notes="State the title, then move straight to motivation. Do not read the "
    "supervisor list aloud beyond a nod.",
)

MAIN_SLIDES: list[Slide] = [
    Slide(
        title="Clinical Motivation",
        bullets=[
            "Mild cognitive impairment (MCI) is a clinical stage of measurable "
            "cognitive decline that does not impair daily activities; patients "
            "may convert to Alzheimer's disease (AD), remain stable, or revert.",
            "All subjects in this study are diagnosed with MCI at baseline; "
            "consequently, clinical prognosis requires identifying individuals "
            "who will convert to AD.",
            "Current diagnostic consensus conceptualises AD as a biological continuum "
            "trackable via biomarkers years prior to clinical dementia onset.",
        ],
        refs=["petersen2004mci", "jack2018niaaa", "jessen2023scd"],
        seconds=45,
        notes="Anchor the talk on predicting conversion rather than diagnosing established AD.",
    ),
    Slide(
        title="Why fMRI, and What Is Still Open",
        bullets=[
            "Functional connectivity (FC) derived from resting-state functional "
            "magnetic resonance imaging (fMRI) provides a non-invasive measure of "
            "network dysfunction preceding macrostructural atrophy.",
            "Prior graph-learning work on connectomes leaves four questions open: "
            "where spatial pooling belongs in a longitudinal pipeline, and what "
            "self-supervised pretraining actually learns at this scale.",
            "Two further open questions: evidence standards under small clinical "
            "samples, and time or cohort identity acting as confounds.",
            "We evaluate Brain-TokenGT, a published spatiotemporal graph transformer "
            "and the closest comparator in the literature.",
        ],
        refs=["stoecklein2020glioma", "dong2023braintokengt", "han2026rethinking"],
        seconds=45,
        notes="Keep this to the four gaps in one breath each; per-paper detail is in "
        "the backup related-work section if asked.",
    ),
    Slide(
        title="Research Questions",
        bullets=[
            "RQ1: Does longitudinal modelling add information beyond static FC representations?",
            "RQ2: Does spatial-first graph representation learning add value?",
            "RQ3: Does temporal-first modelling improve over spatial-first modelling?",
            "RQ4: Do the findings transfer to an independent cohort?",
        ],
        seconds=35,
        notes="This slide doubles as the agenda: each result slide answers one RQ in order.",
    ),
    Slide(
        title="Data: Three Cohorts, One Pooled Protocol",
        table=Table(
            headers=["Split", "Composition", "n"],
            rows=[
                ["Cross-validation pool", "ADNI 153 + DELCODE 95", "248"],
                ["In-domain test", "ADNI 39 + DELCODE 25", "64"],
                ["External test (OASIS-3)", "OASIS-3 complete downstream cohort", "60"],
            ],
        ),
        bullets=[
            "OASIS-3 is held out from every upstream stage, including pretraining, "
            "as an independent external test cohort.",
        ],
        figure=Figure(
            FIGURES / "fig_pooled_adni_delcode_distribution.png",
            "Pooled cross-validation cohort: 159 stable MCI and 89 converters (n = 248).",
        ),
        refs=["jessen2018delcode", "jack2008adni", "lamontagne2019oasis3"],
        seconds=50,
        notes="One breath per row of the table (all splits require >=2 visits; "
        "in-domain test is 24 converters/40 stable, OASIS-3 is 31/29). Mention that "
        "the OASIS-3 held-out test sets up RQ4.",
    ),
    Slide(
        title="From a Resting-State Scan to a Graph Sequence",
        bullets=[
            "Schaefer-200 cortical parcellation yields a Fisher-z functional connectivity "
            "matrix per visit.",
            "Each node feature is its full 200-dimensional connectivity profile; edges are "
            "symmetrised k-nearest neighbours on absolute FC (k = 8 for supervised training).",
            "A subject becomes a variable-length sequence of visit graphs, each paired "
            "with the elapsed inter-visit interval.",
        ],
        figure=Figure(
            ASSETS / "fig_graph_construction_pipeline.png",
            "Each subject carries a single trajectory label; consequently, the effective "
            "cross-validation sample size is 248 subjects.",
        ),
        refs=["schaefer2018parcellation"],
        seconds=50,
        notes="This is purely definitional; move fast, as the figure illustrates the mechanism.",
    ),
    Slide(
        title="Two Ways to Order Space and Time",
        bullets=[
            "Spatial-first (inherited): pool each visit's whole-brain graph to one "
            "vector first, then model the sequence; consequently, region identity is discarded "
            "before any trajectory is modelled.",
            "Temporal-first (proposed S1 configuration): a node-shared recurrent network "
            "models each of the 200 regional connectivity trajectories first, deferring spatial "
            "pooling to the final stage.",
            "S1 contains no graph autoencoder and no spatial message-passing layers.",
        ],
        figure=Figure(
            ASSETS / "fig_spatial_vs_temporal_schematic.png",
            "Hypothesis: early spatial pooling discards region-resolved temporal "
            "signal, whereas temporal-first modelling preserves it.",
        ),
        seconds=50,
        notes="This is the central methodological contribution; take time to explain.",
    ),
    Slide(
        title="Evaluation Protocol",
        bullets=[
            "5-fold group-stratified cross-validation, 4 seeds (42–45); subject-level splits; "
            "post-conversion visits excluded; thresholds derived from out-of-fold predictions only.",
            "A configuration is retained only if its mean gain in area under the receiver operating "
            "characteristic curve (AUC) exceeds the standard error of that gain.",
            "Candidates must satisfy five pre-specified robustness criteria, including a cohort-identity "
            "probe bounded below 0.75 AUC, prior to evaluation on the held-out test split.",
            "At n = 248 the standard error floor is approximately 0.04 AUC; we therefore evaluate "
            "configurations using pre-specified screening criteria rather than formal hypothesis tests.",
        ],
        refs=["rosenblatt2024leakage", "yagis2021leakage"],
        seconds=45,
        notes="Emphasise pre-specified screening criteria; do not say pre-registered.",
    ),
    Slide(
        title="RQ1: All Discriminative Signal Is Longitudinal",
        table=Table(
            headers=["Configuration", "AUC"],
            rows=[
                ["Demographics", "0.5296"],
                ["Single visit", "0.4919"],
                ["Linear (drift)", "0.7053"],
                ["S1 (full)", "0.7488 ± 0.0033"],
            ],
            highlight_row=3,
        ),
        bullets=[
            "Demographics and single visits sit at chance; all discriminative "
            "signal is longitudinal.",
            "A linear model on that change alone reaches 0.7053, within 0.0435 of "
            "the full model's 0.7488.",
        ],
        figure=Figure(
            FIGURES / "fig12_sequence_length_decomposition.png",
            "Restricting S1 to ≥ 3-visit subjects: +0.022 AUC; retraining on only "
            "that subset: −0.030 AUC due to reduced sample size.",
        ),
        seconds=50,
        notes="State the drift-floor number carefully; it establishes the linear baseline.",
    ),
    Slide(
        title="RQ2: Reconstruction Pretraining Does Not Improve Classification",
        table=Table(
            headers=["Encoder", "AUC", "Params"],
            rows=[
                ["None", "0.8313 ± 0.0529", "31,169"],
                ["Frozen", "0.7812 ± 0.0122", "520,905"],
                ["Random init", "0.7312 ± 0.1113", "965,897"],
                ["Fine-tuned", "0.6924 ± 0.2000", "965,897"],
            ],
            highlight_row=0,
        ),
        bullets=[
            "The no-encoder model yields highest test AUC, at 17x fewer parameters "
            "than frozen pretraining.",
            "Reconstruction fidelity of the pretrained encoder is low (median r ≈ 0.06).",
        ],
        figure=Figure(
            FIGURES / "fig11_reconstruction_fidelity.png",
            "Per-subject reconstruction fidelity on the held-out test split, quality "
            "bands at 0.60 / 0.80 / 0.90.",
        ),
        seconds=50,
        notes="Frame as pretraining stabilising optimisation rather than learning a "
        "better representation, which is relevant to the discussion.",
    ),
    Slide(
        title="RQ3: Temporal-First Modelling Outperforms Spatial-First Baselines",
        bullets=[
            "S1 achieves a pooled out-of-fold AUC of 0.7488 ± 0.0033, with 68,417 parameters.",
            "This configuration improves by +0.186 AUC over random-init spatial-first "
            "(14.1-fold fewer parameters) and +0.030 over frozen pretraining (7.6-fold fewer).",
            "On a matched 2–3-visit window, S1 attains 0.7318 ± 0.0348 vs. Brain-TokenGT "
            "0.6207 ± 0.0338.",
            "Caveat: sequence truncation moves the two families in opposite directions, with "
            "frozen spatial-first rising to 0.7500.",
        ],
        figure=Figure(
            FIGURES / "fig5_param_efficiency_frontier.png",
            "S1 sits at the compact, high-AUC corner of the parameter-count vs. AUC frontier.",
        ),
        refs=["dong2023braintokengt"],
        seconds=55,
        notes="State the truncation caveat explicitly; avoid presenting this as an "
        "unqualified advantage.",
    ),
    Slide(
        title="RQ4: External Validation and Cohort Confounding",
        table=Table(
            headers=["", "In-domain (n=64)", "OASIS-3 (n=60)"],
            rows=[["S1 (selected)", "0.7909 ± 0.0162", "0.4892 ± 0.0224"]],
        ),
        bullets=[
            "A linear probe recovers cohort identity at 0.860 AUC, above the "
            "0.75 threshold, with no cohort supervision.",
            "Consistent with cohort dependence; may contribute to poor "
            "transfer, though unproven causally.",
            "Adversarial gradient reversal fails to mitigate this gap, "
            "degrading both evaluation scores.",
        ],
        figure=Figure(
            FIGURES / "fig6_percohort_dumbbell.png",
            "Per-cohort AUC gap, ADNI vs. DELCODE, across every configuration.",
        ),
        seconds=55,
        notes="Use hedged phrasing; avoid claiming the cohort shortcut explains transfer "
        "failure or calling external validation failed.",
    ),
    Slide(
        title="Conclusion and Outlook",
        bullets=[
            "RQ1: All discriminative signal is longitudinal; demographic and single-visit "
            "baselines perform at chance.",
            "RQ2: Pretraining stabilises optimisation but does not outperform the no-encoder "
            "configuration at this cohort size.",
            "RQ3: Temporal-first modelling (S1) matches or exceeds all spatial-first comparators "
            "with 7.6- to 14-fold fewer parameters.",
            "RQ4: In-domain performance does not transfer to OASIS-3; cohort confounding provides "
            "a plausible contribution.",
            "Outlook: Cohort-invariant modelling, interval effects on irregular-spacing cohorts, "
            "and deterministic multi-seed replication standards.",
        ],
        seconds=50,
        notes="This is the last main slide; land on the outlook items to guide questions.",
    ),
]

REFERENCES_SLIDE_KEYS = [
    "petersen2004mci",
    "jack2018niaaa",
    "jessen2023scd",
    "stoecklein2020glioma",
    "dong2023braintokengt",
    "han2026rethinking",
    "jessen2018delcode",
    "jack2008adni",
    "lamontagne2019oasis3",
    "schaefer2018parcellation",
    "rosenblatt2024leakage",
    "yagis2021leakage",
]

# ---------------------------------------------------------------------------
# Backup deck (Q&A support material): grouped under section dividers.
# ---------------------------------------------------------------------------

BACKUP_SECTIONS: list[tuple[str, list[Slide]]] = [
    (
        "Backup: Related Work by Publication",
        [
            Slide(
                title="Brain-TokenGT (Published Comparator)",
                bullets=[
                    "Tokenises each region-visit pair and applies a graph transformer "
                    "over the resulting longitudinal token set.",
                    "We evaluate Brain-TokenGT using the authors' published implementation: "
                    "603,849 parameters, approximately 1,400 tokens per subject.",
                    "Under the evaluated configuration, run-to-run variability was "
                    "substantially larger than for the temporal-first implementation at "
                    "a fixed seed (up to 0.35 AUC across repeat runs).",
                ],
                figure=Figure(
                    FIGURES / "fig8_btgt_reproducibility_audit.png",
                    "Across 19 repeat runs at a fixed seed, Brain-TokenGT exhibits wide "
                    "run-to-run variance, whereas the S1 implementation evaluated here "
                    "yields deterministic identical values.",
                ),
                refs=["dong2023braintokengt"],
            ),
            Slide(
                title="Kim et al. (2024): Functional Connectome Manifolds",
                bullets=[
                    "A primary prior study evaluating temporal prognosis of "
                    "MCI-to-AD conversion from resting-state fMRI.",
                    "Cox proportional-hazards survival model over manifold-based "
                    "connectome features; evaluated with the concordance index.",
                    "Not directly comparable: a time-to-event formulation, evaluated "
                    "on ADNI and OASIS with a different label definition than used here.",
                ],
                refs=["kim2024prognostic"],
            ),
            Slide(
                title="Foundation Models and Self-Supervision on Connectomes",
                bullets=[
                    "Brain-JEPA: a large-scale brain-dynamics foundation model using "
                    "gradient positioning and spatiotemporal masking.",
                    "Contrastive self-supervised graph learning (UCGL, GCDA) has been "
                    "proposed as an alternative pretext task to reconstruction.",
                    "Motivates the reconstruction fidelity analysis in RQ2: our "
                    "empirical findings are consistent with reconstruction capacity "
                    "capturing subject idiosyncrasies rather than transferable disease structure.",
                ],
                refs=["dong2024brainjepa", "wang2023ucgl", "wang2025gcda"],
            ),
            Slide(
                title="Other Spatiotemporal Graph Approaches",
                bullets=[
                    "Dynamic functional/effective connectivity fusion in a "
                    "spatiotemporal GNN for brain-disorder classification.",
                    "A spatiotemporal graph convolutional framework for AD "
                    "connectivity biomarkers.",
                    "MAGNET-AD: a multitask spatiotemporal GNN predicting both "
                    "cognitive decline and conversion time.",
                ],
                refs=["chen2024knosys", "zhang2024stgcgcam", "hassan2025magnetad"],
            ),
            Slide(
                title="Limits of Graph Transformers on Connectomes",
                bullets=[
                    "Recent work questions whether graph-transformer complexity pays "
                    "off on connectome-scale, small-sample clinical data.",
                    "BrainGB provides a standardised benchmark showing wide "
                    "performance variance across GNN designs on brain-network "
                    "classification.",
                    "Both motivate the capacity accounting in RQ3: we evaluate "
                    "parameter efficiency relative to subject cohort size when "
                    "comparing architectures.",
                ],
                refs=["lararangel2025limits", "han2026rethinking", "cui2023braingb"],
            ),
        ],
    ),
    (
        "Backup: Data and Protocol Details",
        [
            Slide(
                title="Preprocessing and Attrition",
                bullets=[
                    "DELCODE: single site, single scanner, TR 2,580 ms, TE 30 ms, "
                    "3.5 mm isotropic, 180 volumes. ADNI/OASIS: multi-site, multi-vendor.",
                    "fMRIPrep-based pipeline; first 10 volumes dropped; band-pass "
                    "0.01–0.1 Hz; motion QC excludes sessions with mean framewise "
                    "displacement > 0.5 mm.",
                    "ADNI: 723 → 237 subjects / 567 sessions after QC and label "
                    "resolution. OASIS-3: 278 → 128 subjects / 234 sessions.",
                ],
            ),
            Slide(
                title="Longitudinal Sampling Across Cohorts",
                bullets=[
                    "DELCODE follows a near-annual single-site protocol, with 90% of "
                    "recorded inter-visit intervals at 12 months.",
                    "ADNI and OASIS-3 have wider, less regular spacing (median "
                    "Δt 371 and 1,012 days respectively), which pooling "
                    "reintroduces into the cross-validation pool.",
                    "Converters average more recorded visits than stable subjects; "
                    "we address this informative-attrition risk using a static "
                    "single-visit probe and a robustness screening rule.",
                ],
                figure=Figure(
                    FIGURES / "fig9_longitudinal_sampling.png",
                    "Per-subject visit timelines, inter-visit interval densities, and "
                    "visit count as a label proxy.",
                ),
            ),
            Slide(
                title="Group Statistics Before Any Model Is Fit",
                bullets=[
                    "Within- to between-group edge-variance ratios across five "
                    "connectivity metrics range from 0.013 to 0.016; no edge reaches a "
                    "ratio above 1.",
                    "PERMANOVA (converters vs. established AD): no metric reaches "
                    "significance at α = 0.05.",
                    "Network-based statistic: 4 of 5 metrics non-significant; one "
                    "gives a 24-edge component at p = 0.024.",
                ],
            ),
            Slide(
                title="Leakage Control: A Worked Example",
                bullets=[
                    "Historical check found 69 of 106 (65%) downstream-validation "
                    "subjects had already been used to train the upstream encoder.",
                    "Re-run under correction: test AUC dropped from 0.9667 "
                    "(leaking) to 0.8929 (same encoder, corrected split) to 0.8071 "
                    "(new encoder, corrected split).",
                    "Of the full 0.1596 AUC drop, the leak alone accounts for " "≈ 46%.",
                ],
            ),
        ],
    ),
    (
        "Backup: Methodological Details",
        [
            Slide(
                title="GAAE / VGAE Static Encoders",
                bullets=[
                    "GAAE (inherited): three graph attention layers (GATv2: 200→128→128, "
                    "2 heads) yielding a 64-d latent, FiLM-conditioned on age and sex, "
                    "with a mirrored decoder.",
                    "VGAE (developed in this thesis): variational autoencoder with a "
                    "free-bits objective combining a hard KL clamp and quadratic shortfall "
                    "penalty to prevent posterior collapse.",
                ],
            ),
            Slide(
                title="The TFGN Architecture (S1 and Its Switchable Stages)",
                bullets=[
                    "Core (S1): a node-shared LSTM (hidden size 64) models each of "
                    "the 200 regions' own connectivity-row trajectory independently; "
                    "mean pooling is applied only after the recurrence.",
                    "Switchable modules tested in the ablation sequence: a temporal "
                    "saliency gate, a GVAE reconstruction stage, an alternative fusion, "
                    "sparsemax attentive pooling, a dual-score head, and a "
                    "gradient-reversal cohort adversary.",
                ],
                figure=Figure(
                    ASSETS / "fig_tfgn_architecture.png",
                    "Solid blue = the core S1 path; dashed orange = switchable "
                    "components tested and rejected.",
                ),
            ),
            Slide(
                title="The Ablation Sequence",
                bullets=[
                    "Each configuration inherits the kept state of every "
                    "predecessor and changes exactly one component; a failed change "
                    "is reverted before the next step.",
                    "Two pre-specified primary contrasts: S0c vs. S1 (neither "
                    "pretrained, isolates the pooling-order inversion) and S0b vs. S1c "
                    "(both self-supervised, tests the inversion under matched "
                    "pretraining).",
                    "S1c collapsed during training, so the matched-pretraining "
                    "contrast remains untested rather than answered in the negative.",
                ],
                figure=Figure(
                    ASSETS / "fig_ablation_sequence.png",
                    "Level 0 empirical floors → Level 1 selected S1 → Level "
                    "2/3 branching, rejected variants.",
                ),
            ),
        ],
    ),
    (
        "Backup: Additional Results",
        [
            Slide(
                title="Full RQ3 Ablation Scorecard",
                table=Table(
                    headers=["Configuration", "Pooled OOF AUC"],
                    rows=[
                        ["S0-demo (demographics)", "0.5296 ± 0.0000"],
                        ["S0c GELSTM, random encoder", "0.5625 ± 0.0292"],
                        ["S0d Brain-TokenGT", "0.6207 ± 0.0338"],
                        ["S0a linear model on drift", "0.7053 ± 0.0000"],
                        ["S0b GELSTM, frozen pretrained", "0.7186 ± 0.0334"],
                        ["S1 (selected)", "0.7488 ± 0.0033"],
                        ["S1b node-LSTM, SSL-initialised", "0.7502 ± 0.0125"],
                        ["S1c + graph-reconstruction loss", "0.5433 ± 0.0311"],
                        ["S2 + temporal saliency gate", "0.7308 ± 0.0160"],
                        ["S4 + attentive pooling", "0.6490 ± 0.0144"],
                        ["S5 + dual-score head", "0.7331 ± 0.0173"],
                    ],
                    highlight_row=5,
                ),
            ),
            Slide(
                title="Tier-2 Configuration Decisions",
                bullets=[
                    "S1b achieves a fold-matched gain of +0.0120 ± 0.0019 but a pooled "
                    "gain of +0.0014 ± 0.0074; by pre-specified parsimony criteria, we retain S1.",
                    "S1c, S2, and S4 achieve lower AUC than S1 and are excluded.",
                    "S5 exhibits neutral classification impact (−0.0046 ± 0.0158) "
                    "and is retained exclusively for regional interpretability analysis.",
                ],
                figure=Figure(
                    FIGURES / "fig7_ablation_forest.png",
                    "Pooled ΔAUC of each configuration relative to S1; no variant "
                    "improves upon S1.",
                ),
            ),
            Slide(
                title="Matched-Window Comparison and Truncation",
                bullets=[
                    "Truncating every architecture to 2–3 visits: frozen "
                    "spatial-first rises (+0.0314), S1 falls (−0.0170), "
                    "random-init spatial-first rises slightly (+0.0260).",
                    "The two model families respond in opposite directions under truncation; "
                    "as a result, window-matched comparisons with Brain-TokenGT "
                    "must be interpreted with this constraint.",
                ],
                figure=Figure(
                    FIGURES / "fig10_window_truncation_slope.png",
                    "Full-trajectory (open markers) vs. matched-window (filled) AUC "
                    "per architecture.",
                ),
            ),
            Slide(
                title="ROC/PR, Confusion Matrices, Calibration",
                bullets=[
                    "Multi-seed ROC and precision-recall curves separate the "
                    "frozen spatial-first model from Brain-TokenGT with visible margin "
                    "across all four seeds.",
                    "We report reliability diagrams and Brier scores before "
                    "cross-cohort evaluation to confirm that calibration is maintained "
                    "in-domain.",
                ],
                figure=Figure(
                    FIGURES / "fig2_roc_and_pr_curves.png",
                    "ROC/PR curves, held-out test cohort, four seeds.",
                ),
            ),
            Slide(
                title="Interpretability: A Linear Conversion Axis",
                bullets=[
                    "A linear axis extracted from the classifier's decision "
                    "boundary separates converter and stable centroids with Cohen's "
                    "d = 1.34 (t = 9.18, p < 10⁻¹⁵).",
                    "2-D UMAP silhouette (0.21) exceeds the 64-D silhouette (0.086), "
                    "indicating the axis captures most of the separable structure.",
                    "A logistic probe on the pooled embedding reaches 0.849 "
                    "out-of-fold AUC, consistent with the classifier's own performance.",
                ],
                figure=Figure(
                    FIGURES / "latent_space.png",
                    "UMAP projection of 64-d pooled embeddings with the conversion "
                    "axis between class centroids.",
                ),
            ),
            Slide(
                title="Robustness and Simulated Scanner Drift",
                bullets=[
                    "Perturbation testing shows converter and control predictions "
                    "are more sensitive to graph perturbations than demographic "
                    "conditioning, confirming reliance on connectivity features.",
                    "A metadata-calibrated simulation of cross-cohort scanner drift "
                    "predicts sensitivity collapse but underestimates severity, "
                    "as empirical transfer drops to chance level (0.4892 AUC).",
                ],
                figure=Figure(
                    FIGURES / "fig_scanner_drift_vs_real_transfer.png",
                    "Simulated drift vs. real empirical cross-cohort transfer for "
                    "recurrent architectures.",
                ),
            ),
        ],
    ),
    (
        "Backup: Limitations and References",
        [
            Slide(
                title="Limitations",
                bullets=[
                    "Cohort size: standard error floors are ≈0.08 AUC at n=64/60 and "
                    "≈0.04 at n=248; outcomes are evaluated as pre-specified screening "
                    "criteria rather than hypothesis tests.",
                    "The conversion label is right-censored: a 12-month stable "
                    "subject carries the same label as a 5-year one.",
                    "Informative attrition: converters average more recorded visits, "
                    "guarded against with a static probe and robustness rule, but not eliminated.",
                    "Single-site development: 90% of DELCODE intervals fall at 12 "
                    "months, so irregular spacing was never exercised.",
                    "A published comparator's run-to-run variability was "
                    "comparable to the margins being compared.",
                ],
            ),
            Slide(
                title="Ablations Deliberately Not Run",
                bullets=[
                    "A scaled second architectural block: gated by the outcome of "
                    "the ablation sequence itself.",
                    "An S1c reconstruction-weight sweep: would amount to a "
                    "post-hoc rescue of a collapsed configuration.",
                    "A second held-out read for the gradient-reversal mitigation: "
                    "Tier-2 already rejects it before that stage.",
                    "A model-side inter-visit-interval ablation: confounded by a "
                    "prior run, and DELCODE has too little timing variation to isolate "
                    "it.",
                ],
            ),
        ],
    ),
]

FULL_REFERENCE_KEYS = REFERENCES_SLIDE_KEYS + [
    "kim2024prognostic",
    "dong2024brainjepa",
    "wang2023ucgl",
    "wang2025gcda",
    "chen2024knosys",
    "zhang2024stgcgcam",
    "hassan2025magnetad",
    "cui2023braingb",
    "lararangel2025limits",
]
