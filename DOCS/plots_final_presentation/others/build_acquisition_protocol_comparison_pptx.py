"""Builds a standalone single-slide PowerPoint table comparing the resting-state fMRI
acquisition protocol across DELCODE, ADNI, and OASIS-3, on top of `template.potx` (the
TUM corporate-design master used throughout `DOCS/plots_final_presentation/`).

DELCODE is acquired at a single site under one fixed nominal protocol
(`THESIS/chapters/03_data.tex`, "Preprocessing", lines 397-399). ADNI and OASIS-3 pool
scans across many sites, scanner vendors, and hardware generations
(`THESIS/chapters/03_data.tex`, "External Cohorts: ADNI and OASIS-3", lines 193-228;
`DATA/DELCODE/src/processing/build_adni_rsfmri_subject_lists.py`;
`DATA/OASIS3/__metadata__/README.md`). Voxel size and volume count are shown as
"not fixed" rather than a single number for those two cohorts because the repo does not
document one for either — that heterogeneity is itself what the table communicates.

Table layout, sizing and TUM styling are shared with
`build_diagnosis_protocol_comparison_pptx.py` via `pptx_common.py`.

Run: `source .venv/bin/activate && python DOCS/plots_final_presentation/build_acquisition_protocol_comparison_pptx.py`
"""

from __future__ import annotations

from pathlib import Path

from pptx.enum.shapes import PP_PLACEHOLDER
from pptx_common import (
    CONTENT_LAYOUT_NAME,
    CONTENT_MASTER_IDX,
    add_footnote,
    add_table,
    clear_unused_placeholders,
    emu_in,
    get_layout,
    load_template_as_presentation,
    set_title,
)

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "template.potx"
OUTPUT = HERE / "acquisition_protocol_comparison.pptx"

TITLE_TEXT = "Acquisition Protocol Comparison: DELCODE vs. ADNI vs. OASIS-3"

COLUMN_LABELS = ["Parameter", "DELCODE", "ADNI", "OASIS-3"]
TABLE_ROWS = [
    ["Site(s)", "Single site", "Multi-site (pooled, >10 yr)", "Multi-site (pooled)"],
    [
        "Scanner(s)",
        "Single scanner model",
        "Multi-vendor: Siemens/Philips/GE",
        "Siemens only, 6 scanner generations",
    ],
    [
        "TR",
        "2,580 ms (fixed)",
        "Grouped <1,000 / 1,000–2,000 / ≥2,000 ms",
        "2,200/2,500/3,000 or 500/806/816 ms",
    ],
    [
        "TE",
        "30 ms (fixed)",
        "~30–35 ms (protocol-dependent)",
        "Heterogeneous (e.g. 27 ms)",
    ],
    [
        "Voxel size",
        "3.5 mm isotropic",
        "Not fixed (varies by protocol/site)",
        "Not fixed (varies by scanner gen.)",
    ],
    [
        "Volumes",
        "180 volumes (fixed)",
        "Not fixed (varies per scan)",
        "Not fixed (varies per scan)",
    ],
]
# Column indices (into a data row, 0 = "Parameter") whose values diverge from DELCODE's
# fixed protocol on every row -- the divergence highlighted throughout the table.
HIGHLIGHT_COLS = (2, 3)
REFERENCE_COL = 1  # DELCODE: the fixed protocol every other column is compared against

FOOTNOTE_TEXT = (
    "TR/TE for ADNI and OASIS-3 are the grouped ranges used for cross-cohort "
    "harmonization, not single fixed values; voxel size and volume count are not "
    "reported as single fixed values for either cohort."
)


def main() -> None:
    prs = load_template_as_presentation(TEMPLATE, OUTPUT)
    layout = get_layout(prs, CONTENT_MASTER_IDX, CONTENT_LAYOUT_NAME)
    slide = prs.slides.add_slide(layout)

    set_title(slide, TITLE_TEXT)
    clear_unused_placeholders(slide, keep_types={PP_PLACEHOLDER.TITLE})

    content_left = emu_in(0.35)
    content_top = emu_in(1.75)
    content_width = emu_in(9.31)
    footnote_height = emu_in(0.4)
    table_max_height = emu_in(3.39) - footnote_height

    table_height = add_table(
        slide,
        COLUMN_LABELS,
        TABLE_ROWS,
        content_left,
        content_top,
        content_width,
        table_max_height,
        reference_col=REFERENCE_COL,
        highlight_cols=HIGHLIGHT_COLS,
    )
    add_footnote(
        slide,
        FOOTNOTE_TEXT,
        content_left,
        content_top + table_height + emu_in(0.05),
        content_width,
        footnote_height,
    )

    prs.save(str(OUTPUT))
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
