"""Builds a standalone single-slide PowerPoint table comparing the clinical criteria
used to qualify a patient as MCI or AD across DELCODE, ADNI, and OASIS-3, on top of
`template.potx` (the TUM corporate-design master used throughout
`DOCS/plots_final_presentation/`).

Unlike the acquisition-protocol and label-engineering tables in this directory, these
criteria are not derived from this repo's code — they come from each cohort's own
published clinical protocol. DELCODE and ADNI both apply Petersen-type amnestic-MCI
criteria (subjective complaint plus an objective neuropsychological deficit, dementia
excluded) at enrollment/each visit, and standard AD-dementia criteria
(NINCDS-ADRDA/DSM-IV) for probable AD; ADNI additionally specifies exact instruments and
cutoffs (Logical Memory II, Clinical Dementia Rating, MMSE range). OASIS-3 draws its
diagnoses from the NACC Uniform Data Set's multidisciplinary consensus process, which
combines a neuropsychological battery and the CDR scale under NINCDS-ADRDA or the newer
NIA-AA criteria depending on study era.

Table layout, sizing and TUM styling are shared with
`build_acquisition_protocol_comparison_pptx.py` via `pptx_common.py`.

Run: `source .venv/bin/activate && python DOCS/plots_final_presentation/build_diagnosis_protocol_comparison_pptx.py`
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
OUTPUT = HERE / "diagnosis_protocol_comparison.pptx"

TITLE_TEXT = "MCI and AD Diagnostic Criteria: DELCODE vs. ADNI vs. OASIS-3"

COLUMN_LABELS = ["Parameter", "DELCODE", "ADNI", "OASIS-3"]
TABLE_ROWS = [
    [
        "MCI diagnosis",
        "Complaint + CERAD delayed-recall deficit (≥1.5 SD below norm)",
        "Complaint + Logical Memory II deficit, CDR 0.5, MMSE 24–30",
        "NACC UDS consensus: neuropsych battery + CDR (NINCDS-ADRDA/NIA-AA)",
    ],
    [
        "AD diagnosis",
        "NINCDS-ADRDA/DSM-IV dementia: memory + ≥1 domain, impairs daily living",
        "NINCDS-ADRDA probable AD, CDR 0.5–1.0, MMSE 20–26, DSM-IV dementia",
        "Same NACC consensus process; AD etiology via NINCDS-ADRDA/NIA-AA",
    ],
]
# Column indices (into a data row, 0 = "Parameter") whose criteria diverge from
# DELCODE's on every row -- the divergence highlighted throughout the table. ADNI and
# OASIS-3 both specify exact instruments/cutoffs or a distinct consensus process that
# DELCODE's protocol does not.
HIGHLIGHT_COLS = (2, 3)
REFERENCE_COL = 1  # DELCODE: the protocol every other column is compared against

FOOTNOTE_TEXT = (
    "Clinical criteria per each cohort's published protocol (Jessen 2018 DELCODE; "
    "ADNI/Petersen protocol; NACC UDS for OASIS-3), not derived from this repo's code."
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
    table_max_height = emu_in(2.6)
    footnote_height = emu_in(0.5)
    gap = emu_in(0.1)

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
        content_top + table_height + gap,
        content_width,
        footnote_height,
    )

    prs.save(str(OUTPUT))
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
