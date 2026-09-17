"""Shared PowerPoint-building helpers for standalone TUM-template comparison-table
slides in `DOCS/plots_final_presentation/`.

Extracted once a second comparison table (diagnosis protocol) needed the same
template-loading, native-table-layout and highlight-styling code that
`build_acquisition_protocol_comparison_pptx.py` established first, so the OPC
content-type patch — the trickiest, most correctness-sensitive part — is maintained in
exactly one place. Mirrors the real defense deck's own renderer
(`DOCS/presentations/final_presentation/build.py`), reusing its exact
text-measurement-based sizing (`textfit.fit_table_layout`) so cell text is guaranteed to
fit rather than overlap, and its "bold + TUM_ORANGE" highlight idiom — generalized here
from a single highlighted *row* to arbitrary highlighted *columns*, since every
comparison table in this directory highlights a difference across cohorts (columns),
not across parameters (rows).
"""

from __future__ import annotations

import re
import shutil
import sys
import zipfile
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import PP_PLACEHOLDER
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Pt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "DOCS" / "presentations" / "final_presentation"))
import textfit  # noqa: E402

EMU_PER_IN = 914400
CONTENT_MASTER_IDX = 3
CONTENT_LAYOUT_NAME = "Inhalt"

# Same TUM colours (and the same "bold + TUM_ORANGE = highlight" idiom) as
# DOCS/presentations/final_presentation/build.py, so these standalone tables read as
# part of the same visual family as the real deck.
TUM_BLUE = "0065BD"
TUM_DARK = "003359"
TUM_ORANGE = "E37222"
TUM_GRAY = "555555"
WHITE = "FFFFFF"
BLACK = "000000"


def rgb(hexstr: str) -> RGBColor:
    return RGBColor.from_string(hexstr)


def emu_in(v: float) -> int:
    return Emu(int(v * EMU_PER_IN))


def load_template_as_presentation(template: Path, output: Path) -> Presentation:
    """Copy `template`, patch its content type from *.potx to *.pptx, and drop its
    sample slides so the only slide in the output is the one the caller adds.

    Emptying <p:sldIdLst> alone is not enough: python-pptx discovers package parts by
    walking OPC relationships from the root, not by reading <p:sldIdLst>, so sample
    slides stay reachable unless their presentation.xml.rels entries and part files are
    removed outright (mirrors build.py::_load_template_as_presentation).
    """
    if output.exists():
        output.unlink()
    shutil.copy(template, output)

    zin = zipfile.ZipFile(output, "r")
    data = {i.filename: zin.read(i.filename) for i in zin.infolist()}
    zin.close()

    ct = data["[Content_Types].xml"].decode("utf-8")
    patched_ct = ct.replace(
        "application/vnd.openxmlformats-officedocument.presentationml.template.main+xml",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml",
    )
    if patched_ct == ct:
        raise RuntimeError(
            f"Expected template content-type string not found in {template} — the "
            "template may have changed format."
        )
    patched_ct = re.sub(r'<Override PartName="/ppt/slides/slide\d+\.xml"[^/]*/>', "", patched_ct)
    data["[Content_Types].xml"] = patched_ct.encode("utf-8")

    pres_xml = data["ppt/presentation.xml"].decode("utf-8")
    m = re.search(r"<p:sldIdLst>.*?</p:sldIdLst>", pres_xml, re.S)
    if not m:
        raise RuntimeError("Could not find <p:sldIdLst> in ppt/presentation.xml")
    data["ppt/presentation.xml"] = pres_xml.replace(m.group(0), "<p:sldIdLst/>").encode("utf-8")

    rels_path = "ppt/_rels/presentation.xml.rels"
    rels_xml = data[rels_path].decode("utf-8")
    slide_rel_ids = set(
        re.findall(r'<Relationship Id="(rId\d+)"[^>]*Target="slides/slide\d+\.xml"', rels_xml)
    )
    if not slide_rel_ids:
        raise RuntimeError(
            f"No slide relationships found in {rels_path} — template format changed?"
        )
    rels_xml = re.sub(
        r'<Relationship Id="rId\d+"[^>]*Target="slides/slide\d+\.xml"[^/]*/>', "", rels_xml
    )
    data[rels_path] = rels_xml.encode("utf-8")

    for name in list(data):
        if re.match(r"ppt/slides/slide\d+\.xml$", name):
            del data[name]
        elif re.match(r"ppt/slides/_rels/slide\d+\.xml\.rels$", name):
            del data[name]

    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as zout:
        for name, content_bytes in data.items():
            zout.writestr(name, content_bytes)

    return Presentation(str(output))


def get_layout(prs: Presentation, master_idx: int, layout_name: str):
    master = prs.slide_masters[master_idx]
    for layout in master.slide_layouts:
        if layout.name == layout_name:
            return layout
    raise ValueError(
        f"Layout '{layout_name}' not found on master {master_idx}; available: "
        f"{[layout.name for layout in master.slide_layouts]}"
    )


def find_placeholder(slide, ptype):
    for shape in slide.placeholders:
        if shape.placeholder_format.type == ptype:
            return shape
    return None


def remove_shape(shape) -> None:
    shape._element.getparent().remove(shape._element)


def clear_unused_placeholders(slide, keep_types: set) -> None:
    for shape in list(slide.placeholders):
        if shape.placeholder_format.type not in keep_types:
            remove_shape(shape)


def set_title(slide, text: str) -> None:
    title_ph = find_placeholder(slide, PP_PLACEHOLDER.TITLE)
    if title_ph is None:
        raise RuntimeError("Layout has no title placeholder.")
    title_ph.text_frame.word_wrap = True
    title_ph.text_frame.text = text
    for para in title_ph.text_frame.paragraphs:
        para.alignment = PP_ALIGN.LEFT
        for run in para.runs:
            run.font.size = Pt(25)
            run.font.bold = True
            run.font.color.rgb = rgb(TUM_BLUE)


def add_table(
    slide,
    headers: list[str],
    rows: list[list[str]],
    left,
    top,
    width,
    max_height,
    *,
    reference_col: int | None = None,
    highlight_cols: tuple[int, ...] = (),
) -> int:
    """Native, editable PowerPoint table sized to fit within max_height (EMU) using
    real Arial-metric text measurement (textfit.py) — the same approach the real
    defense deck uses, so cell text is guaranteed to fit rather than overlap or clip.

    `reference_col` (bold TUM_DARK text) marks the cohort every other column is
    compared against; `highlight_cols` (bold TUM_ORANGE text) mark the columns whose
    values diverge from it. Returns the actual total height (EMU) used.
    """
    n_rows = len(rows) + 1
    n_cols = len(headers)
    font_pt, col_widths, row_heights = textfit.fit_table_layout(headers, rows, width, max_height)
    gframe = slide.shapes.add_table(n_rows, n_cols, left, top, width, sum(row_heights))
    tbl = gframe.table
    for c, col_width in enumerate(col_widths):
        tbl.columns[c].width = col_width
    for r, row_height in enumerate(row_heights):
        tbl.rows[r].height = row_height

    for c, header in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.text = header
        for para in cell.text_frame.paragraphs:
            for run in para.runs:
                run.font.bold = True
                run.font.size = Pt(font_pt)
                run.font.color.rgb = rgb(WHITE)
        cell.fill.solid()
        cell.fill.fore_color.rgb = rgb(TUM_BLUE)

    for r, row in enumerate(rows, start=1):
        for c, value in enumerate(row):
            cell = tbl.cell(r, c)
            cell.text = value
            is_reference = c == reference_col
            is_divergent = c in highlight_cols
            for para in cell.text_frame.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(font_pt)
                    run.font.bold = is_reference or is_divergent
                    run.font.color.rgb = rgb(
                        TUM_ORANGE if is_divergent else (TUM_DARK if is_reference else BLACK)
                    )
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb("F2F2F2" if r % 2 == 0 else WHITE)
    return sum(row_heights)


def add_footnote(slide, text: str, left, top, width, height) -> None:
    box = slide.shapes.add_textbox(left, top, width, height)
    box.text_frame.word_wrap = True
    box.text_frame.text = text
    for run in box.text_frame.paragraphs[0].runs:
        run.font.size = Pt(11)
        run.font.italic = True
        run.font.color.rgb = rgb(TUM_GRAY)
