"""Builds DOCS/presentations/final-presentation.pptx from content.py, on top of
DOCS/presentations/template.potx (the official TUM corporate-design master).

The .potx cannot be opened directly by python-pptx (its main part declares itself a
*template*, not a *presentation*, content type); `_load_template_as_presentation` copies
it, patches that one content-type string, and empties the sample slide list so every
slide in the output comes from this script, not from the template's 22 German sample
slides. Master index 3 carries the full content-layout set (Start, Inhalt, Zwei Inhalte +
Text, große Bilder, ...); master index 4 carries Kapiteltrenner (section divider), used
for the backup-section dividers. All template branding (TUM logo, footer/slide-number
placeholder geometry, theme colours and Arial typeface) is inherited as-is.

Run: `source .venv/bin/activate && python DOCS/presentations/final_presentation/build.py`
(run render_tikz.py first if assets/*.png are missing or stale).
"""

from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.enum.shapes import PP_PLACEHOLDER
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Pt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import textfit  # noqa: E402
from content import (  # noqa: E402
    BACKUP_SECTIONS,
    FULL_REFERENCE_KEYS,
    MAIN_SLIDES,
    REFERENCES_SLIDE_KEYS,
    TITLE_SLIDE,
    Slide,
)
from references import load_references  # noqa: E402

TEMPLATE = HERE.parents[0] / "template.potx"
OUTPUT = HERE.parents[0] / "final-presentation.pptx"

EMU_PER_IN = 914400
SLIDE_W_IN = 10.0
SLIDE_H_IN = 5.625

# Content-layout master (index 3): Start, Inhalt, Inhalt + Text, zwei Inhalte,
# Zwei Inhalte + Text, Zwei Inhalte + Text (Hintergrund), große Bilder,
# Bilder formatfüllend. Section-divider master (index 4): Kapiteltrenner.
CONTENT_MASTER_IDX = 3
DIVIDER_MASTER_IDX = 4

TUM_BLUE = "0065BD"
TUM_DARK = "003359"
TUM_ORANGE = "E37222"
TUM_GRAY = "555555"
BLACK = "000000"

FOOTER_AUTHOR = "Fraj Yassine Lakhal | Master's Thesis Final Presentation | «TBD»"

# python-pptx's add_slide() deliberately does not clone footer/date/slide-number
# placeholders from the layout (they are excluded from clone_layout_placeholders), so
# every slide gets its own footer/number as plain textboxes at the template master's own
# placeholder geometry (extracted from ppt/slideMasters/slideMaster4.xml / its layouts),
# matching the kickoff deck's persistent footer.
FOOTER_LEFT_IN = 311162 / 914400
FOOTER_TOP_IN = 4854985 / 914400
FOOTER_W_IN = 6464280 / 914400
FOOTER_H_IN = 273844 / 914400
NUMBER_LEFT_IN = 6774934 / 914400
NUMBER_TOP_IN = 4854985 / 914400
NUMBER_W_IN = 2052074 / 914400
NUMBER_H_IN = 273844 / 914400


def _rgb(hexstr: str):
    from pptx.dml.color import RGBColor

    return RGBColor.from_string(hexstr)


def _load_template_as_presentation() -> Presentation:
    """Copy template.potx, patch its content type, and drop the 22 German sample
    slides so every slide in the output comes from this script.

    Emptying <p:sldIdLst> alone is not enough: python-pptx discovers package parts by
    walking OPC relationships from the root, not by reading <p:sldIdLst>, so the 22
    sample slides stay reachable (and therefore get re-saved) unless their
    ppt/_rels/presentation.xml.rels entries and part files are removed outright — left
    in place, their slide1.xml..slide22.xml would collide with the fresh slide parts
    python-pptx numbers from 1 when this script starts adding its own slides.
    """
    import re

    if OUTPUT.exists():
        OUTPUT.unlink()
    shutil.copy(TEMPLATE, OUTPUT)

    zin = zipfile.ZipFile(OUTPUT, "r")
    data = {i.filename: zin.read(i.filename) for i in zin.infolist()}
    zin.close()

    ct = data["[Content_Types].xml"].decode("utf-8")
    patched_ct = ct.replace(
        "application/vnd.openxmlformats-officedocument.presentationml" ".template.main+xml",
        "application/vnd.openxmlformats-officedocument.presentationml" ".presentation.main+xml",
    )
    if patched_ct == ct:
        raise RuntimeError(
            "Expected template content-type string not found in "
            f"{TEMPLATE} — the template may have changed format."
        )
    # Drop the Content-Types Override for every sample slide being removed below.
    patched_ct = re.sub(r'<Override PartName="/ppt/slides/slide\d+\.xml"[^/]*/>', "", patched_ct)
    data["[Content_Types].xml"] = patched_ct.encode("utf-8")

    pres_xml = data["ppt/presentation.xml"].decode("utf-8")
    m = re.search(r"<p:sldIdLst>.*?</p:sldIdLst>", pres_xml, re.S)
    if not m:
        raise RuntimeError("Could not find <p:sldIdLst> in ppt/presentation.xml")
    data["ppt/presentation.xml"] = pres_xml.replace(m.group(0), "<p:sldIdLst/>").encode("utf-8")

    # Remove the presentation -> slide relationships (this is what actually makes the
    # 22 sample slide parts unreachable) and the slide part files themselves.
    rels_path = "ppt/_rels/presentation.xml.rels"
    rels_xml = data[rels_path].decode("utf-8")
    slide_rel_ids = set(
        re.findall(
            r'<Relationship Id="(rId\d+)"[^>]*Target="slides/slide\d+\.xml"',
            rels_xml,
        )
    )
    if not slide_rel_ids:
        raise RuntimeError(
            f"No slide relationships found in {rels_path} — template format changed?"
        )
    rels_xml = re.sub(
        r'<Relationship Id="rId\d+"[^>]*Target="slides/slide\d+\.xml"[^/]*/>',
        "",
        rels_xml,
    )
    data[rels_path] = rels_xml.encode("utf-8")

    for name in list(data):
        if re.match(r"ppt/slides/slide\d+\.xml$", name):
            del data[name]
        elif re.match(r"ppt/slides/_rels/slide\d+\.xml\.rels$", name):
            del data[name]

    with zipfile.ZipFile(OUTPUT, "w", zipfile.ZIP_DEFLATED) as zout:
        for name, content_bytes in data.items():
            zout.writestr(name, content_bytes)

    return Presentation(str(OUTPUT))


def _get_layout(prs: Presentation, master_idx: int, layout_name: str):
    master = prs.slide_masters[master_idx]
    for layout in master.slide_layouts:
        if layout.name == layout_name:
            return layout
    raise ValueError(
        f"Layout '{layout_name}' not found on master {master_idx}; available: "
        f"{[layout.name for layout in master.slide_layouts]}"
    )


def _ph(slide, ptype):
    for shape in slide.placeholders:
        if shape.placeholder_format.type == ptype:
            return shape
    return None


def _remove_shape(shape) -> None:
    shape._element.getparent().remove(shape._element)


def _clear_unused_placeholders(slide, keep_types: set) -> None:
    for shape in list(slide.placeholders):
        if shape.placeholder_format.type not in keep_types:
            _remove_shape(shape)


def _set_footer_and_number(slide, slide_number: int) -> None:
    footer_box = slide.shapes.add_textbox(
        _in(FOOTER_LEFT_IN), _in(FOOTER_TOP_IN), _in(FOOTER_W_IN), _in(FOOTER_H_IN)
    )
    footer_box.text_frame.text = FOOTER_AUTHOR
    for run in footer_box.text_frame.paragraphs[0].runs:
        run.font.size = Pt(10)
        run.font.color.rgb = _rgb(TUM_GRAY)

    number_box = slide.shapes.add_textbox(
        _in(NUMBER_LEFT_IN), _in(NUMBER_TOP_IN), _in(NUMBER_W_IN), _in(NUMBER_H_IN)
    )
    number_box.text_frame.text = f"Slide {slide_number}"
    number_box.text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
    for run in number_box.text_frame.paragraphs[0].runs:
        run.font.size = Pt(10)
        run.font.color.rgb = _rgb(TUM_GRAY)


def _set_title(slide, text: str, size: int = 26) -> None:
    title_ph = _ph(slide, PP_PLACEHOLDER.TITLE)
    if title_ph is None:
        raise RuntimeError("Layout has no title placeholder.")
    title_ph.text_frame.word_wrap = True
    title_ph.text_frame.text = text
    for para in title_ph.text_frame.paragraphs:
        para.alignment = PP_ALIGN.LEFT
        for run in para.runs:
            run.font.size = Pt(size)
            run.font.bold = True
            run.font.color.rgb = _rgb(TUM_BLUE)
    # Titles here run 1-2 lines; give the box enough height that a two-line
    # title never collides with the body content box below it.
    # All four of left/top/width/height must be set together: python-pptx creates a
    # brand-new <a:xfrm> the first time any one of them is assigned to a placeholder
    # that doesn't already have one, defaulting every untouched property to zero — a
    # left/top-only assignment here previously left every title at zero width.
    # Width stops at 8.5in (not the 9.3in content width) because this title sits at
    # the same height as the master's TUM logo (x 8.99-9.65in) — a long single-line
    # title at the full content width ran directly under the logo.
    title_ph.left = Emu(int(0.35 * EMU_PER_IN))
    title_ph.top = Emu(int(0.35 * EMU_PER_IN))
    title_ph.width = Emu(int(8.5 * EMU_PER_IN))
    title_ph.height = Emu(int(1.15 * EMU_PER_IN))


BULLET_SPACE_AFTER_PT = 8


def _add_bullets(
    text_frame,
    bullets: list[str],
    box_width: int,
    box_height: int,
    color=BLACK,
    candidates: tuple[int, ...] = (18, 17, 16),
) -> int:
    """Sizes and fills the bullet text, using real Arial-metric wrapping (textfit.py)
    to pick the largest candidate size that is guaranteed to fit box_height at
    box_width — rather than a word-count guess that could overflow past the box.
    Returns the font size actually used."""
    size = textfit.fit_bullets_font_size(
        bullets, box_width, box_height, space_after_pt=BULLET_SPACE_AFTER_PT, candidates=candidates
    )
    text_frame.word_wrap = True
    text_frame.clear()
    for i, bullet in enumerate(bullets):
        para = text_frame.paragraphs[0] if i == 0 else text_frame.add_paragraph()
        para.text = bullet
        para.level = 0
        para.space_after = Pt(BULLET_SPACE_AFTER_PT)
        for run in para.runs:
            run.font.size = Pt(size)
            run.font.color.rgb = _rgb(color)
    return size


def _add_table(slide, table, left, top, width, max_height) -> int:
    """Adds the table sized to fit within max_height (EMU): textfit.py measures real
    Arial-metric wrapping to pick a font size, per-column widths (proportional to each
    column's actual longest content, not an equal split) and per-row heights that are
    guaranteed to hold their wrapped text. Returns the actual total height (EMU) used,
    so callers can position content that follows it without overlapping it."""
    n_rows = len(table.rows) + 1
    n_cols = len(table.headers)
    font_pt, col_widths, row_heights = textfit.fit_table_layout(
        table.headers, table.rows, width, max_height
    )
    gframe = slide.shapes.add_table(n_rows, n_cols, left, top, width, sum(row_heights))
    tbl = gframe.table
    for c, col_width in enumerate(col_widths):
        tbl.columns[c].width = col_width
    for r, row_height in enumerate(row_heights):
        tbl.rows[r].height = row_height
    for c, header in enumerate(table.headers):
        cell = tbl.cell(0, c)
        cell.text = header
        for para in cell.text_frame.paragraphs:
            for run in para.runs:
                run.font.bold = True
                run.font.size = Pt(font_pt)
                run.font.color.rgb = _rgb("FFFFFF")
        cell.fill.solid()
        cell.fill.fore_color.rgb = _rgb(TUM_BLUE)
    for r, row in enumerate(table.rows, start=1):
        is_highlight = table.highlight_row is not None and (r - 1) == table.highlight_row
        for c, value in enumerate(row):
            cell = tbl.cell(r, c)
            cell.text = value
            for para in cell.text_frame.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(font_pt)
                    run.font.bold = is_highlight
                    run.font.color.rgb = _rgb(TUM_ORANGE if is_highlight else BLACK)
            cell.fill.solid()
            cell.fill.fore_color.rgb = _rgb("F2F2F2" if r % 2 == 0 else "FFFFFF")
    return sum(row_heights)


def _aspect_fit(img_path: Path, box_w: int, box_h: int) -> tuple[int, int, int, int]:
    """Return (left, top, width, height) in EMU, centred, that fits img inside the
    given box (EMU) without cropping any part of the figure."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    box_ratio = box_w / box_h
    img_ratio = iw / ih
    if img_ratio > box_ratio:
        w = box_w
        h = int(box_w / img_ratio)
    else:
        h = box_h
        w = int(box_h * img_ratio)
    return w, h


def _add_picture_fit(slide, img_path: Path, box_left, box_top, box_w, box_h):
    w, h = _aspect_fit(img_path, box_w, box_h)
    left = box_left + (box_w - w) // 2
    top = box_top + (box_h - h) // 2
    return slide.shapes.add_picture(str(img_path), left, top, width=w, height=h)


def _add_takeaway(slide, text: str, left, top, width, max_height, size=16) -> int:
    """Sizes the figure-takeaway caption to what its own text actually needs (via
    textfit.py), rather than a fixed box that a longer takeaway could overflow past
    into the footer. Raises if the text doesn't fit within max_height at 16pt — the
    same floor as bullets. Returns the actual height (EMU) used."""
    textfit.fit_bullets_font_size([text], width, max_height, candidates=(size,))
    box_h = min(textfit.required_height_emu([text], size, width), max_height)
    box = slide.shapes.add_textbox(left, top, width, box_h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.text = text
    for para in tf.paragraphs:
        para.alignment = PP_ALIGN.CENTER
        for run in para.runs:
            run.font.size = Pt(size)
            run.font.italic = True
            run.font.color.rgb = _rgb(TUM_DARK)
    return box_h


def _add_refs_callout(slide, keys: list[str], target_label: str, left, top, width, height) -> None:
    """Numbers each key against FULL_REFERENCE_KEYS. The first len(REFERENCES_SLIDE_KEYS)
    entries of that list are identical, in order, to REFERENCES_SLIDE_KEYS, so a main-deck
    slide's numbers already match the main-deck References slide; a backup slide's numbers
    match the backup-only Full Reference List."""
    if not keys:
        return
    for key in keys:
        if key not in FULL_REFERENCE_KEYS:
            raise ValueError(
                f"Reference key '{key}' is cited on a slide but missing from "
                "FULL_REFERENCE_KEYS in content.py — add it there."
            )
    numbers = [str(FULL_REFERENCE_KEYS.index(k) + 1) for k in keys]
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.text = "[" + ", ".join(numbers) + f"]: see {target_label}"
    for para in tf.paragraphs:
        for run in para.runs:
            run.font.size = Pt(11)
            run.font.color.rgb = _rgb(TUM_GRAY)


def _in(v: float) -> int:
    return int(v * EMU_PER_IN)


# ---------------------------------------------------------------------------
# Slide builders
# ---------------------------------------------------------------------------


def build_title_slide(prs: Presentation, slide_data: Slide, number: int) -> None:
    layout = _get_layout(prs, CONTENT_MASTER_IDX, "Start")
    slide = prs.slides.add_slide(layout)
    _clear_unused_placeholders(
        slide, {PP_PLACEHOLDER.TITLE, PP_PLACEHOLDER.FOOTER, PP_PLACEHOLDER.SLIDE_NUMBER}
    )
    _set_footer_and_number(slide, number)

    title_ph = _ph(slide, PP_PLACEHOLDER.TITLE)
    title_ph.left = _in(0.5)
    title_ph.top = _in(0.9)
    title_ph.width = _in(9.0)
    title_ph.height = _in(1.7)
    title_ph.text_frame.word_wrap = True
    lines = slide_data.title.split("\n")
    title_ph.text_frame.text = lines[0]
    for extra in lines[1:]:
        p = title_ph.text_frame.add_paragraph()
        p.text = extra
    for para in title_ph.text_frame.paragraphs:
        para.alignment = PP_ALIGN.LEFT
        for run in para.runs:
            run.font.size = Pt(30)
            run.font.bold = True
            run.font.color.rgb = _rgb(TUM_BLUE)

    kicker = slide.shapes.add_textbox(_in(0.5), _in(0.4), _in(9.0), _in(0.4))
    kt = kicker.text_frame
    kt.text = "Technical University of Munich, School of Computation, Information and Technology"
    for run in kt.paragraphs[0].runs:
        run.font.size = Pt(12)
        run.font.color.rgb = _rgb(TUM_GRAY)

    body = slide.shapes.add_textbox(_in(0.5), _in(2.75), _in(9.0), _in(1.9))
    bt = body.text_frame
    bt.word_wrap = True
    for i, line in enumerate(slide_data.bullets):
        para = bt.paragraphs[0] if i == 0 else bt.add_paragraph()
        para.text = line
        para.space_after = Pt(6)
        for run in para.runs:
            run.font.size = Pt(15) if i == 0 else Pt(13)
            run.font.bold = i == 0
            run.font.color.rgb = _rgb(TUM_DARK) if i == 0 else _rgb(BLACK)


def build_section_divider(prs: Presentation, title: str, number: int) -> None:
    layout = _get_layout(prs, DIVIDER_MASTER_IDX, "Kapiteltrenner")
    slide = prs.slides.add_slide(layout)
    _clear_unused_placeholders(
        slide, {PP_PLACEHOLDER.TITLE, PP_PLACEHOLDER.FOOTER, PP_PLACEHOLDER.SLIDE_NUMBER}
    )
    _set_footer_and_number(slide, number)
    _set_title(slide, title, size=30)
    title_ph = _ph(slide, PP_PLACEHOLDER.TITLE)
    title_ph.top = _in(2.3)
    title_ph.left = _in(0.5)
    title_ph.width = _in(9.0)
    title_ph.height = _in(1.0)


_CONTENT_TOP = _in(1.55)
_CONTENT_BOTTOM = _in(5.05)
_CONTENT_LEFT = _in(0.35)
_CONTENT_RIGHT = _in(9.65)
_KEEP_TFS = {PP_PLACEHOLDER.TITLE, PP_PLACEHOLDER.FOOTER, PP_PLACEHOLDER.SLIDE_NUMBER}


def _layout_for_slide(prs: Presentation, slide_data: Slide):
    if slide_data.figure is not None and slide_data.bullets:
        return _get_layout(prs, CONTENT_MASTER_IDX, "Zwei Inhalte + Text")
    if slide_data.figure is not None:
        return _get_layout(prs, CONTENT_MASTER_IDX, "große Bilder")
    return _get_layout(prs, CONTENT_MASTER_IDX, "Inhalt")


def _fill_figure_with_bullets(slide, slide_data: Slide) -> None:
    """Two-column layout: bullets (+ optional table) on the left, figure on the right."""
    content_h = _CONTENT_BOTTOM - _CONTENT_TOP
    content_w = _CONTENT_RIGHT - _CONTENT_LEFT
    col_w = int(content_w * 0.56)
    gap = _in(0.15)
    left_w = col_w
    right_left = _CONTENT_LEFT + col_w + gap
    right_w = _CONTENT_RIGHT - right_left

    cursor_top = _CONTENT_TOP
    if slide_data.table:
        # fit_table_layout picks the largest font whose *natural* (wrap-aware) height
        # fits max_h — a generous max_h does not inflate the table, it just avoids
        # needlessly shrinking the font, so the table always ends up at its true
        # minimum height and whatever remains for bullets is the real remainder.
        max_h = _CONTENT_BOTTOM - cursor_top - _in(0.05)
        actual_h = _add_table(slide, slide_data.table, _CONTENT_LEFT, cursor_top, left_w, max_h)
        cursor_top += actual_h + _in(0.15)
    if slide_data.bullets:
        box_h = _CONTENT_BOTTOM - cursor_top - _in(0.05)
        box = slide.shapes.add_textbox(_CONTENT_LEFT, cursor_top, left_w, box_h)
        _add_bullets(box.text_frame, slide_data.bullets, left_w, box_h)

    fig = slide_data.figure
    # Give the takeaway what its own text actually needs first, then let the picture
    # take the rest — the reverse (fixed picture height, whatever's left for the
    # caption) previously let a longer takeaway overflow past a too-small remainder.
    gap = _in(0.03)
    takeaway_h = textfit.required_height_emu([fig.takeaway], 16, right_w)
    pic_h = content_h - takeaway_h - gap
    _add_picture_fit(slide, fig.path, right_left, _CONTENT_TOP, right_w, pic_h)
    takeaway_top = _CONTENT_TOP + pic_h + gap
    _add_takeaway(slide, fig.takeaway, right_left, takeaway_top, right_w, takeaway_h)


def _fill_full_width_figure(slide, slide_data: Slide) -> None:
    """Full-width figure with an optional short table/bullet lead-in above it."""
    content_w = _CONTENT_RIGHT - _CONTENT_LEFT
    cursor_top = _CONTENT_TOP
    if slide_data.table:
        max_h = _CONTENT_BOTTOM - cursor_top - _in(1.5)  # leave room for the figure below
        actual_h = _add_table(slide, slide_data.table, _CONTENT_LEFT, cursor_top, content_w, max_h)
        cursor_top += actual_h + _in(0.1)
    if slide_data.bullets:
        # Short lead-in above the figure: reserve generous room and let the figure
        # take whatever remains, rather than a fixed-per-bullet guess.
        lead_h = _CONTENT_BOTTOM - cursor_top - _in(1.5)
        box = slide.shapes.add_textbox(_CONTENT_LEFT, cursor_top, content_w, lead_h)
        _add_bullets(box.text_frame, slide_data.bullets, content_w, lead_h)
        cursor_top += lead_h

    fig = slide_data.figure
    gap = _in(0.02)
    takeaway_h = textfit.required_height_emu([fig.takeaway], 16, content_w)
    remaining_h = _CONTENT_BOTTOM - cursor_top - takeaway_h - gap
    _add_picture_fit(slide, fig.path, _CONTENT_LEFT, cursor_top, content_w, remaining_h)
    takeaway_top = cursor_top + remaining_h + gap
    _add_takeaway(slide, fig.takeaway, _CONTENT_LEFT, takeaway_top, content_w, takeaway_h)


def _fill_text_only(slide, slide_data: Slide) -> None:
    """Table and/or bullets, no figure, stacked full-width."""
    content_w = _CONTENT_RIGHT - _CONTENT_LEFT
    cursor_top = _CONTENT_TOP
    if slide_data.table:
        # Reserve room for bullets below when there are any; otherwise the table gets
        # the whole space down to just above the footer (e.g. a dense data table with
        # nothing else on the slide, such as the full RQ3 ablation scorecard).
        if slide_data.bullets:
            max_h = _CONTENT_BOTTOM - cursor_top - _in(1.2)
        else:
            max_h = _in(5.2) - cursor_top
        actual_h = _add_table(slide, slide_data.table, _CONTENT_LEFT, cursor_top, content_w, max_h)
        cursor_top += actual_h + _in(0.2)
    if slide_data.bullets:
        box_h = _CONTENT_BOTTOM - cursor_top
        box = slide.shapes.add_textbox(_CONTENT_LEFT, cursor_top, content_w, box_h)
        _add_bullets(box.text_frame, slide_data.bullets, content_w, box_h)


def build_content_slide(
    prs: Presentation, slide_data: Slide, number: int, refs_target_label: str = "References"
) -> None:
    layout = _layout_for_slide(prs, slide_data)
    slide = prs.slides.add_slide(layout)
    _clear_unused_placeholders(slide, _KEEP_TFS)
    _set_footer_and_number(slide, number)
    _set_title(slide, slide_data.title)

    if slide_data.figure is not None and slide_data.bullets:
        _fill_figure_with_bullets(slide, slide_data)
    elif slide_data.figure is not None:
        _fill_full_width_figure(slide, slide_data)
    else:
        _fill_text_only(slide, slide_data)

    if slide_data.refs:
        content_w = _CONTENT_RIGHT - _CONTENT_LEFT
        _add_refs_callout(
            slide,
            slide_data.refs,
            refs_target_label,
            _CONTENT_LEFT,
            _in(5.05),
            content_w,
            _in(0.25),
        )

    if slide_data.notes:
        notes_slide = slide.notes_slide
        notes_slide.notes_text_frame.text = f"[~{slide_data.seconds}s] {slide_data.notes}"


_REF_FONT_CANDIDATES = (11, 10, 9, 8)


def _build_one_references_slide(
    prs: Presentation, chunk_keys: list[str], refs, start_index: int, title: str, number: int
) -> None:
    layout = _get_layout(prs, CONTENT_MASTER_IDX, "Inhalt")
    slide = prs.slides.add_slide(layout)
    _clear_unused_placeholders(slide, _KEEP_TFS)
    _set_footer_and_number(slide, number)
    _set_title(slide, title, size=24)

    left, top, width = _in(0.35), _in(1.5), _in(9.3)
    max_height = _in(5.2) - top
    # Numbers continue the global [n] sequence (start_index), matching the callouts on
    # other slides, which index into FULL_REFERENCE_KEYS regardless of which physical
    # references slide a given entry ends up on.
    lines = [f"[{start_index + i + 1}] {refs[k].formatted()}" for i, k in enumerate(chunk_keys)]
    box = slide.shapes.add_textbox(left, top, width, max_height)
    _add_bullets(box.text_frame, lines, width, max_height, candidates=_REF_FONT_CANDIDATES)


def build_references_slide(prs: Presentation, keys: list[str], title: str, number: int) -> int:
    """Renders the reference list, splitting across as many slides as needed if it
    does not fit on one even at the smallest candidate size (11-8pt) — better than
    forcing illegibly small text or letting the last entries overflow the footer, both
    of which the previous fixed-height, fixed-11pt version could silently do. Returns
    the number of slides used, so the caller can advance its slide-number counter."""
    refs = load_references(keys)
    width, max_height = _in(9.3), _in(5.2) - _in(1.5)

    def fits(chunk: list[str], start_index: int) -> bool:
        lines = [f"[{start_index + i + 1}] {refs[k].formatted()}" for i, k in enumerate(chunk)]
        try:
            textfit.fit_bullets_font_size(
                lines,
                width,
                max_height,
                space_after_pt=BULLET_SPACE_AFTER_PT,
                candidates=_REF_FONT_CANDIDATES,
            )
            return True
        except ValueError:
            return False

    # Split into the fewest equal-ish chunks that each fit, rather than a fixed count.
    n_chunks = 1
    while True:
        chunk_size = -(-len(keys) // n_chunks)  # ceil division
        chunks = [keys[i : i + chunk_size] for i in range(0, len(keys), chunk_size)]
        starts = [i * chunk_size for i in range(len(chunks))]
        if all(fits(c, s) for c, s in zip(chunks, starts, strict=True)):
            break
        n_chunks += 1
        if n_chunks > len(keys):
            raise ValueError(
                f"Could not fit references onto slides even one entry per slide "
                f"(title={title!r}) — a single reference is too long for the slide."
            )

    for i, (chunk, start) in enumerate(zip(chunks, starts, strict=True)):
        slide_title = title if len(chunks) == 1 else f"{title} ({i + 1}/{len(chunks)})"
        _build_one_references_slide(prs, chunk, refs, start, slide_title, number + i)
    return len(chunks)


def main() -> None:
    prs = _load_template_as_presentation()

    n = 1
    build_title_slide(prs, TITLE_SLIDE, n)
    n += 1
    for slide_data in MAIN_SLIDES:
        build_content_slide(prs, slide_data, n)
        n += 1
    n += build_references_slide(prs, REFERENCES_SLIDE_KEYS, "References", n)

    for section_title, slides in BACKUP_SECTIONS:
        build_section_divider(prs, section_title, n)
        n += 1
        for slide_data in slides:
            build_content_slide(prs, slide_data, n, refs_target_label="Full Reference List")
            n += 1

    n += build_references_slide(prs, FULL_REFERENCE_KEYS, "Full Reference List", n)

    prs.save(str(OUTPUT))
    print(f"wrote {OUTPUT} ({n - 1} slides)")


if __name__ == "__main__":
    main()
