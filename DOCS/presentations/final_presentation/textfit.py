"""Text-measurement-based sizing for the deck's bullet boxes and tables.

The first render of the deck (via a temporary aspose-slides visual check, after fixing
a zero-width title bug) showed a second class of bug: bullet and table-cell sizing was
based on crude word/row-count heuristics that don't match how the real Arial font wraps
at a given box width, causing bullets to overflow past their box (into the footer) and a
table's cursor-advance to undershoot its real wrapped height (the next block overlapping
the table). This module replaces those heuristics with actual glyph-metric measurement
against the real Arial TTF the deck renders with (`/usr/share/fonts/truetype/
msttcorefonts/`), so a box is sized to what the text actually needs rather than guessed.

Every "does this fit" function here raises loudly (per `.claude/rules/errors.md`'s
fail-loudly convention already used elsewhere in this builder) when content doesn't fit
even at the stated floor font size — that means the slide's content needs to be shortened
or split, not silently shrunk past readability or left to overflow.
"""

from __future__ import annotations

from pathlib import Path

from PIL import ImageFont

_FONT_DIR = Path("/usr/share/fonts/truetype/msttcorefonts")
ARIAL_REGULAR = _FONT_DIR / "Arial.ttf"
ARIAL_BOLD = _FONT_DIR / "Arial_Bold.ttf"

if not ARIAL_REGULAR.exists() or not ARIAL_BOLD.exists():
    raise RuntimeError(
        f"Expected Arial TTFs at {_FONT_DIR} for text-fit measurement (matches the "
        "deck's actual font) — install ttf-mscorefonts-installer or point ARIAL_REGULAR/"
        "ARIAL_BOLD at an available Arial-metric-compatible font."
    )

# PowerPoint's default single line spacing renders at ~1.2x the font's em size for
# Arial; a small margin on top of that (1.22) covers minor renderer-to-renderer drift.
LINE_HEIGHT_FACTOR = 1.22
# Default python-pptx text-box internal margins: 0.1in left/right, 0.05in top/bottom.
BOX_INSET_LR_PT = 2 * 0.1 * 72
BOX_INSET_TB_PT = 2 * 0.05 * 72
# Default table cell internal margins: 0.1in left/right, 0.05in top/bottom (per cell).
CELL_INSET_LR_PT = 2 * 0.1 * 72
CELL_INSET_TB_PT = 2 * 0.05 * 72

_font_cache: dict[tuple[Path, int], ImageFont.FreeTypeFont] = {}


def _font(pt_size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = ARIAL_BOLD if bold else ARIAL_REGULAR
    key = (path, pt_size)
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(str(path), pt_size)
    return _font_cache[key]


def text_width_pt(text: str, pt_size: int, bold: bool = False) -> float:
    bbox = _font(pt_size, bold).getbbox(text)
    return bbox[2] - bbox[0]


def wrap_line_count(text: str, pt_size: int, max_width_pt: float, bold: bool = False) -> int:
    """Greedy word-wrap simulation at the real font metrics; returns line count."""
    words = text.split()
    if not words:
        return 1
    lines = 1
    line = words[0]
    for word in words[1:]:
        candidate = f"{line} {word}"
        if text_width_pt(candidate, pt_size, bold) <= max_width_pt:
            line = candidate
        else:
            lines += 1
            line = word
    return lines


def _required_text_height_pt(
    bullets: list[str], font_pt: int, usable_width_pt: float, space_after_pt: float
) -> float:
    total_pt = sum(
        wrap_line_count(b, font_pt, usable_width_pt) * font_pt * LINE_HEIGHT_FACTOR for b in bullets
    )
    total_pt += space_after_pt * max(len(bullets) - 1, 0)
    return total_pt


def fit_bullets_font_size(
    bullets: list[str],
    box_width_emu: int,
    box_height_emu: int,
    space_after_pt: float = 10,
    candidates: tuple[int, ...] = (18, 17, 16),
) -> int:
    """Largest candidate font size at which every bullet's wrapped text fits within
    the box. Raises if even the smallest candidate (the 16pt floor) doesn't fit."""
    usable_width_pt = box_width_emu / 12700 - BOX_INSET_LR_PT
    usable_height_pt = box_height_emu / 12700 - BOX_INSET_TB_PT
    for size in candidates:
        total_pt = _required_text_height_pt(bullets, size, usable_width_pt, space_after_pt)
        if total_pt <= usable_height_pt:
            return size
    raise ValueError(
        f"{len(bullets)} bullet(s) do not fit within a "
        f"{box_width_emu / 914400:.2f}in x {box_height_emu / 914400:.2f}in box even at "
        f"the {candidates[-1]}pt floor. Shorten the bullets, split the slide, or "
        "enlarge the box."
    )


def required_height_emu(
    bullets: list[str], font_pt: int, box_width_emu: int, space_after_pt: float = 10
) -> int:
    """The exact height (EMU) `bullets` need at font_pt within box_width_emu — use
    this to size a box tightly once fit_bullets_font_size has picked a font size."""
    usable_width_pt = box_width_emu / 12700 - BOX_INSET_LR_PT
    total_pt = _required_text_height_pt(bullets, font_pt, usable_width_pt, space_after_pt)
    return int((total_pt + BOX_INSET_TB_PT) * 12700)


def table_column_widths_pt(
    headers: list[str], rows: list[list[str]], font_pt: int, total_width_pt: float
) -> list[float]:
    """Column widths proportional to each column's longest rendered text, so a short
    numeric column (e.g. 'n') doesn't take the same third as a long prose column —
    the equal-width split that made 'Composition' wrap even in its own header."""
    n_cols = len(headers)
    max_w = [
        max(
            text_width_pt(headers[c], font_pt, bold=True),
            *(text_width_pt(row[c], font_pt) for row in rows),
        )
        for c in range(n_cols)
    ]
    total = sum(max_w)
    min_share = 0.14  # no column collapses below this, even if its content is short
    raw_shares = [max(w / total, min_share) for w in max_w]
    norm = sum(raw_shares)
    return [total_width_pt * (s / norm) for s in raw_shares]


def fit_table_layout(
    headers: list[str],
    rows: list[list[str]],
    total_width_emu: int,
    max_height_emu: int,
    candidates: tuple[int, ...] = (15, 14, 13, 12, 11),
) -> tuple[int, list[int], list[int]]:
    """Returns (font_pt, column_widths_emu, row_heights_emu) — header row first — for
    the largest candidate font size whose real wrapped row heights fit max_height_emu.
    Raises if even the 11pt floor doesn't fit: split the table or drop rows instead."""
    total_width_pt = total_width_emu / 12700
    max_height_pt = max_height_emu / 12700

    for font_pt in candidates:
        col_widths_pt = table_column_widths_pt(headers, rows, font_pt, total_width_pt)

        def row_height_pt(
            cells: list[str],
            bold: bool = False,
            _font_pt: int = font_pt,
            _col_widths_pt: list[float] = col_widths_pt,
        ) -> float:
            lines = max(
                wrap_line_count(str(v), _font_pt, _col_widths_pt[c] - CELL_INSET_LR_PT, bold=bold)
                for c, v in enumerate(cells)
            )
            return lines * _font_pt * LINE_HEIGHT_FACTOR + CELL_INSET_TB_PT

        header_h_pt = row_height_pt(headers, bold=True)
        row_h_pt = [row_height_pt(row) for row in rows]
        total_h_pt = header_h_pt + sum(row_h_pt)
        if total_h_pt <= max_height_pt:
            col_widths_emu = [int(w * 12700) for w in col_widths_pt]
            row_heights_emu = [int(header_h_pt * 12700)] + [int(h * 12700) for h in row_h_pt]
            return font_pt, col_widths_emu, row_heights_emu

    raise ValueError(
        f"Table with {len(rows) + 1} rows does not fit within "
        f"{max_height_pt:.0f}pt even at the {candidates[-1]}pt floor. Reduce the row "
        "count, shorten cell text, or split the table across two slides."
    )
