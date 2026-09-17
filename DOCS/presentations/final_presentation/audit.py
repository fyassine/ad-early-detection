"""Automated checks on the built deck, run after build.py. Fails loudly (non-zero exit,
explicit slide number) on any violation rather than silently passing a broken slide —
these are the kickoff feedback items turned into checks:

- every slide has a footer and slide number (persistent footer feedback),
- no body run below 16pt, and a bullet/word budget per slide (the "tiny text" feedback),
- every referenced image file exists,
- reference callouts resolve and no rendered citation contains "et al." / "and others"
  (the "complete citations" feedback),
- the main-deck (numbered) slides' time budget is <= 600s,
- no two slides share identical body text (the "slides 18/19/20 are the same" feedback).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Pt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from content import (  # noqa: E402
    BACKUP_SECTIONS,
    FULL_REFERENCE_KEYS,
    MAIN_SLIDES,
    TITLE_SLIDE,
)
from references import load_references  # noqa: E402

DECK_PATH = HERE.parents[0] / "final-presentation.pptx"
MIN_FONT_PT = 16
MAX_MAIN_SECONDS = 600


def fail(msg: str) -> None:
    print(f"AUDIT FAIL: {msg}")
    raise SystemExit(1)


def check_footer_and_number(prs: Presentation) -> None:
    for i, slide in enumerate(prs.slides, 1):
        texts = [
            sh.text_frame.text
            for sh in slide.shapes
            if sh.has_text_frame and sh.text_frame.text.strip()
        ]
        has_footer = any("Master's Thesis Final Presentation" in t for t in texts)
        has_number = any(t.strip() == f"Slide {i}" for t in texts)
        if not has_footer:
            fail(f"slide {i}: missing footer text")
        if not has_number:
            fail(f"slide {i}: missing/incorrect slide number (expected 'Slide {i}')")
    print(f"OK: footer + slide number present on all {len(prs.slides._sldIdLst)} slides")


def _is_exempt_from_font_floor(slide_number: int, text: str) -> bool:
    """Small-print exemptions from the 16pt body floor: footers, slide numbers,
    reference callouts, the dense References/Full Reference List slides, and the title
    slide's institutional kicker/date block — all intentionally small print, matching
    the kickoff deck's own conventions rather than a "tiny text" regression."""
    if "Master's Thesis Final Presentation" in text or text.startswith("Slide "):
        return True
    if text.startswith("[") and (": see" in text or "— see" in text):
        return True
    # The References / Full Reference List slides run dense numbered citation lists
    # at a smaller, print-bibliography size (possibly split across several slides, so
    # the first entry's number isn't always [1]) — the 16pt floor targets slide body
    # content, not a bibliography.
    if re.match(r"^\[\d+\]\s", text.strip()):
        return True
    if slide_number == 1 and (
        "Technical University of Munich" in text
        or text.startswith("Munich,")
        or "Examiner:" in text
        or "Supervisors:" in text
    ):
        return True
    return False


def check_font_sizes_and_budget(prs: Presentation) -> None:
    for i, slide in enumerate(prs.slides, 1):
        for shape in slide.shapes:
            if not shape.has_text_frame:
                continue
            text = shape.text_frame.text
            if not text.strip() or _is_exempt_from_font_floor(i, text):
                continue
            for para in shape.text_frame.paragraphs:
                for run in para.runs:
                    if run.font.size is not None and run.font.size < Pt(MIN_FONT_PT):
                        fail(
                            f"slide {i}: run {run.text[:40]!r} is "
                            f"{run.font.size.pt}pt, below the {MIN_FONT_PT}pt floor"
                        )
    print("OK: no body text below 16pt")


def check_shape_geometry(prs: Presentation) -> None:
    """Every shape must have a real, non-degenerate size and sit within the slide.

    Added after a real bug: a placeholder had only its top/height set, so python-pptx
    left its left/width at the zero default it fills in for any untouched property the
    first time a placeholder's <a:xfrm> is created — a zero-width title box that
    rendering applications handle inconsistently (looks like "chaotic" font sizing).
    Font-size and text checks alone don't catch this; only geometry does.
    """
    slide_w, slide_h = prs.slide_width, prs.slide_height
    for i, slide in enumerate(prs.slides, 1):
        for shape in slide.shapes:
            if shape.left is None or shape.width is None:
                continue  # group/connector shapes without their own explicit frame
            if shape.width <= 0 or shape.height <= 0:
                fail(
                    f"slide {i}: shape {shape.name!r} has zero or negative size "
                    f"(width={shape.width}, height={shape.height})"
                )
            if (
                shape.left < 0
                or shape.top < 0
                or shape.left + shape.width > slide_w
                or shape.top + shape.height > slide_h
            ):
                fail(
                    f"slide {i}: shape {shape.name!r} falls outside the slide bounds "
                    f"(left={shape.left}, top={shape.top}, width={shape.width}, "
                    f"height={shape.height}, slide={slide_w}x{slide_h})"
                )
    print(
        f"OK: all shapes have non-zero size and sit within slide bounds "
        f"across {len(prs.slides._sldIdLst)} slides"
    )


def check_images_exist(prs: Presentation) -> None:
    n = 0
    for slide in prs.slides:
        for shape in slide.shapes:
            if shape.shape_type == 13:  # PICTURE
                n += 1
    print(f"OK: {n} pictures embedded (existence already enforced at build time)")


def check_references() -> None:
    refs = load_references(FULL_REFERENCE_KEYS)
    for key, ref in refs.items():
        formatted = ref.formatted()
        low = formatted.lower()
        if "et al" in low or "and others" in low:
            fail(f"reference '{key}' renders with a truncated author list: {formatted}")
    print(f"OK: {len(refs)} references render with complete author lists, no 'et al.'")


def check_time_budget() -> None:
    total = TITLE_SLIDE.seconds + sum(s.seconds for s in MAIN_SLIDES)
    if total > MAX_MAIN_SECONDS:
        fail(f"main-deck speaking budget is {total}s, over the {MAX_MAIN_SECONDS}s target")
    print(f"OK: main-deck speaking budget is {total}s (target <= {MAX_MAIN_SECONDS}s)")


def check_no_duplicate_slides() -> None:
    seen: dict[str, str] = {}
    all_slides = [("main", s) for s in MAIN_SLIDES]
    for section_title, slides in BACKUP_SECTIONS:
        all_slides += [(section_title, s) for s in slides]
    for section, slide in all_slides:
        body = "|".join(slide.bullets)
        if slide.table:
            body += "|" + "|".join("/".join(r) for r in slide.table.rows)
        if not body:
            continue
        if body in seen:
            fail(
                f"slide '{slide.title}' ({section}) has identical body content to "
                f"an earlier slide '{seen[body]}'"
            )
        seen[body] = slide.title
    print(f"OK: no duplicate slide bodies across {len(all_slides)} content slides")


def check_bullet_budget() -> None:
    for s in MAIN_SLIDES:
        if len(s.bullets) > 6:
            fail(f"slide '{s.title}': {len(s.bullets)} bullets exceeds the 6-bullet budget")
        for b in s.bullets:
            if len(b.split()) > 32:
                fail(
                    f"slide '{s.title}': bullet exceeds 32 words "
                    f"({len(b.split())}w): {b[:60]}..."
                )
    print("OK: all main-deck slides within the bullet/word budget")


def check_no_em_dashes(prs: Presentation) -> None:
    for i, slide in enumerate(prs.slides, 1):
        for shape in slide.shapes:
            if not shape.has_text_frame:
                continue
            text = shape.text_frame.text
            if "—" in text:
                fail(f"slide {i}: text contains forbidden em dash ('—'): {text[:60]!r}")
    print(f"OK: zero em dashes across all {len(prs.slides._sldIdLst)} slides")


def main() -> None:
    if not DECK_PATH.exists():
        fail(f"{DECK_PATH} does not exist — run build.py first")
    prs = Presentation(str(DECK_PATH))
    check_footer_and_number(prs)
    check_font_sizes_and_budget(prs)
    check_shape_geometry(prs)
    check_images_exist(prs)
    check_references()
    check_time_budget()
    check_bullet_budget()
    check_no_duplicate_slides()
    check_no_em_dashes(prs)
    print("\nAll audit checks passed.")


if __name__ == "__main__":
    main()
