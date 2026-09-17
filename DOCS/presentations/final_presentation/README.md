# Final defense deck — generator

Builds `DOCS/presentations/final-presentation.pptx` from `THESIS/` content, on top of
`DOCS/presentations/template.potx` (the official TUM corporate-design master). Nothing
in this deck is hand-authored in PowerPoint — every number, claim and reference is data
in `content.py` and `references.py`, so re-running the build after an edit reproduces the
whole deck byte-for-byte from source.

## Rebuild

```bash
source .venv/bin/activate   # from the repo root
python DOCS/presentations/final_presentation/render_tikz.py   # only if assets/*.png are missing or stale
python DOCS/presentations/final_presentation/build.py
python DOCS/presentations/final_presentation/audit.py
```

`render_tikz.py` renders the four TikZ diagrams straight from `THESIS/figures/*.tex`
(graph-construction pipeline, spatial-vs-temporal schematic, TFGN architecture, ablation
sequence) via `tectonic` + `pdftoppm`, using `tikz_preview.tex` — a standalone wrapper
that mirrors `THESIS/settings.tex`'s package order and TUM colour macros without touching
`THESIS/` itself. Its output lands in `assets/` and is checked into
neither `.gitignore`'d nor required at every build — only re-run it if a figure's `.tex`
source changes.

`build.py` copies `template.potx`, patches its one "template" vs. "presentation"
content-type string (`.potx` files are not directly openable by python-pptx), strips its
22 German sample slides, and adds every slide from `content.py` using the template's own
layouts (`Start`, `Inhalt`, `Zwei Inhalte + Text`, `große Bilder`, `Kapiteltrenner`) so the
TUM branding, footer/slide-number geometry, theme colours and Arial typeface all come
from the template rather than being reinvented.

`audit.py` fails loudly (exit 1, naming the offending slide) if: a slide is missing its
footer or slide number; any body text renders below 16pt; a bullet exceeds the
budget; a reference renders with "et al." or a truncated author list; the main-deck
speaking-time budget exceeds 600s; or two slides share identical body text.

## Editing content

All prose, numbers and figure choices live in `content.py` — edit there, not in
PowerPoint. `MAIN_SLIDES` is the 10-minute deck (title + 12 slides + references, ~50s
each); `BACKUP_SECTIONS` is the Q&A backup material, grouped under section dividers.
Every number is sourced from `THESIS/chapters/`, `THESIS/OUTLINE.md`, or a rendered
`THESIS/figures/*.png|.pdf` — re-verify against those files before changing a number, per
the thesis's own "verify before stating" discipline (`.claude/rules/thesis.md` §2), which
this deck restates rather than reinterprets.

`references.py` reads `THESIS/bibliography.bib` directly. Three keys
(`jessen2018delcode`, `jack2008adni`, `lamontagne2019oasis3`) use `and others` in the
`.bib` file itself; their full author lists (verified against the publisher record /
PubMed) are supplied via `AUTHOR_OVERRIDES` in `references.py` rather than by editing
`THESIS/bibliography.bib`, which is out of scope for this presentation task. Two further
`.bib` entries with the same issue (`esteban2019fmriprep`, `rasero2017permanova`) are not
cited anywhere in the compiled thesis and are not referenced by this deck.

## Known simplifications

- Slide 5 ("Data") shows one distribution figure
  (`fig_pooled_adni_delcode_distribution.png`); the thesis pairs it with a second
  (`fig_heldout_pooled_vs_oasis3.png`) — that second comparison is covered instead by the
  RQ4 slide's per-cohort figure, to keep slide 5 to one clear figure at readable size.
- No visual (rendered-slide) proofing was possible in this environment — no
  PowerPoint/LibreOffice is installed here. `audit.py` checks geometry, font sizes and
  text programmatically, but open the deck in PowerPoint/LibreOffice at 100% and read
  every slide before presenting.
- `THESIS/bibliography.bib`'s `rasero2017permanova` entry's listed authors (Rasero,
  Alonso-Montes, Diez) do not match the actual authors of the paper at that DOI (Rasero,
  Amoroso, La Rocca, Tangaro, Bellotti, Stramaglia, per the publisher record) — a
  pre-existing thesis bibliography issue, unrelated to this deck since that entry is
  unused by the compiled thesis, noted here rather than silently fixed.
