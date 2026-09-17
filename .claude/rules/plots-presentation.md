# TUM Presentation Figures — `DOCS/plots_final_presentation/`

> Applies to every notebook, script, and figure file inside
> [`DOCS/plots_final_presentation/`](file:///mnt/e/fyassine/ad-early-detection/DOCS/plots_final_presentation).
>
> **This rule replaces [`plots.md`](file:///mnt/e/fyassine/ad-early-detection/.claude/rules/plots.md)
> for that folder.** Parts 1–7 of `plots.md` (Courier New typography, mm journal-column
> sizing, Okabe–Ito palette) target print/journal figures and do **not** apply here — this
> folder targets slides projected from `template.potx`, the TUM corporate-design PowerPoint
> template, and needs different typography, colour, and sizing rules. The one part of
> `plots.md` that still applies unchanged is its **Part 8 (Text Visibility &
> Anti-Occlusion Rules)** — canonical copy in
> [`.agents/rules/plots.md`](file:///mnt/e/fyassine/ad-early-detection/.agents/rules/plots.md)
> — every text label placed on a presentation figure still needs a halo or bbox and
> `zorder >= 8`.
>
> **Notebook location policy**: presentation figures get their notebook/script **inside
> `DOCS/plots_final_presentation/`**, not in `DOCS/plots_notebooks/` (that folder is for the
> `plots.md` / journal-figure workflow only).
>
> **Shared style module**: import
> [`tum_plotstyle.py`](file:///mnt/e/fyassine/ad-early-detection/DOCS/plots_final_presentation/tum_plotstyle.py)
> (same directory) rather than redefining rcParams or hex colours locally. It is the single
> source of truth for the palette, slide-placeholder sizes, and export helper described
> below.

---

## 1. Template facts (verified against `template.potx`)

Do not re-derive these by opening the `.potx` again — they are extracted once here.

| Property | Value |
|---|---|
| Slide size | 10.0 × 5.625 in (254 × 142.9 mm), 16:9 |
| Theme in use | "Inhalt" (`ppt/theme/theme4.xml`) — the other 8 themes bundled in the file are unused master variants (chapter-divider black/blue, a leftover "Larissa-Design" Calibri theme); ignore them |
| Font | Arial (major & minor) |
| Title placeholder ("Inhalt" layout) | (0.35, 1.06) in, 9.31 × 0.45 in, 25 pt |
| Content placeholder ("Inhalt" layout) | (0.35, 1.75) in, **9.31 × 3.39 in** |
| Two-content placeholders ("zwei Inhalte" layout) | **4.57 × 3.39 in** each, at x = 0.35 and x = 5.08 in |
| Picture placeholder ("große Bilder" layout) | full-width, **10.0 × 3.29 in**, at y = 2.33 in |
| Body text sizes | 16 pt (levels 1–2), 14 pt (levels 3–5) |
| Footer / slide number | 11 pt |

`tum_plotstyle.SLIDE` encodes the three placeholder sizes as `"full"`, `"half"`, `"banner"`.

## 2. Typography

- `font.family = "Arial"` (fallback `Liberation Sans` if Arial is unavailable on the
  render host). **Never Courier New** — that is the `plots.md` journal convention, not
  this one.
- Minimum sizes, because figures are projected, not printed at reading distance. Keep
  them close together (12–14 pt) rather than spread out — axis/tick labels should read as
  part of the same figure as the in-figure annotations, not visually dominate over them:
  - axis/label text ≥ **14 pt**
  - tick labels ≥ **13 pt**
  - in-figure annotations/callouts ≥ **12 pt**
- No in-figure title — the slide's own title placeholder carries it. A figure that
  duplicates the slide title in its own `ax.set_title()` is redundant chartjunk.
- `tum_plotstyle.apply_style()` sets all of the above; call it once per notebook before
  creating any figure.

## 3. Colour — TUM corporate palette

Use only colours from the palette below (all exported as named constants in
`tum_plotstyle.py`); do not introduce arbitrary hex values.

| Constant | Hex | Role |
|---|---|---|
| `TUM_BLUE` | `#0065BD` | primary series / single saturated accent |
| `TUM_BLUE_DARK` | `#005293` | secondary emphasis |
| `TUM_BLUE_DARKER` | `#003359` | darkest — emphasis markers (e.g. a baseline point) |
| `TUM_BLUE_LIGHT` | `#64A0C8` | light fill / tertiary line |
| `TUM_BLUE_LIGHTER` | `#98C6EA` | lightest fill / background band |
| `TUM_ORANGE` | `#E37222` | secondary series (blue/orange is the default 2-series pair) |
| `TUM_GREEN` | `#A2AD00` | tertiary series only — **never pair with orange/red as the
  sole distinguishing cue** (both read similarly under red-green colour-vision deficiency) |
| `TUM_GREY` | `#DAD7CB` | neutral fill |
| `TUM_BLACK` / `TUM_WHITE` | `#000000` / `#FFFFFF` | text / background |

`tum_plotstyle.py` also exports desaturated neutrals (`TUM_MUTED_TEAL`, `TUM_PALE_BLUE`,
`TUM_AXIS_GREY`, `TUM_TEXT_GREY`, `TUM_THRESHOLD_GREY`) for de-emphasised elements —
reference lines, muted secondary trajectories, axis text. These are tonal variants of the
palette, not additional hues, and do not count against the budget below.

- At most 3 saturated hues per figure; prefer 1 saturated accent (`TUM_BLUE`) against
  muted/neutral supporting tones when the message is "one series matters."
- Continuous data: `viridis` or `cividis`, never `jet` or a red-green diverging map.
- Every figure must still be interpretable in greyscale (check contrast, not just hue).

## 4. Sizing

Create figures **at their target placeholder size** via `tum_plotstyle.slide_fig(kind)` —
`"full"` (9.31 × 3.39 in), `"half"` (4.57 × 3.39 in), or `"banner"` (10.0 × 3.29 in). Sizing
at creation time, rather than stretching a differently-proportioned figure to fit when
embedding, keeps the point sizes set in §2 accurate on the projected slide.

## 5. Declutter for slides

- Top/right spines off; no legend frame (`legend.frameon = False`, set by
  `apply_style()`).
- Prefer direct end-of-line/point labels over a legend box when there are ≤ 3 series.
- White figure/axes background (the template is white; do not shade the figure canvas).
- Minimal or no gridlines; no chartjunk (drop shadows, 3D, pie charts — same as
  `plots.md` principle 7).
- `fig.tight_layout()` or `constrained_layout=True` so nothing clips at the placeholder
  edge.

## 6. Export

Every figure ships as all three, same basename as the source notebook/script:

- `.pdf` and `.svg` — vector, `pdf.fonttype = 42`, `svg.fonttype = 'none'` (text stays
  text/editable)
- `.png` at **300 dpi** — PowerPoint-embeddable raster fallback

`tum_plotstyle.save_slide_figure(fig, out_dir, stem)` writes all three in one call.

## 7. Embedding into the deck

`template.potx` cannot be opened directly by `python-pptx` (it is a template, not a
presentation) — save/duplicate it as a `.pptx` first, then:

```python
from pptx import Presentation
from pptx.util import Inches

prs = Presentation("presentation.pptx")  # a .pptx derived from template.potx
layout = next(l for l in prs.slide_masters[0].slide_layouts if l.name == "Inhalt")
slide = prs.slides.add_slide(layout)
slide.shapes.title.text = "..."
slide.shapes.add_picture(
    "figure.png", Inches(0.35), Inches(1.75), width=Inches(9.31)
)  # matches the "Inhalt" content placeholder exactly — see §1
```

Pick the layout by name (`"Inhalt"`, `"zwei Inhalte"`, `"große Bilder"`) and the matching
placeholder geometry from §1. Ignore the "Larissa-Design" masters — they are unused Office
defaults bundled in the template file, not part of the TUM design.

## 8. Audit checklist

Before treating a presentation figure as done:

- [ ] `font.family` is Arial (never Courier New) and no text is smaller than the §2 minimums
- [ ] Only palette colours from §3 are used; ≤ 3 saturated hues; no red/green-only contrast
- [ ] Figure was created at a named placeholder size (§4), not rescaled after the fact
- [ ] Top/right spines off, no legend frame, no chartjunk (§5)
- [ ] `.pdf` + `.svg` + `.png@300dpi` all exported via `save_slide_figure` (§6)
- [ ] Every on-figure text label has a halo or white bbox and `zorder >= 8`
      (`plots.md` Part 8 — still mandatory here)
- [ ] Viewed at 100% on a 16:9 slide (not just inline in the notebook) before calling it done
