"""Reference formatting for the final defense deck.

Reads THESIS/bibliography.bib directly (single source of truth for venue/year/DOI) and
renders complete Vancouver-style citation strings. Three entries in the .bib file use
"and others" instead of a full author list (jessen2018delcode, jack2008adni,
lamontagne2019oasis3); their full author lists, verified against the publisher record /
PubMed, are supplied here via AUTHOR_OVERRIDES rather than by editing the thesis's own
bibliography file, which is out of scope for this presentation task.

Two further ".bib" entries also carry "and others" (esteban2019fmriprep,
rasero2017permanova) but are not cited anywhere in the compiled thesis, so they are never
referenced by this deck and are left untouched.

Per the professor's kickoff feedback ("no et al."), rendering refuses loudly if a bib
entry's author field still contains a truncation marker after overrides are applied.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

BIB_PATH = Path(__file__).resolve().parents[3] / "THESIS" / "bibliography.bib"

# Full author lists for .bib entries that use "and others", verified against the
# publisher page / PubMed record for the exact DOI in the .bib entry. Order matches the
# published author order.
AUTHOR_OVERRIDES: dict[str, str] = {
    "jessen2018delcode": (
        "Jessen, Frank and Spottke, Annika and Boecker, Henning and Brosseron, Frederic "
        "and Buerger, Katharina and Catak, Cihan and Fliessbach, Klaus and Franke, "
        "Christiana and Fuentes, Manuel and Heneka, Michael T. and Janowitz, Daniel and "
        "Kilimann, Ingo and Laske, Christoph and Menne, Felix and Nestor, Peter and "
        "Peters, Oliver and Priller, Josef and Pross, Verena and Ramirez, Alfredo and "
        "Schneider, Anja and Speck, Oliver and Spruth, Eike Jakob and Teipel, Stefan and "
        "Vukovich, Ruth and Westerteicher, Christine and Wiltfang, Jens and Wolfsgruber, "
        "Steffen and Wagner, Michael and Düzel, Emrah"
    ),
    "jack2008adni": (
        "Jack, Clifford R. and Bernstein, Matt A. and Fox, Nick C. and Thompson, Paul "
        "and Alexander, Gene and Harvey, Danielle and Borowski, Bret and Britson, Paula "
        "J. and Whitwell, Jennifer L. and Ward, Chadwick and Dale, Anders M. and "
        "Felmlee, Joel P. and Gunter, Jeffrey L. and Hill, Derek L. G. and Killiany, Ron "
        "and Schuff, Norbert and Fox-Bosetti, Sabrina and Lin, Chen and Studholme, Colin "
        "and DeCarli, Charles S. and Krueger, Gunnar and Ward, Heidi A. and Metzger, "
        "Gregory J. and Scott, Katherine T. and Mallozzi, Richard and Blezek, Daniel and "
        "Levy, Joshua and Debbins, Josef P. and Fleisher, Adam S. and Albert, Marilyn "
        "and Green, Robert and Bartzokis, George and Glover, Gary and Mugler, John and "
        "Weiner, Michael W."
    ),
    "lamontagne2019oasis3": (
        "LaMontagne, Pamela J. and Benzinger, Tammie L. S. and Morris, John C. and "
        "Keefe, Sarah and Hornbeck, Russ and Xiong, Chengjie and Grant, Elizabeth and "
        "Hassenstab, Jason and Moulder, Krista and Vlassenko, Andrei G. and Raichle, "
        "Marcus E. and Cruchaga, Carlos and Marcus, Daniel"
    ),
}

_LATEX_ACCENT_RE = re.compile(r"\\([\"'`^~])\{?(\w)\}?")
_ACCENT_MAP = {
    ('"', "o"): "ö",
    ('"', "u"): "ü",
    ('"', "a"): "ä",
    ("'", "e"): "é",
    ("'", "a"): "á",
    ("'", "o"): "ó",
    ("`", "e"): "è",
}
_BRACE_RE = re.compile(r"[{}]")


@dataclass(frozen=True)
class Reference:
    key: str
    authors: list[str]  # "Last, First" strings, in order
    title: str
    venue: str
    year: str
    volume: str = ""
    number: str = ""
    pages: str = ""
    doi: str = ""

    def formatted(self) -> str:
        if any("et al" in a.lower() or "and others" in a.lower() for a in self.authors):
            raise ValueError(
                f"Reference '{self.key}' still has a truncated author list "
                "('et al.' / 'and others'). The kickoff feedback was explicit: no "
                "truncated citations. Add a full author list to AUTHOR_OVERRIDES "
                "before this reference can render."
            )
        author_str = ", ".join(_format_author(a) for a in self.authors)
        parts = [f"{author_str}.", f"{self.title}.", f"*{self.venue}*."]
        loc = self.year
        if self.volume:
            loc += f";{self.volume}"
            if self.number:
                loc += f"({self.number})"
        if self.pages:
            loc += f":{self.pages}"
        parts.append(loc + ".")
        if self.doi:
            parts.append(f"doi:{self.doi}")
        return " ".join(parts)


def _format_author(name: str) -> str:
    """'Last, First Middle' -> 'Last FM' (Vancouver-style initials)."""
    if "," not in name:
        return name
    last, first = (p.strip() for p in name.split(",", 1))
    initials = "".join(w[0] for w in first.replace(".", " ").split() if w)
    return f"{last} {initials}"


def _strip_latex(s: str) -> str:
    s = _LATEX_ACCENT_RE.sub(
        lambda m: _ACCENT_MAP.get((m.group(1), m.group(2).lower()), m.group(2)), s
    )
    s = s.replace(r"\ss", "ß")
    s = _BRACE_RE.sub("", s)
    return s.replace("\\&", "&").strip()


def _parse_bib(path: Path) -> dict[str, dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    entries: dict[str, dict[str, str]] = {}
    for match in re.finditer(r"@\w+\{([^,]+),(.*?)\n\}", text, re.S):
        key = match.group(1).strip()
        body = match.group(2)
        fields: dict[str, str] = {}
        for fmatch in re.finditer(r"(\w+)\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}", body, re.S):
            fields[fmatch.group(1).strip().lower()] = _strip_latex(fmatch.group(2))
        entries[key] = fields
    return entries


def load_references(keys: list[str]) -> dict[str, Reference]:
    """Load and validate the given bib keys. Raises loudly on any missing key."""
    raw = _parse_bib(BIB_PATH)
    out: dict[str, Reference] = {}
    for key in keys:
        if key not in raw:
            raise ValueError(
                f"Citation key '{key}' not found in {BIB_PATH}. "
                "Check the key spelling against bibliography.bib."
            )
        fields = raw[key]
        author_field = AUTHOR_OVERRIDES.get(key, fields.get("author", ""))
        if not author_field:
            raise ValueError(f"Reference '{key}' has no author field.")
        authors = [a.strip() for a in author_field.split(" and ")]
        ref = Reference(
            key=key,
            authors=authors,
            title=fields.get("title", ""),
            venue=fields.get("journal") or fields.get("booktitle") or fields.get("publisher", ""),
            year=fields.get("year", ""),
            volume=fields.get("volume", ""),
            number=fields.get("number", ""),
            pages=fields.get("pages", "").replace("--", "\u2013"),
            doi=fields.get("doi", ""),
        )
        out[key] = ref
    return out


if __name__ == "__main__":
    # Smoke test: render every key this deck cites and print, to eyeball before build.
    test_keys = [
        "petersen2004mci",
        "jack2018niaaa",
        "jessen2023scd",
        "stoecklein2020glioma",
        "cui2023braingb",
        "dong2023braintokengt",
        "han2026rethinking",
        "lararangel2025limits",
        "jessen2018delcode",
        "jack2008adni",
        "lamontagne2019oasis3",
        "schaefer2018parcellation",
        "rosenblatt2024leakage",
        "yagis2021leakage",
        "kim2024prognostic",
        "dong2024brainjepa",
        "wang2023ucgl",
        "wang2025gcda",
        "chen2024knosys",
        "zhang2024stgcgcam",
        "hassan2025magnetad",
        "cui2023braingb",
        "hu2024cswcl",
    ]
    refs = load_references(sorted(set(test_keys)))
    for k in test_keys:
        print(f"[{k}]", refs[k].formatted())
