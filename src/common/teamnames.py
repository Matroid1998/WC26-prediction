"""Canonical national-team name normalization.

Different sources spell countries differently (FIFA "Korea Republic" vs martj42
"South Korea" vs Wikipedia "South Korea"). We standardize on the martj42 spelling
because the match-results dataset is the backbone of the model. `former_names.csv`
(loaded lazily) maps historical names (e.g. "Yugoslavia") to current ones where
appropriate, but only inside the 1998 window.
"""
from __future__ import annotations

import csv
import io as _io

from .http import fetch_csv_text
from .config import MARTJ42_FILES

# Static aliases -> martj42 canonical spelling. Extend as sources are added.
ALIASES = {
    "usa": "United States",
    "u.s.a.": "United States",
    "united states of america": "United States",
    "us": "United States",
    "korea republic": "South Korea",
    "republic of korea": "South Korea",
    "korea dpr": "North Korea",
    "ir iran": "Iran",
    "iran (islamic republic of)": "Iran",
    "china pr": "China",
    "china": "China",
    "côte d'ivoire": "Ivory Coast",
    "cote d'ivoire": "Ivory Coast",
    "czech republic": "Czechia",
    "czechia": "Czechia",
    "cape verde islands": "Cape Verde",
    "cabo verde": "Cape Verde",
    "türkiye": "Turkey",
    "turkiye": "Turkey",
    "bosnia and herzegovina": "Bosnia-Herzegovina",
    "north macedonia": "North Macedonia",
    "fyr macedonia": "North Macedonia",
    "macedonia": "North Macedonia",
    "republic of ireland": "Republic of Ireland",
    "ireland": "Republic of Ireland",
    "the gambia": "Gambia",
    "dr congo": "DR Congo",
    "congo dr": "DR Congo",
    "democratic republic of the congo": "DR Congo",
    "curacao": "Curaçao",
    "saudi arabia": "Saudi Arabia",
    "uae": "United Arab Emirates",
}


def _norm_key(name: str) -> str:
    return " ".join(str(name).strip().lower().split())


def canonical(name: str) -> str:
    """Map any source spelling to the canonical martj42 spelling."""
    if name is None:
        return name
    key = _norm_key(name)
    return ALIASES.get(key, str(name).strip())


_former: dict[str, str] | None = None


def former_names_map(offline: bool = False) -> dict[str, str]:
    """current<-former mapping from martj42 former_names.csv, filtered to the window.

    Returns {former_name: current_name} only for entries whose validity overlaps
    the 1998 window. Conservative: when unsure, do not remap (avoid merging
    distinct footballing entities).
    """
    global _former
    if _former is not None:
        return _former
    out: dict[str, str] = {}
    try:
        text = fetch_csv_text(MARTJ42_FILES["former_names"], source="martj42", offline=offline)
        reader = csv.DictReader(_io.StringIO(text))
        for row in reader:
            current = row.get("current") or row.get("current_name")
            former = row.get("former") or row.get("former_name")
            until = (row.get("end_date") or row.get("until") or "")[:4]
            if not current or not former:
                continue
            # only remap names that ceased to exist in/after 1998
            if until and until.isdigit() and int(until) < 1998:
                continue
            out[_norm_key(former)] = canonical(current)
    except Exception:
        out = {}
    _former = out
    return out


def normalize_series(values, offline: bool = False):
    """Vectorized canonicalization for a pandas Series-like iterable."""
    fmap = former_names_map(offline=offline)

    def _one(v):
        c = canonical(v)
        return fmap.get(_norm_key(c), c)

    return [_one(v) for v in values]
