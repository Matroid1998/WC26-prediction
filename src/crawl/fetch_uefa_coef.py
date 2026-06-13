"""UEFA 5-year club coefficients per pre-tournament season (p-2-02).

Source: ``kassiesa.net/uefa/data/method5/trank{year}.html`` — the archived UEFA
club coefficient ranking (~415-442 clubs each year: rank, club, country, five
yearly coefficients, the 5yr total, the country coefficient). Verified live and
fetchable through ``src/common/http.fetch`` (WebFetch 403s, http.fetch returns
~100-130KB pages).

The 5yr coefficient for the season ``year`` ranking is fixed at the START of
that season (UEFA publishes it pre-season), strictly before the June/Nov WC
as_of cutoffs — leakage-safe. We map the WC year to the coefficient ranking
published for the season ending in that WC year:
    WC 2018  -> trank2018 (5yr window 2013/14..2017/18, published Aug 2017)
    WC 2022  -> trank2022 (published Aug 2021, all five seasons < Nov-2022)
    WC 2026  -> trank2026 (published Aug 2025, all < June-2026)

Writes ``data/interim/uefa_club_coef.json``: {wc_year: {normalized_club: coef}}.
Club keys are normalized (see ``norm_club``) so the feature builder can join the
squad players' ``club_display`` field; clubs absent from the ranking (Liga MX,
Saudi, MLS, domestic-only) correctly resolve to 0 — that is the intended signal.

Best-effort: on any failure the file is left empty and the feature imputes.
"""
from __future__ import annotations

import argparse
import re
import unicodedata

from bs4 import BeautifulSoup

from ..common import config
from ..common.http import fetch as http_fetch
from ..common.io import write_json

OUT_PATH = config.INTERIM / "uefa_club_coef.json"

# WC year -> kassiesa club-ranking page for the season ending that year
SEASON_PAGES = {
    2018: "https://kassiesa.net/uefa/data/method5/trank2018.html",
    2022: "https://kassiesa.net/uefa/data/method5/trank2022.html",
    2026: "https://kassiesa.net/uefa/data/method5/trank2026.html",
}

# Club-name affix tokens stripped so the kassiesa official name matches the
# squad ``club_display``. These are pure noise words shared across naming
# conventions (legal forms, generic "club/city/united" suffixes).
_AFFIX = set(
    "fc cf ac as sc sv ssc ss afc ogc rc rcd cd ud sd club de futbol calcio "
    "bk if ff sk aik gnk nk hnk pfc cfr kaa krc rsc spvgg tsg vfb vfl vff bsc "
    "bv borussia osc lb ec se sad aps aek paok pao msv olympique stade racing "
    "st saint hove albion united city town wanderers hotspur real".split()
)
# Residual aliases after affix-stripping (different short forms / translations).
_ALIAS = {
    "internazionale": "inter milan", "inter": "inter milan",
    "bayern munchen": "bayern munich",
    "sporting cp lisbon": "sporting", "sporting clube portugal": "sporting",
    "slavia praha": "slavia prague", "sparta praha": "sparta prague",
    "zenit petersburg": "zenit", "olympique marseille": "marseille",
    "olympique lyonnais": "lyon", "olympique lyon": "lyon",
    "paris germain": "paris", "psg": "paris",
}


def norm_club(s: str) -> str:
    """Canonicalize a club name for kassiesa<->squad joining."""
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    toks = [t for t in s.split() if t and t not in _AFFIX and not t.isdigit()]
    out = " ".join(toks).strip()
    return _ALIAS.get(out, out)


def _fix_mojibake(s: str) -> str:
    """kassiesa serves UTF-8 with no charset header; requests decodes latin-1."""
    try:
        return s.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s


def _parse_page(html: str) -> dict[str, float]:
    soup = BeautifulSoup(html, "html.parser")
    out: dict[str, float] = {}
    for tr in soup.find_all("tr"):
        tds = [t.get_text(strip=True) for t in tr.find_all(["td", "th"])]
        if len(tds) < 11:
            continue
        club = _fix_mojibake(tds[2])
        try:
            total = float(tds[9])   # 5yr total coefficient column
        except ValueError:
            continue
        key = norm_club(club)
        if key:
            out[key] = max(out.get(key, 0.0), total)
    return out


def fetch(as_of: str | None = None, offline: bool = False) -> dict:
    out: dict[str, dict[str, float]] = {}
    for year, url in SEASON_PAGES.items():
        try:
            r = http_fetch(url, source="kassiesa", offline=offline, suffix=".html",
                           note=f"uefa club coef {year}")
            coefs = _parse_page(r.text) if r.text else {}
        except Exception as exc:  # never hard-fail
            print(f"[fetch_uefa_coef] {year} failed ({exc!r}) — feature imputes")
            coefs = {}
        if len(coefs) < 100:
            print(f"[fetch_uefa_coef] WARNING {year}: only {len(coefs)} clubs parsed "
                  f"(expected ~400+) — keeping best-effort")
        out[str(year)] = coefs
    write_json(out, OUT_PATH)
    print(f"[fetch_uefa_coef] wrote {OUT_PATH}: "
          + ", ".join(f"{y}:{len(c)} clubs" for y, c in out.items()))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Crawl UEFA 5yr club coefficients")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    fetch(offline=args.offline)
