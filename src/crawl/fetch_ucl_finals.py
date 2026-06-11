"""UCL final squads/lineups (2024 & 2025) from Wikipedia — best-effort enrichment.

Parses the ``{{flagicon|XXX}} [[Player]]`` markup in the lineup sections of:
- 2024 UEFA Champions League final (Real Madrid vs Borussia Dortmund)
- 2025 UEFA Champions League final (Paris Saint-Germain vs Inter Milan)

Extracts {player, club, nationality, final_year}. Nationality comes from the
flagicon FIFA code mapped to the canonical country name. Degrades gracefully:
if a page can't be fetched/parsed, that year contributes nothing and the run
continues. Writes ``data/interim/ucl_finalists.json``.
"""
from __future__ import annotations

import json
import re

from ..common import config
from ..common.http import fetch as http_fetch
from ..common.io import write_json
from ..common.teamnames import canonical
from ._fifa_codes import fifa_code_to_country

OUT_PATH = config.INTERIM / "ucl_finalists.json"

# year -> (wikipedia page title, [team1 club, team2 club])
FINALS = {
    2024: ("2024_UEFA_Champions_League_final", ["Real Madrid", "Borussia Dortmund"]),
    2025: ("2025_UEFA_Champions_League_final", ["Paris Saint-Germain", "Inter Milan"]),
}

_WIKI_PARSE = (
    "https://en.wikipedia.org/w/api.php?action=parse&page={page}"
    "&prop=wikitext&format=json"
)

# {{flagicon|FRA}} [[Player Name|Display]]  -> code, link, display
_PLAYER_RE = re.compile(
    r"\{\{flagicon\|([A-Za-z]{2,3})[^}]*\}\}\s*\[\[([^\]\|]+)(?:\|([^\]]+))?\]\]"
)


def _fetch_wikitext(page: str, offline: bool) -> str | None:
    url = _WIKI_PARSE.format(page=page)
    try:
        r = http_fetch(url, source="wikipedia", offline=offline, suffix=".json",
                       note=f"ucl final {page}")
        if not r.text:
            return None
        data = json.loads(r.text)
        return data.get("parse", {}).get("wikitext", {}).get("*")
    except Exception:
        return None


def _parse_final(year: int, page: str, clubs: list[str], offline: bool) -> list[dict]:
    wt = _fetch_wikitext(page, offline=offline)
    if not wt:
        return []

    out: list[dict] = []
    seen: set[str] = set()
    for code, link, disp in _PLAYER_RE.findall(wt):
        name = (disp or link).strip()
        # skip obvious non-player links (competitions, countries, kit refs)
        if not name or name in seen:
            continue
        if any(tok in name.lower() for tok in ("champions league", "uefa", "season", "stadium", "arena")):
            continue
        seen.add(name)
        nationality = fifa_code_to_country(code)
        out.append({
            "player": name,
            "club": None,  # club is per-team; assigned heuristically below
            "nationality": nationality,
            "fifa_code": code.upper(),
            "final_year": year,
        })

    # Heuristic club assignment: the lineup lists team1 starters/subs/manager
    # first, then team2. Split roughly in half so each player gets a plausible
    # club. This is best-effort context, not a hard fact.
    if out and len(clubs) == 2:
        half = len(out) // 2
        for i, rec in enumerate(out):
            rec["club"] = clubs[0] if i < half else clubs[1]
    return out


def fetch(as_of: str | None = None, offline: bool = False) -> list[dict]:
    finalists: list[dict] = []
    per_year: dict[int, int] = {}
    for year, (page, clubs) in FINALS.items():
        recs = _parse_final(year, page, [canonical(c) for c in clubs], offline=offline)
        per_year[year] = len(recs)
        finalists.extend(recs)

    n_nat = sum(1 for r in finalists if r["nationality"])
    write_json(finalists, OUT_PATH)
    print(
        f"[fetch_ucl_finals] wrote {OUT_PATH}\n"
        f"                 {len(finalists)} player rows "
        f"({per_year.get(2024, 0)} from 2024, {per_year.get(2025, 0)} from 2025); "
        f"{n_nat} with nationality"
    )
    return finalists


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Crawl UCL final squads (best-effort)")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    fetch(offline=args.offline)
