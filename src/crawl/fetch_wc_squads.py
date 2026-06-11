"""Wikipedia ``<year>_FIFA_World_Cup_squads`` parser (p-1-03 / p-1-04 source).

One parser yields per-player rows (position, DOB, age at tournament, caps,
goals, club article) for 2018, 2022 AND 2026 from the identical
``{{nat fs g player|...}}`` wikitext templates, so the SAME squad features are
backtestable. Best-effort: a team whose section is missing/unparseable simply
contributes no players (downstream features become NaN + ``*_was_imputed``).

Leakage: squads are frozen and published BEFORE each tournament's first match;
caps/goals on the page are pre-tournament career counts. Each year's file is
only consumed by that year's snapshot (per-year selection in the registry).

Writes ``data/interim/squads_<year>.json``:
    {team: {"players": [{name, pos, dob, age_at_tournament, caps, goals,
                          club, club_display}], "n_players": int}}
"""
from __future__ import annotations

import json
import re

from ..common import config
from ..common.http import fetch as http_fetch
from ..common.io import read_json, write_json
from ..common.teamnames import canonical

YEARS = (2018, 2022, 2026)
PAGE = "{year}_FIFA_World_Cup_squads"
_WIKI_PARSE = (
    "https://en.wikipedia.org/w/api.php?action=parse&page={page}"
    "&prop=wikitext&format=json"
)

FIXTURES = {
    2018: config.RAW / "fixtures" / "wc2018_groups.json",
    2022: config.RAW / "fixtures" / "wc2022_groups.json",
    2026: config.RAW / "fixtures" / "wc2026_groups.json",
}

_H3_RE = re.compile(r"\n===\s*([^=]+?)\s*===\s*\n")
_ROW_RE = re.compile(r"\{\{nat fs g player\s*\|(.*)", re.IGNORECASE)
_NAME_RE = re.compile(r"name=\s*(?:\[\[([^\]|]+)(?:\|([^\]]+))?\]\]|([^|}]+))")
_CLUB_RE = re.compile(r"club=\s*\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")
_CAPS_RE = re.compile(r"caps=\s*(\d+)")
_GOALS_RE = re.compile(r"goals=\s*(\d+)")
_POS_RE = re.compile(r"pos=\s*([A-Z]{2})")
# {{birth date and age2|df=y|2018|6|14|1973|1|15}} -> ref date then DOB
_AGE_RE = re.compile(r"age=\s*\{\{[Bb]irth date and age2\s*\|([^}]*)\}\}")


def _fetch_wikitext(page: str, offline: bool) -> str | None:
    url = _WIKI_PARSE.format(page=page)
    try:
        r = http_fetch(url, source="wikipedia", offline=offline, suffix=".json",
                       note=f"wc squads {page}")
        if not r.text:
            return None
        return json.loads(r.text).get("parse", {}).get("wikitext", {}).get("*")
    except Exception:
        return None


def _parse_player(line: str, first_match: str) -> dict | None:
    nm = _NAME_RE.search(line)
    if not nm:
        return None
    name = (nm.group(2) or nm.group(1) or nm.group(3) or "").strip()
    caps = _CAPS_RE.search(line)
    goals = _GOALS_RE.search(line)
    pos = _POS_RE.search(line)
    club = _CLUB_RE.search(line)
    dob = age_at = None
    am = _AGE_RE.search(line)
    if am:
        nums = [int(x) for x in re.findall(r"\d+", am.group(1))]
        if len(nums) >= 6:  # ref Y/M/D then birth Y/M/D (df flag is non-numeric)
            by, bm, bd = nums[-3], nums[-2], nums[-1]
            dob = f"{by:04d}-{bm:02d}-{bd:02d}"
            ry, rm, rd = [int(x) for x in first_match.split("-")]
            age_at = (ry - by) - ((rm, rd) < (bm, bd))
    return {
        "name": name,
        "pos": pos.group(1) if pos else None,
        "dob": dob,
        "age_at_tournament": age_at,
        "caps": int(caps.group(1)) if caps else None,
        "goals": int(goals.group(1)) if goals else None,
        "club": club.group(1).strip() if club else None,
        "club_display": (club.group(2) or club.group(1)).strip() if club else None,
    }


def fetch_year(year: int, offline: bool = False) -> dict:
    fixture = read_json(FIXTURES[year])
    teams = {canonical(t) for g in fixture["groups"].values() for t in g}
    first_match = config.WC_FIRST_MATCH[year]

    wt = _fetch_wikitext(PAGE.format(year=year), offline=offline)
    out: dict[str, dict] = {}
    if wt:
        # split the page into h3 country sections; keep only fixture teams
        parts = _H3_RE.split(wt)
        for i in range(1, len(parts) - 1, 2):
            team = canonical(re.sub(r"\{\{[^}]*\}\}|\[|\]", "", parts[i]).strip())
            if team not in teams or team in out:
                continue
            players = []
            for line in _ROW_RE.findall(parts[i + 1]):
                p = _parse_player(line, first_match)
                if p and (p["caps"] is not None or p["dob"] is not None):
                    players.append(p)
            if players:
                out[team] = {"players": players, "n_players": len(players)}
    missing = sorted(teams - set(out))
    path = config.INTERIM / f"squads_{year}.json"
    write_json(out, path)
    print(f"[fetch_wc_squads] {year}: {len(out)}/{len(teams)} teams "
          f"({sum(v['n_players'] for v in out.values())} players) -> {path}"
          + (f"; missing: {missing}" if missing else ""))
    return out


def fetch(as_of: str | None = None, offline: bool = False) -> dict:
    res = {}
    for year in YEARS:
        try:
            res[year] = fetch_year(year, offline=offline)
        except Exception as exc:  # never hard-fail the crawl
            print(f"[fetch_wc_squads] {year} failed ({exc!r}) — features impute")
            res[year] = {}
    return res


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Crawl Wikipedia WC squads pages")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    fetch(offline=args.offline)
