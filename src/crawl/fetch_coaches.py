"""Head coach + coarse resume for the 48 WC2026 teams — best-effort.

For each qualified team we read the national-team Wikipedia infobox to get the
current head coach, then (best-effort) the coach's own page for nationality and a
coarse signal of prior major-tournament / World Cup experience. Anything we can't
resolve degrades to ``null`` (never hard-fails).

Writes ``data/interim/coaches.json``:
    {team: {coach, coach_nationality, coach_wiki, has_wc_experience,
            has_major_tournament_experience, team_wc_apps, team_wc_best,
            was_imputed}}
"""
from __future__ import annotations

import json
import re

from ..common import config
from ..common.http import fetch as http_fetch
from ..common.io import read_json, write_json
from ..common.teamnames import canonical

OUT_PATH = config.INTERIM / "coaches.json"
FIXTURE_PATH = config.RAW / "fixtures" / "wc2026_groups.json"

_WIKI_PARSE = (
    "https://en.wikipedia.org/w/api.php?action=parse&page={page}"
    "&prop=wikitext&format=json&section=0"
)

# Canonical team name -> Wikipedia national-team article title.
# Most follow "<Country> national football team"; a few need explicit handling.
_TEAM_PAGE_OVERRIDES = {
    "United States": "United_States_men's_national_soccer_team",
    "South Korea": "South_Korea_national_football_team",
    "North Korea": "North_Korea_national_football_team",
    "Ivory Coast": "Ivory_Coast_national_football_team",
    "Czechia": "Czech_Republic_national_football_team",
    "Bosnia-Herzegovina": "Bosnia_and_Herzegovina_national_football_team",
    "DR Congo": "DR_Congo_national_football_team",
    "Cape Verde": "Cape_Verde_national_football_team",
    "Curaçao": "Curaçao_national_football_team",
    "Republic of Ireland": "Republic_of_Ireland_national_football_team",
    "Turkey": "Turkey_national_football_team",
    "Australia": "Australia_men's_national_soccer_team",
    "Canada": "Canada_men's_national_soccer_team",
    "New Zealand": "New_Zealand_men's_national_football_team",
    "South Africa": "South_Africa_national_soccer_team",
    "Sweden": "Sweden_men's_national_football_team",
}

# Coach birthplaces sometimes name a historical/predecessor state; map to the
# present-day footballing nation so nationality joins cleanly.
_HISTORICAL_STATE = {
    "West Germany": "Germany", "East Germany": "Germany",
    "Imperial State of Iran": "Iran", "Pahlavi Iran": "Iran",
    "U.S.": "United States", "USA": "United States",
    "Soviet Union": "Russia", "USSR": "Russia",
    "Yugoslavia": "Serbia", "SFR Yugoslavia": "Serbia",
    "Kingdom of the Netherlands": "Netherlands",
    "Czechoslovakia": "Czechia",
    "Portuguese Cape Verde": "Cape Verde",
    "Portuguese Mozambique": "Portugal",
}

_MAJOR_TOURNAMENT_TOKENS = (
    "world cup", "euro", "copa américa", "copa america", "africa cup",
    "asian cup", "gold cup", "confederations cup", "nations league",
)


def _team_page(team: str) -> str:
    if team in _TEAM_PAGE_OVERRIDES:
        return _TEAM_PAGE_OVERRIDES[team]
    return team.replace(" ", "_") + "_national_football_team"


def _wikitext(page: str, offline: bool) -> str | None:
    url = _WIKI_PARSE.format(page=page)
    try:
        r = http_fetch(url, source="wikipedia", offline=offline, suffix=".json",
                       note=f"coach {page}")
        if not r.text:
            return None
        data = json.loads(r.text)
        return data.get("parse", {}).get("wikitext", {}).get("*")
    except Exception:
        return None


def _field(wt: str, *keys: str) -> str | None:
    for key in keys:
        m = re.search(r"\|\s*" + re.escape(key) + r"\s*=\s*([^\n]+)", wt, flags=re.IGNORECASE)
        if m and m.group(1).strip():
            return m.group(1).strip()
    return None


def _strip_markup(text: str) -> str:
    """Remove [[links]], {{templates}}, <refs> and quotes from a wikitext value."""
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<ref[^>]*/>", "", text)
    text = re.sub(r"\{\{[^}]*\}\}", "", text)
    text = re.sub(r"<[^>]*>", "", text)
    # [[Target|Display]] -> Display ; [[Target]] -> Target
    text = re.sub(r"\[\[(?:[^\]\|]*\|)?([^\]]+)\]\]", r"\1", text)
    text = text.replace("'''", "").replace("''", "")
    return text.strip()


def _first_link(text: str) -> str | None:
    """Pull the first [[Wiki Link|display]] target from a wikitext field."""
    if not text:
        return None
    m = re.search(r"\[\[([^\]\|]+)", text)
    if m:
        return m.group(1).strip()
    # plain text fallback (strip templates/refs)
    cleaned = re.sub(r"\{\{[^}]*\}\}", "", text)
    cleaned = re.sub(r"<[^>]*>", "", cleaned).strip()
    return cleaned or None


def _norm_country(token: str) -> str | None:
    if not token:
        return None
    token = _HISTORICAL_STATE.get(token, token)
    return canonical(token)


def _coach_resume(coach_page: str, offline: bool) -> tuple[str | None, bool, bool]:
    """Return (nationality, has_wc_experience, has_major_tournament_experience)."""
    wt = _wikitext(coach_page.replace(" ", "_"), offline=offline)
    if not wt:
        return None, False, False
    nationality = None
    nat_explicit = _field(wt, "nationality")
    if nat_explicit:
        nationality = _norm_country(_strip_markup(nat_explicit).split(",")[-1].strip())
    else:
        bp = _field(wt, "birth_place")
        if bp:
            # birth_place is "City, [[Region]], Country"; country is the last
            # comma-separated token (plain text, after stripping wiki markup).
            country_tok = _strip_markup(bp).split(",")[-1].strip()
            nationality = _norm_country(country_tok) if country_tok else None
    low = wt.lower()
    has_wc = "world cup" in low
    has_major = any(tok in low for tok in _MAJOR_TOURNAMENT_TOKENS)
    return nationality, has_wc, has_major


def _empty_record() -> dict:
    return {
        "coach": None, "coach_nationality": None, "coach_wiki": None,
        "has_wc_experience": None, "has_major_tournament_experience": None,
        "team_wc_apps": None, "team_wc_best": None, "was_imputed": True,
    }


def _teams_2026() -> list[str]:
    fixture = read_json(FIXTURE_PATH)
    teams = [canonical(t) for g in fixture["groups"].values() for t in g]
    return sorted(set(teams))


def fetch(as_of: str | None = None, offline: bool = False) -> dict:
    teams = _teams_2026()
    out: dict[str, dict] = {}
    resolved = 0
    for team in teams:
        rec = _empty_record()
        wt = _wikitext(_team_page(team), offline=offline)
        if wt:
            coach_field = _field(wt, "coach", "manager")
            coach_link = _first_link(coach_field) if coach_field else None
            if coach_link:
                # Display name without the "(footballer, born YYYY)" disambiguation,
                # but keep the full link target for fetching the coach's page.
                display = re.sub(r"\s*\([^)]*\)\s*$", "", coach_link).strip()
                rec["coach"] = display
                rec["coach_wiki"] = coach_link
                rec["was_imputed"] = False
                resolved += 1
                nat, has_wc, has_major = _coach_resume(coach_link, offline=offline)
                rec["coach_nationality"] = nat
                rec["has_wc_experience"] = has_wc
                rec["has_major_tournament_experience"] = has_major
            rec["team_wc_apps"] = _field(wt, "World cup apps")
            wc_best = _field(wt, "World cup best")
            if wc_best:
                rec["team_wc_best"] = re.sub(r"[\[\]']", "", wc_best).split("(")[0].strip()
        out[team] = rec

    write_json(out, OUT_PATH)
    print(
        f"[fetch_coaches] wrote {OUT_PATH}\n"
        f"              {resolved}/{len(teams)} coaches resolved; "
        f"{len(teams) - resolved} imputed (null)"
    )
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Crawl WC2026 head coaches (best-effort)")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    fetch(offline=args.offline)
