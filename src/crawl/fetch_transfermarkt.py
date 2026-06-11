"""Transfermarkt squad market value / avg age per WC2026 team — best-effort.

Heavy caching, slow (polite rate limit), and MUST NOT hard-fail. For each team
we read the national-team page and extract total squad market value (EUR
millions), average age and squad size from the data-header. Any team we can't
resolve or parse is imputed (value None) with ``was_imputed=True`` and a manifest
warning is already logged by the HTTP layer.

Writes ``data/interim/squad_values.json`` (partial OK).
"""
from __future__ import annotations

import re

from ..common import config
from ..common.http import fetch as http_fetch
from ..common.io import read_json, write_json
from ..common.teamnames import canonical
from ._transfermarkt_ids import TM_TEAM_IDS

OUT_PATH = config.INTERIM / "squad_values.json"
FIXTURE_PATH = config.RAW / "fixtures" / "wc2026_groups.json"

_BASE = "https://www.transfermarkt.com/nationalteam/startseite/verein/{id}"
_KADER = "https://www.transfermarkt.com/nationalteam/kader/verein/{id}/saison_id/{season}/plus/1"

# Historical snapshots (p-1-01): WC year -> (TM saison_id, fixture file).
# Leakage policy: TM kader pages for saison_id S show valuations recorded
# DURING season S (verified: France saison 2017 shows 2017/18-era values, e.g.
# Lloris EUR24m vs ~EUR1m today). For the Nov-2022 World Cup we therefore use
# saison_id 2021 (season ending June 2022) — saison 2022 (=2022/23) values can
# include post-WC updates, which would leak tournament outcomes.
HIST_SEASONS = {
    2018: (2017, config.RAW / "fixtures" / "wc2018_groups.json"),
    2022: (2021, config.RAW / "fixtures" / "wc2022_groups.json"),
}
TOP_N_PLAYERS = 26   # season pools list 35-55 players; sum the top-26 values
                     # to approximate a tournament-squad value consistently

_PLAYER_VAL_RE = re.compile(
    r'class="rechts hauptlink"[^>]*>\s*(?:<a[^>]*>)?\s*€([\d.,]+)([a-z]*)',
    re.IGNORECASE | re.DOTALL,
)
_TITLE_RE = re.compile(r"<title>(.*?)</title>", re.DOTALL)

# TM page titles that legitimately differ from canonical names
_TITLE_ALIASES = {"Turkey": "turkiye", "DR Congo": "congo"}


def _title_ok(team: str, title: str) -> bool:
    t = title.lower()
    return team.split()[0].lower() in t or _TITLE_ALIASES.get(team, "\x00") in t

_MV_RE = re.compile(
    r"data-header__market-value-wrapper[^>]*>.*?<span[^>]*>\s*€\s*</span>"
    r"\s*([\d.,]+)\s*<span[^>]*>\s*([a-z]+)\s*</span>",
    re.IGNORECASE | re.DOTALL,
)
_AGE_RE = re.compile(
    r"Average age:\s*<span[^>]*class=\"data-header__content\"[^>]*>\s*([\d.]+)\s*</span>",
    re.IGNORECASE,
)
_SIZE_RE = re.compile(
    r"Squad size:\s*<span[^>]*class=\"data-header__content\"[^>]*>\s*(\d+)\s*</span>",
    re.IGNORECASE,
)

# Transfermarkt value suffix -> multiplier into EUR millions.
_SUFFIX_M = {"bn": 1000.0, "bil": 1000.0, "m": 1.0, "mil": 1.0, "k": 0.001, "th": 0.001}


def _parse_market_value_m(html: str) -> float | None:
    m = _MV_RE.search(html)
    if not m:
        return None
    # TM uses "782.50" (dot decimal) in the EN locale.
    try:
        val = float(re.sub(r"[^\d.]", "", m.group(1)))
    except ValueError:
        return None
    mult = _SUFFIX_M.get(m.group(2).lower(), 1.0)
    return round(val * mult, 2)


def _teams_2026() -> list[str]:
    fixture = read_json(FIXTURE_PATH)
    teams = [canonical(t) for g in fixture["groups"].values() for t in g]
    return sorted(set(teams))


def _empty(reason: str) -> dict:
    return {"market_value_eur_m": None, "avg_age": None, "squad_size": None,
            "was_imputed": True, "note": reason}


def _hist_squad_value(team: str, tid: int, season: int, offline: bool) -> dict:
    """Top-26 sum of per-player era values from the saison_id kader page."""
    url = _KADER.format(id=tid, season=season)
    try:
        r = http_fetch(url, source="transfermarkt", offline=offline, suffix=".html",
                       note=f"tm kader {team} s{season}")
        html = r.text or ""
    except Exception as exc:
        return _empty(f"fetch error {exc!r}")
    if not html or r.status not in (200, -1):
        return _empty(f"http {r.status}")
    # guard against wrong verein ids resolving to club pages (e.g. old Panama id)
    title_m = _TITLE_RE.search(html)
    title = (title_m.group(1) if title_m else "").strip()
    if not _title_ok(team, title):
        return _empty(f"id/title mismatch: {title[:60]!r}")
    mult = {"m": 1.0, "k": 0.001, "bn": 1000.0, "": 1.0}
    vals = sorted(
        (float(v.replace(",", "")) * mult.get(s.lower(), 1.0)
         for v, s in _PLAYER_VAL_RE.findall(html)),
        reverse=True)
    if not vals:
        return _empty("no per-player values on kader page")
    return {
        "market_value_eur_m": round(sum(vals[:TOP_N_PLAYERS]), 2),
        "n_players_valued": len(vals), "tm_id": tid, "saison_id": season,
        "was_imputed": False, "note": f"top{TOP_N_PLAYERS} of {len(vals)} era values",
    }


def fetch_historical(year: int, offline: bool = False) -> dict:
    """Era-correct squad values for a backtest WC year -> squad_values_<year>.json."""
    season, fixture_path = HIST_SEASONS[year]
    fixture = read_json(fixture_path)
    teams = sorted({canonical(t) for g in fixture["groups"].values() for t in g})
    out: dict[str, dict] = {}
    resolved = 0
    for team in teams:
        tid = TM_TEAM_IDS.get(team)
        if tid is None:
            out[team] = _empty("no transfermarkt id")
            continue
        rec = _hist_squad_value(team, tid, season, offline)
        if rec.get("market_value_eur_m") is not None:
            resolved += 1
        out[team] = rec
    path = config.INTERIM / f"squad_values_{year}.json"
    write_json(out, path)
    print(f"[fetch_transfermarkt] wrote {path} ({resolved}/{len(teams)} resolved, "
          f"saison_id={season})")
    return out


def fetch(as_of: str | None = None, offline: bool = False) -> dict:
    # historical backtest snapshots first (best-effort, never hard-fail)
    for year in HIST_SEASONS:
        try:
            fetch_historical(year, offline=offline)
        except Exception as exc:
            print(f"[fetch_transfermarkt] historical {year} failed ({exc!r}) — "
                  f"backtest snapshot will impute")
    teams = _teams_2026()
    out: dict[str, dict] = {}
    resolved = 0
    for team in teams:
        tid = TM_TEAM_IDS.get(team)
        if tid is None:
            out[team] = _empty("no transfermarkt id")
            continue
        url = _BASE.format(id=tid)
        try:
            r = http_fetch(url, source="transfermarkt", offline=offline, suffix=".html",
                           note=f"tm {team}")
            html = r.text or ""
        except Exception as exc:  # never hard-fail
            out[team] = _empty(f"fetch error {exc!r}")
            continue
        if not html or r.status not in (200, -1):
            out[team] = _empty(f"http {r.status}")
            continue
        # guard against wrong verein ids resolving to unrelated club pages
        title_m = _TITLE_RE.search(html)
        title = (title_m.group(1) if title_m else "").strip()
        if not _title_ok(team, title):
            out[team] = _empty(f"id/title mismatch: {title[:60]!r}")
            continue
        mv = _parse_market_value_m(html)
        age_m = _AGE_RE.search(html)
        size_m = _SIZE_RE.search(html)
        rec = {
            "market_value_eur_m": mv,
            "avg_age": float(age_m.group(1)) if age_m else None,
            "squad_size": int(size_m.group(1)) if size_m else None,
            "tm_id": tid,
            "was_imputed": mv is None,
            "note": "ok" if mv is not None else "parsed page but no market value",
        }
        if mv is not None:
            resolved += 1
        out[team] = rec

    n_age = sum(1 for r in out.values() if r.get("avg_age") is not None)
    write_json(out, OUT_PATH)
    print(
        f"[fetch_transfermarkt] wrote {OUT_PATH}\n"
        f"                    {resolved}/{len(teams)} market values resolved; "
        f"{n_age} with avg age; {len(teams) - resolved} imputed"
    )
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Crawl Transfermarkt squad values (best-effort, slow)")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    fetch(offline=args.offline)
