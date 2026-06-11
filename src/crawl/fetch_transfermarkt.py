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


def fetch(as_of: str | None = None, offline: bool = False) -> dict:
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
