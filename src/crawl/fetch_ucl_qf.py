"""UCL quarter-finalist clubs for the season ending just before each WC
(p-1-04; replaces the near-degenerate 2-club ``ucl_finalists`` feature).

Source: Wikipedia ``<season>_UEFA_Champions_League_knockout_phase`` pages. The
8 QF clubs are extracted from the ``|team1=``/``|team2=`` lines of the Football
box templates inside the ``==Quarter-finals==`` section — markup verified
identical across the 2017-18, 2021-22 and 2025-26 formats (8/8 clubs each).

Leakage: each season's QF concluded by April of the tournament year, strictly
before every WC as_of (2018-06-13 / 2022-11-19 / 2026-06-06).

Writes ``data/interim/ucl_qf_clubs.json``: {wc_year: [club article names]}.
Club article names match the ``club`` field in ``squads_<year>.json``.
"""
from __future__ import annotations

import json
import re

from ..common import config
from ..common.http import fetch as http_fetch
from ..common.io import read_json, write_json

OUT_PATH = config.INTERIM / "ucl_qf_clubs.json"

# WC year -> knockout-phase page of the UCL season ending in that year
SEASON_PAGES = {
    2018: "2017–18_UEFA_Champions_League_knockout_phase",
    2022: "2021–22_UEFA_Champions_League_knockout_phase",
    2026: "2025–26_UEFA_Champions_League_knockout_phase",
}
_WIKI_PARSE = (
    "https://en.wikipedia.org/w/api.php?action=parse&page={page}"
    "&prop=wikitext&format=json"
)
_QF_SEC_RE = re.compile(r"\n==\s*Quarter-finals\s*==\n(.*?)(?:\n==[^=]|\Z)", re.DOTALL)
_TEAM_LINE_RE = re.compile(r"\|\s*team[12]\s*=([^\n]*)")
_LINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")


def _qf_clubs(page: str, offline: bool) -> list[str]:
    url = _WIKI_PARSE.format(page=page)
    r = http_fetch(url, source="wikipedia", offline=offline, suffix=".json",
                   note=f"ucl qf {page}")
    if not r.text:
        return []
    wt = json.loads(r.text).get("parse", {}).get("wikitext", {}).get("*", "")
    m = _QF_SEC_RE.search(wt)
    if not m:
        return []
    clubs: dict[str, None] = {}
    for line in _TEAM_LINE_RE.findall(m.group(1)):
        for art, _disp in _LINK_RE.findall(line):
            clubs.setdefault(art.strip())
    return sorted(clubs)


def fetch(as_of: str | None = None, offline: bool = False) -> dict:
    out: dict[str, list[str]] = {}
    for year, page in SEASON_PAGES.items():
        try:
            clubs = _qf_clubs(page, offline)
        except Exception as exc:  # never hard-fail
            print(f"[fetch_ucl_qf] {year} failed ({exc!r}) — feature imputes")
            clubs = []
        if len(clubs) != 8:
            print(f"[fetch_ucl_qf] WARNING {year}: expected 8 QF clubs, got "
                  f"{len(clubs)} — keeping anyway (best-effort)")
        out[str(year)] = clubs
    write_json(out, OUT_PATH)
    print(f"[fetch_ucl_qf] wrote {OUT_PATH}: "
          + ", ".join(f"{y}:{len(c)}" for y, c in out.items()))
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Crawl UCL quarter-finalist clubs")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    fetch(offline=args.offline)
