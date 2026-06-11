"""WC2026 tournament structure.

The VERIFIED draw in ``data/raw/fixtures/wc2026_groups.json`` is the single
source of truth for groups, hosts and format. We never override those groups.
We optionally enrich with venues/schedule context from the Wikipedia API, but
that enrichment is strictly additive and best-effort.

Writes ``data/interim/wc2026_structure.json``.
"""
from __future__ import annotations

import json

from ..common import config
from ..common.http import fetch as http_fetch
from ..common.io import write_json
from ..common.teamnames import normalize_series

FIXTURE_PATH = config.RAW / "fixtures" / "wc2026_groups.json"
OUT_PATH = config.INTERIM / "wc2026_structure.json"

# Wikipedia API (extract a short summary for context only — never groups).
WIKI_API = (
    "https://en.wikipedia.org/w/api.php?action=query&prop=extracts"
    "&exintro=1&explaintext=1&format=json&titles=2026_FIFA_World_Cup"
)


def _load_fixture() -> dict:
    if not FIXTURE_PATH.exists():
        raise FileNotFoundError(f"verified WC2026 groups fixture missing: {FIXTURE_PATH}")
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _wiki_intro(offline: bool) -> str | None:
    try:
        r = http_fetch(WIKI_API, source="wikipedia", offline=offline, suffix=".json",
                       note="wc2026 intro extract")
        if not r.text:
            return None
        data = json.loads(r.text)
        pages = data.get("query", {}).get("pages", {})
        for _pid, page in pages.items():
            extract = page.get("extract")
            if extract:
                return extract.strip()[:2000]
    except Exception:
        return None
    return None


def fetch(as_of: str | None = None, offline: bool = False) -> dict:
    fixture = _load_fixture()
    meta = fixture.get("_meta", {})
    groups_raw = fixture["groups"]

    # Canonicalize team names defensively (they are already canonical, but this
    # makes the contract explicit and resilient if the fixture is edited).
    groups: dict[str, list[str]] = {}
    for gid, teams in groups_raw.items():
        groups[gid] = list(normalize_series(teams, offline=offline))

    teams_flat = [t for g in groups.values() for t in g]
    assert len(groups) == 12, f"expected 12 groups, got {len(groups)}"
    assert len(teams_flat) == 48, f"expected 48 teams, got {len(teams_flat)}"
    assert len(set(teams_flat)) == 48, "duplicate teams across groups"
    for host in config.HOST_NATIONS_2026:
        assert host in teams_flat, f"host {host} missing from draw"

    structure = {
        "tournament": meta.get("tournament", "2026 FIFA World Cup"),
        "hosts": list(config.HOST_NATIONS_2026),
        "first_match": meta.get("first_match", config.WC_FIRST_MATCH[2026]),
        "final": meta.get("final"),
        "n_teams": meta.get("n_teams", 48),
        "n_groups": meta.get("n_groups", 12),
        "format": meta.get("format"),
        "host_group_slots": meta.get("host_group_slots", {}),
        "groups": groups,
        "teams": sorted(set(teams_flat)),
        "as_of": as_of or config.WC_ASOF[2026],
        "source_of_truth": str(FIXTURE_PATH.relative_to(config.ROOT)),
        "wiki_intro": None,
        "wiki_enriched": False,
    }

    intro = _wiki_intro(offline=offline)
    if intro:
        structure["wiki_intro"] = intro
        structure["wiki_enriched"] = True

    write_json(structure, OUT_PATH)
    print(
        f"[fetch_wc2026] wrote {OUT_PATH}\n"
        f"             {len(groups)} groups, {len(teams_flat)} teams, hosts={structure['hosts']}\n"
        f"             wiki_enriched={structure['wiki_enriched']}"
    )
    return structure


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build WC2026 structure from the verified fixture")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    fetch(offline=args.offline)
