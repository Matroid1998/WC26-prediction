"""Central configuration: paths, the 1998 window, host nations, backtest cutoffs.

Everything that needs a path or a global constant imports it from here so the
pipeline stays consistent across crawlers, features, model and viz.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
ROUNDS = REPORTS / "rounds"
MANIFEST_PATH = RAW / "manifest.json"

for _p in (DATA, RAW, INTERIM, PROCESSED, REPORTS, FIGURES, ROUNDS):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# The 28-year window (hard project constraint: data from 1998 onward only)
# ---------------------------------------------------------------------------
WINDOW_START = "1998-01-01"

# World Cup editions inside the window and the day BEFORE each kicks off
# (used as the leakage-safe `as_of` cutoff for that tournament's snapshot).
WC_FIRST_MATCH = {
    1998: "1998-06-10",
    2002: "2002-05-31",
    2006: "2006-06-09",
    2010: "2010-06-11",
    2014: "2014-06-12",
    2018: "2018-06-14",
    2022: "2022-11-20",
    2026: "2026-06-11",
}
WC_ASOF = {
    1998: "1998-06-09",
    2002: "2002-05-30",
    2006: "2006-06-08",
    2010: "2010-06-10",
    2014: "2014-06-11",
    2018: "2018-06-13",
    2022: "2022-11-19",
    2026: "2026-06-06",  # today; live prediction cutoff
}

# Tournaments we validate the whole pipeline against (have full results to score).
BACKTEST_YEARS = (2018, 2022)
LIVE_YEAR = 2026

# Pre-tournament live cutoff (used until the first WC2026 match is played). Once
# matches ARE played, ``live_as_of()`` overrides this with the day AFTER the most
# recent PLAYED WC2026 match so Elo/form/all features condition on real results.
WC_ASOF_PRE_2026 = WC_ASOF[2026]
# The earliest a WC2026 match can fall on (group stage opener); used to isolate
# "played tournament matches" from the pre-tournament warm-up window.
WC2026_TOURNAMENT_START = WC_FIRST_MATCH[2026]


def live_as_of(results=None, *, default: str | None = None) -> str:
    """Dynamic LIVE cutoff = the day AFTER the most recent PLAYED match in the
    results table (so every played match, WC2026 included, is strictly < as_of and
    informs Elo/form). Falls back to ``default`` (pre-tournament cutoff) when the
    table is unavailable or empty.

    Computed from the data, never hardcoded: as the tournament progresses and more
    matchdays are played, the cutoff advances automatically.
    """
    import pandas as pd

    fallback = default or WC_ASOF_PRE_2026
    if results is None:
        try:
            from .io import read_parquet
            results = read_parquet("results_raw", interim=True)
        except Exception:
            return fallback
    if results is None or len(results) == 0:
        return fallback
    last_played = pd.to_datetime(results["date"], errors="coerce").max()
    if pd.isna(last_played):
        return fallback
    return (last_played + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

# ---------------------------------------------------------------------------
# 2026 hosts (canonical martj42 names)
# ---------------------------------------------------------------------------
HOST_NATIONS_2026 = ("United States", "Canada", "Mexico")

# ---------------------------------------------------------------------------
# Simulation defaults
# ---------------------------------------------------------------------------
N_SIMS_DEFAULT = 10_000
N_SIMS_FINAL = 50_000
RANDOM_SEED = 1998  # deterministic by default; bootstrap varies internally

# ---------------------------------------------------------------------------
# Pinned data sources (pin commit SHA where possible for reproducibility)
# ---------------------------------------------------------------------------
MARTJ42_BASE = "https://raw.githubusercontent.com/martj42/international_results/master"
MARTJ42_FILES = {
    "results": f"{MARTJ42_BASE}/results.csv",
    "shootouts": f"{MARTJ42_BASE}/shootouts.csv",
    "goalscorers": f"{MARTJ42_BASE}/goalscorers.csv",
    "former_names": f"{MARTJ42_BASE}/former_names.csv",
}

# Competitive vs friendly: tournaments matching these substrings count as competitive.
COMPETITIVE_KEYWORDS = (
    "FIFA World Cup", "UEFA Euro", "Copa América", "Copa America",
    "African Cup of Nations", "AFC Asian Cup", "Gold Cup", "Nations League",
    "Confederations Cup", "qualification", "Copa Rey Juan",
)
WC_KEYWORD = "FIFA World Cup"

# ---------------------------------------------------------------------------
# Geography-of-fatigue lookups (round 13, Agent-2 round-12 OVERLOOKED block).
# Static public geography, shipped under data/raw/geo/ so the travel / altitude /
# circadian features are fully offline-reproducible (no geocoding-API dead-link
# risk). Loaded lazily + cached.
#   COUNTRY_GEO     : martj42 country name -> (lat, lon) centroid (228 countries) —
#                     the STRUCTURAL backtest analog (inter-country away travel).
#   WC_VENUE_GEO    : edition -> {city -> (lat, lon, elevation_m)} for the WC
#                     finals venue cities (2018/2022/2026) — the LIVE in-tournament
#                     travel + altitude signal at the actual fixture cities.
# ---------------------------------------------------------------------------
GEO_DIR = RAW / "geo"
_COUNTRY_GEO_CACHE: dict | None = None
_WC_VENUE_GEO_CACHE: dict | None = None
# venue cities at/above this elevation count as "high altitude" (Guadalajara metro
# ~1566m and Mexico City ~2240m in 2026; nothing else in window clears it).
HIGH_ALTITUDE_M = 1500.0


def country_geo() -> dict[str, tuple[float, float]]:
    """{country -> (lat, lon)} centroid lookup (cached). Empty on missing file."""
    global _COUNTRY_GEO_CACHE
    if _COUNTRY_GEO_CACHE is None:
        import json
        p = GEO_DIR / "country_centroids.json"
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            _COUNTRY_GEO_CACHE = {}
            return _COUNTRY_GEO_CACHE
        _COUNTRY_GEO_CACHE = {
            k: (float(v[0]), float(v[1]))
            for k, v in raw.items() if not k.startswith("_") and isinstance(v, list)}
    return _COUNTRY_GEO_CACHE


def wc_venue_geo() -> dict[int, dict[str, tuple[float, float, float]]]:
    """{edition -> {city -> (lat, lon, elevation_m)}} (cached). Empty on missing."""
    global _WC_VENUE_GEO_CACHE
    if _WC_VENUE_GEO_CACHE is None:
        import json
        p = GEO_DIR / "wc_venue_cities.json"
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            _WC_VENUE_GEO_CACHE = {}
            return _WC_VENUE_GEO_CACHE
        out: dict[int, dict[str, tuple[float, float, float]]] = {}
        for k, cities in raw.items():
            if k.startswith("_"):
                continue
            out[int(k)] = {c: (float(v[0]), float(v[1]), float(v[2]))
                           for c, v in cities.items()}
        _WC_VENUE_GEO_CACHE = out
    return _WC_VENUE_GEO_CACHE


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two (lat, lon) points (degrees)."""
    import math
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = (math.sin(dphi / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(dlam / 2) ** 2)
    return float(2 * r * math.asin(min(1.0, math.sqrt(a))))
