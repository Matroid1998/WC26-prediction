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
