"""martj42 international results — the RELIABLE backbone of the whole model.

Downloads results.csv + shootouts.csv + goalscorers.csv from the pinned martj42
repo, filters to the 1998 window, canonicalizes team names, joins shootout
winners, and writes ``data/interim/results_raw.parquet`` (tens of thousands of
1998+ rows).

This is the one source the pipeline genuinely depends on; everything else is
best-effort enrichment.
"""
from __future__ import annotations

import io as _io

import pandas as pd

from ..common import config
from ..common.http import fetch_csv_text
from ..common.io import write_parquet
from ..common.teamnames import normalize_series

OUT_NAME = "results_raw.parquet"
# Scheduled-but-unplayed WC2026 fixtures (NaN scores). The scored results table
# drops these by design (Elo/training only see PLAYED matches), but the knockout
# engine needs the REAL bracket pairings, so we persist them separately here.
WC2026_FIXTURES_NAME = "wc2026_fixtures.parquet"


def _read_csv(key: str, offline: bool, force: bool = False) -> pd.DataFrame:
    url = config.MARTJ42_FILES[key]
    text = fetch_csv_text(url, source="martj42", offline=offline, force=force,
                          note=f"martj42 {key}")
    if not text:
        return pd.DataFrame()
    return pd.read_csv(_io.StringIO(text))


def _persist_wc2026_fixtures(raw: pd.DataFrame, offline: bool) -> int:
    """Persist the FULL WC2026 fixture list (played + scheduled-unplayed) so the
    knockout engine can read the REAL FIFA bracket pairings from the data.

    ``raw`` is the parsed results.csv BEFORE null-score rows are dropped. We keep
    every 2026-finals row (date >= the opener), canonicalize the team names, and
    flag whether each fixture has been played yet. Returns the number of
    scheduled-but-unplayed fixtures persisted (0 = nothing new beyond what is in
    the scored table)."""
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    tlow = df["tournament"].astype(str).str.lower()
    start = pd.Timestamp(config.WC2026_TOURNAMENT_START)
    fx = df[tlow.str.contains(config.WC_KEYWORD.lower(), regex=False, na=False)
            & (df["date"] >= start)].copy()
    if fx.empty:
        return 0
    for col in ("home_score", "away_score"):
        fx[col] = pd.to_numeric(fx[col], errors="coerce")
    fx["home_team"] = normalize_series(fx["home_team"], offline=offline)
    fx["away_team"] = normalize_series(fx["away_team"], offline=offline)
    fx["played"] = fx["home_score"].notna() & fx["away_score"].notna()
    fx = fx[["date", "home_team", "away_team", "home_score", "away_score",
             "tournament", "neutral", "played"]].sort_values("date").reset_index(drop=True)
    write_parquet(fx, WC2026_FIXTURES_NAME, interim=True)
    return int((~fx["played"]).sum())


def fetch(as_of: str | None = None, offline: bool = False, force: bool = False) -> pd.DataFrame:
    """Build the canonical 1998+ match table.

    Parameters
    ----------
    as_of : optional ISO date string. If given, rows with ``date >= as_of`` are
        dropped (leakage guard for snapshot builds). The raw parquet itself keeps
        everything from 1998 on; feature builders apply their own cutoffs, but
        passing ``as_of`` here lets callers materialize a strictly-prior table.
    offline : serve only from cache.
    force : ignore the on-disk cache and re-fetch from the network. Used by the
        LIVE update path so freshly-played WC matches are picked up; afterward
        ``--offline`` reproduces from the refreshed cache. ``offline`` wins if both
        are set (cache-only stays authoritative for reproducibility).
    """
    force = force and not offline
    results = _read_csv("results", offline, force=force)
    if results.empty:
        raise RuntimeError("martj42 results.csv came back empty — the backbone source failed")

    # --- parse + window filter at the SOURCE layer -------------------------
    results["date"] = pd.to_datetime(results["date"], errors="coerce")
    results = results.dropna(subset=["date"])
    window_start = pd.Timestamp(config.WINDOW_START)
    results = results[results["date"] >= window_start].copy()

    # Persist the REAL WC2026 fixture list (played + scheduled) BEFORE we drop
    # null-score rows, so the knockout engine can read the actual bracket.
    n_unplayed_fx = _persist_wc2026_fixtures(results, offline)

    # Scores: coerce, drop matches that were never actually played/recorded.
    for col in ("home_score", "away_score"):
        results[col] = pd.to_numeric(results[col], errors="coerce")
    results = results.dropna(subset=["home_score", "away_score"]).copy()
    results["home_score"] = results["home_score"].astype(int)
    results["away_score"] = results["away_score"].astype(int)

    # neutral -> proper bool
    results["neutral"] = (
        results["neutral"].astype(str).str.strip().str.lower().isin(("true", "1", "yes"))
    )

    # --- canonicalize team names ------------------------------------------
    results["home_team"] = normalize_series(results["home_team"], offline=offline)
    results["away_team"] = normalize_series(results["away_team"], offline=offline)
    if "country" in results.columns:
        results["country"] = normalize_series(results["country"].fillna(""), offline=offline)

    # --- shootouts: who won when regulation+ET was level ------------------
    shootouts = _read_csv("shootouts", offline, force=force)
    results["shootout_winner"] = pd.NA
    if not shootouts.empty and {"date", "home_team", "away_team", "winner"}.issubset(shootouts.columns):
        shootouts["date"] = pd.to_datetime(shootouts["date"], errors="coerce")
        shootouts = shootouts.dropna(subset=["date"])
        shootouts["home_team"] = normalize_series(shootouts["home_team"], offline=offline)
        shootouts["away_team"] = normalize_series(shootouts["away_team"], offline=offline)
        shootouts["winner"] = normalize_series(shootouts["winner"], offline=offline)
        so = shootouts[["date", "home_team", "away_team", "winner"]].rename(
            columns={"winner": "shootout_winner"}
        )
        results = results.drop(columns=["shootout_winner"]).merge(
            so, on=["date", "home_team", "away_team"], how="left"
        )

    # --- goalscorers: PERSIST the 1998+ player-level scoring table ---------
    # Kept separate from the match table by design, but persisted (canonical
    # names, 1998+ window) so the registry can derive PLAYER-level threat
    # features (top scorer, distinct scorers, penalty takers) leakage-safely.
    goalscorers = _read_csv("goalscorers", offline, force=force)
    n_goal_rows_1998 = 0
    if not goalscorers.empty and "date" in goalscorers.columns:
        goalscorers["date"] = pd.to_datetime(goalscorers["date"], errors="coerce")
        gs = goalscorers.dropna(subset=["date"])
        gs = gs[gs["date"] >= window_start].copy()
        for c in ("home_team", "away_team", "team"):
            if c in gs.columns:
                gs[c] = normalize_series(gs[c].fillna(""), offline=offline)
        for c in ("own_goal", "penalty"):
            if c in gs.columns:
                gs[c] = gs[c].astype(str).str.strip().str.lower().isin(("true", "1", "yes"))
        write_parquet(gs.reset_index(drop=True), "goalscorers.parquet", interim=True)
        n_goal_rows_1998 = len(gs)

    # --- derived columns the rest of the pipeline will want ----------------
    results["year"] = results["date"].dt.year
    results["total_goals"] = results["home_score"] + results["away_score"]
    results["goal_diff"] = results["home_score"] - results["away_score"]

    def _outcome(row):
        if row["home_score"] > row["away_score"]:
            return "H"
        if row["home_score"] < row["away_score"]:
            return "A"
        return "D"

    results["result"] = results.apply(_outcome, axis=1)

    tlow = results["tournament"].astype(str).str.lower()
    comp_mask = pd.Series(False, index=results.index)
    for kw in config.COMPETITIVE_KEYWORDS:
        comp_mask |= tlow.str.contains(kw.lower(), regex=False, na=False)
    results["is_competitive"] = comp_mask
    results["is_friendly"] = tlow.eq("friendly")
    results["is_world_cup"] = tlow.str.contains(config.WC_KEYWORD.lower(), regex=False, na=False)

    results = results.sort_values("date").reset_index(drop=True)

    if as_of is not None:
        cutoff = pd.Timestamp(as_of)
        results = results[results["date"] < cutoff].copy()
        assert results["date"].max() < cutoff, "leakage: result date >= as_of after filter"

    # leakage-safe invariant: nothing before the window survives
    assert results["date"].min() >= window_start, "row before WINDOW_START leaked into table"

    path = write_parquet(results, OUT_NAME, interim=True)
    n_wc2026_played = int(((results["is_world_cup"]) &
                          (results["date"] >= pd.Timestamp("2026-06-10"))).sum())
    print(
        f"[fetch_results] wrote {len(results):,} rows (1998+) to {path}\n"
        f"               date range {results['date'].min().date()} .. {results['date'].max().date()}\n"
        f"               competitive={int(results['is_competitive'].sum()):,} "
        f"world_cup={int(results['is_world_cup'].sum()):,} "
        f"goalscorer_rows_1998={n_goal_rows_1998:,}\n"
        f"               WC2026 PLAYED matches ingested={n_wc2026_played} "
        f"(+{n_unplayed_fx} scheduled WC2026 fixtures persisted for the bracket)"
    )
    return results


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Crawl martj42 results into results_raw.parquet")
    ap.add_argument("--offline", action="store_true", help="serve only from cache")
    ap.add_argument("--force", action="store_true",
                    help="ignore cache, re-fetch from network (LIVE refresh)")
    ap.add_argument("--as-of", default=None, help="drop rows on/after this ISO date")
    args = ap.parse_args()
    fetch(as_of=args.as_of, offline=args.offline, force=args.force)
