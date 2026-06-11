"""Per-match modeling table: one row per 1998+ match strictly before ``as_of``,
with pre-match feature differentials. Used by the Dixon-Coles fit (targets =
goals) and the optional GBM (features = differentials).

Leakage policy: Elo is online/pre-match by construction; rolling form/rest use
shift(1) so a match never sees itself; the whole table is cut at ``as_of`` and
asserted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common.io import read_parquet, write_parquet
from . import elo_engine

REST_CAP_DAYS = 60.0
FORM_WINDOW = 10


def _table_name(as_of: str) -> str:
    return f"match_table_{as_of.replace('-', '')}"


def _rolling_team_stats(results: pd.DataFrame) -> pd.DataFrame:
    """Per (match_id, side) pre-match rolling stats via a team-long frame."""
    base = results.reset_index().rename(columns={"index": "match_id"})
    home = pd.DataFrame({
        "match_id": base["match_id"], "side": "home", "date": base["date"],
        "team": base["home_team"], "gf": base["home_score"], "ga": base["away_score"],
    })
    away = pd.DataFrame({
        "match_id": base["match_id"], "side": "away", "date": base["date"],
        "team": base["away_team"], "gf": base["away_score"], "ga": base["home_score"],
    })
    long = pd.concat([home, away], ignore_index=True).sort_values(["team", "date", "match_id"])
    long["points"] = np.select([long["gf"] > long["ga"], long["gf"] == long["ga"]], [3.0, 1.0], 0.0)

    g = long.groupby("team", sort=False)
    # shift(1): strictly previous matches only
    for col in ("points", "gf", "ga"):
        long[f"{col}_prev"] = g[col].shift(1)
    gp = long.groupby("team", sort=False)
    long["form_ppg"] = gp["points_prev"].transform(lambda s: s.rolling(FORM_WINDOW, min_periods=3).mean())
    long["form_gf"] = gp["gf_prev"].transform(lambda s: s.rolling(FORM_WINDOW, min_periods=3).mean())
    long["form_ga"] = gp["ga_prev"].transform(lambda s: s.rolling(FORM_WINDOW, min_periods=3).mean())
    long["rest_days"] = (long["date"] - g["date"].shift(1)).dt.days.clip(upper=REST_CAP_DAYS)

    return long[["match_id", "side", "form_ppg", "form_gf", "form_ga", "rest_days"]]


def build(as_of: str, results: pd.DataFrame | None = None, *, write: bool = True) -> pd.DataFrame:
    """Build (and cache) the modeling table for matches strictly before ``as_of``."""
    if results is None:
        results = read_parquet("results_raw", interim=True)
    cutoff = pd.Timestamp(as_of)

    # Elo first (over the FULL window so ratings are continuous), then cut.
    elo = elo_engine.compute_elo(results) if results is not None else elo_engine.load_or_compute()
    df = elo[elo["date"] < cutoff].copy().reset_index(drop=True)
    assert len(df) > 0, f"no matches before {as_of}"
    assert df["date"].max() < cutoff, f"leakage: match on/after as_of={as_of} in table"

    stats = _rolling_team_stats(df)
    h = stats[stats["side"] == "home"].set_index("match_id")
    a = stats[stats["side"] == "away"].set_index("match_id")
    for col in ("form_ppg", "form_gf", "form_ga", "rest_days"):
        df[f"home_{col}"] = h[col].reindex(df.index)
        df[f"away_{col}"] = a[col].reindex(df.index)

    # Differentials (home - away), the GBM feature surface
    df["elo_diff"] = df["elo_home_pre"] - df["elo_away_pre"]
    df["form_ppg_diff"] = df["home_form_ppg"] - df["away_form_ppg"]
    df["form_gf_diff"] = df["home_form_gf"] - df["away_form_gf"]
    df["form_ga_diff"] = df["home_form_ga"] - df["away_form_ga"]
    df["rest_diff"] = df["home_rest_days"] - df["away_rest_days"]
    df["home_adv_active"] = (~df["neutral"]).astype(float)
    df["days_to_asof"] = (cutoff - df["date"]).dt.days.astype(float)

    keep = [
        "date", "home_team", "away_team", "tournament", "neutral",
        "is_competitive", "is_friendly", "is_world_cup",
        "home_score", "away_score", "result",
        "elo_home_pre", "elo_away_pre", "elo_diff",
        "home_form_ppg", "away_form_ppg", "form_ppg_diff",
        "form_gf_diff", "form_ga_diff", "rest_diff",
        "home_rest_days", "away_rest_days", "home_adv_active", "days_to_asof",
        "shootout_winner",
    ]
    out = df[keep].copy()
    if write:
        path = write_parquet(out, _table_name(as_of))
        print(f"[build_match_table] as_of={as_of}: {len(out):,} matches -> {path}")
    return out


def load(as_of: str) -> pd.DataFrame:
    return read_parquet(_table_name(as_of))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", required=True)
    args = ap.parse_args()
    build(args.as_of)
