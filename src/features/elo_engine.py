"""Online, strictly pre-match Elo over the 1998+ results table.

Leakage-free BY CONSTRUCTION: matches are processed in date order and each
match's features use only the ratings *before* that match. Conventions follow
the World Football Elo Ratings (eloratings.net):

- base rating 1500 for unseen teams
- home advantage: +HOME_ADV rating points for the home side when not neutral
- K factor by match importance (World Cup > continental finals > qualifiers >
  Nations League/others > friendlies)
- margin-of-victory multiplier: 1.5 for +2, 1.75 for +3, +0.125 per extra goal

Outputs one row per match with pre/post ratings (``elo_matches`` parquet) and a
``ratings_at(as_of)`` snapshot helper.
"""
from __future__ import annotations

import pandas as pd

from ..common.io import read_parquet, write_parquet, exists_parquet

BASE_RATING = 1500.0
HOME_ADV = 60.0  # Elo points

K_WORLD_CUP = 60.0
K_CONTINENTAL = 50.0       # Euro/Copa América/AFCON/Asian Cup/Gold Cup finals + Confed Cup
K_QUALIFIER = 40.0         # WC/continental qualification
K_OTHER_COMP = 40.0        # Nations League etc.
K_FRIENDLY = 20.0

_CONTINENTAL_TOKENS = (
    "uefa euro", "copa américa", "copa america", "african cup of nations",
    "africa cup of nations", "afc asian cup", "gold cup", "confederations cup",
)

OUT_NAME = "elo_matches.parquet"


def _k_factor(tournament: str, is_world_cup: bool) -> float:
    t = str(tournament).lower()
    if "qualification" in t:
        return K_QUALIFIER
    if is_world_cup:
        return K_WORLD_CUP
    if any(tok in t for tok in _CONTINENTAL_TOKENS):
        return K_CONTINENTAL
    if t == "friendly":
        return K_FRIENDLY
    return K_OTHER_COMP


def _mov_multiplier(goal_diff: int) -> float:
    gd = abs(int(goal_diff))
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return 1.75 + 0.125 * (gd - 3)


def compute_elo(results: pd.DataFrame) -> pd.DataFrame:
    """Return ``results`` (same row order after date sort) + pre/post Elo columns.

    Expects columns: date, home_team, away_team, home_score, away_score,
    neutral, tournament, is_world_cup.
    """
    df = results.sort_values(["date"]).reset_index(drop=True)
    ratings: dict[str, float] = {}

    n = len(df)
    eh_pre = [0.0] * n
    ea_pre = [0.0] * n
    eh_post = [0.0] * n
    ea_post = [0.0] * n

    home_teams = df["home_team"].to_numpy()
    away_teams = df["away_team"].to_numpy()
    hs = df["home_score"].to_numpy()
    as_ = df["away_score"].to_numpy()
    neutral = df["neutral"].to_numpy()
    tournaments = df["tournament"].astype(str).to_numpy()
    is_wc = df["is_world_cup"].to_numpy()

    for i in range(n):
        h, a = home_teams[i], away_teams[i]
        rh = ratings.get(h, BASE_RATING)
        ra = ratings.get(a, BASE_RATING)
        eh_pre[i], ea_pre[i] = rh, ra

        adv = 0.0 if neutral[i] else HOME_ADV
        exp_home = 1.0 / (1.0 + 10.0 ** (-((rh + adv) - ra) / 400.0))

        gd = int(hs[i]) - int(as_[i])
        score_home = 1.0 if gd > 0 else (0.5 if gd == 0 else 0.0)

        k = _k_factor(tournaments[i], bool(is_wc[i])) * _mov_multiplier(gd)
        delta = k * (score_home - exp_home)
        ratings[h] = rh + delta
        ratings[a] = ra - delta
        eh_post[i], ea_post[i] = ratings[h], ratings[a]

    df["elo_home_pre"] = eh_pre
    df["elo_away_pre"] = ea_pre
    df["elo_home_post"] = eh_post
    df["elo_away_post"] = ea_post
    return df


def load_or_compute(results: pd.DataFrame | None = None, *, force: bool = False) -> pd.DataFrame:
    """Cache the full-window Elo table in interim; recompute on demand."""
    if not force and results is None and exists_parquet(OUT_NAME, interim=True):
        return read_parquet(OUT_NAME, interim=True)
    if results is None:
        results = read_parquet("results_raw", interim=True)
    elo = compute_elo(results)
    write_parquet(elo, OUT_NAME, interim=True)
    return elo


def ratings_at(as_of: str, elo_matches: pd.DataFrame | None = None) -> pd.Series:
    """Rating snapshot strictly BEFORE ``as_of`` (post-match rating of each
    team's last match prior to the cutoff). Leakage-safe by construction."""
    df = elo_matches if elo_matches is not None else load_or_compute()
    cutoff = pd.Timestamp(as_of)
    df = df[df["date"] < cutoff]
    assert df["date"].max() < cutoff, "leakage: elo snapshot saw a match on/after as_of"

    home = df[["date", "home_team", "elo_home_post"]].rename(
        columns={"home_team": "team", "elo_home_post": "elo"})
    away = df[["date", "away_team", "elo_away_post"]].rename(
        columns={"away_team": "team", "elo_away_post": "elo"})
    long = pd.concat([home, away], ignore_index=True).sort_values("date")
    return long.groupby("team")["elo"].last()


if __name__ == "__main__":
    elo = load_or_compute(force=True)
    snap = ratings_at("2026-06-06", elo).sort_values(ascending=False)
    print(f"[elo_engine] {len(elo):,} matches rated; top10 @2026-06-06:")
    print(snap.head(10).round(0).to_string())
