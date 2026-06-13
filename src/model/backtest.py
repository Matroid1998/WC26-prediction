"""Backtest gate: re-run the WHOLE pipeline at as_of=2018-06-13 and 2022-11-19,
simulate those tournaments' real groups/brackets, and score

- match level: RPS / log-loss / Brier / accuracy of the as_of model's 3-way
  probabilities on the actual 64 finals matches (outcome = end of play,
  excluding penalty shootouts),
- tournament level: champion-probability rank of the actual winner
  (France 2018, Argentina 2022) in the Monte-Carlo championship table.

``mean_rps`` across the two editions is the headline credibility metric.
Writes processed/backtest_summary.json and per-year score frames for the
calibration figure.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..common import config
from ..common.io import read_parquet, write_parquet
from ..features import build_match_table, build_team_features
from ..features.build_team_features import tournament_fixture
from . import metrics
from .match_model import DixonColesModel, GBMModel, blend
from .simulate import (simulate_tournament, shootout_rates_from_features,
                       FAVORITE_SHRINK_ALPHA, HOST_GAMMA_FRAC)
from .strength import shrink_to_prior, SHRINK_N0

SUMMARY_PATH = config.PROCESSED / "backtest_summary.json"

ACTUAL_CHAMPION = {2018: "France", 2022: "Argentina"}


def _champion_scores(table: pd.DataFrame, actual: str) -> dict:
    """Champion-distribution scores: log-loss and Brier of the title outcome
    (1-of-N indicator) — the metric the favorite-shrinkage alpha targets."""
    t = table.set_index("team")["p_win"]
    p = t.to_numpy(dtype=float)
    p = p / p.sum() if p.sum() > 0 else p
    idx = list(t.index).index(actual)
    p_act = float(np.clip(p[idx], 1e-12, 1.0))
    y = np.zeros_like(p); y[idx] = 1.0
    return {"champ_log_loss": round(-np.log(p_act), 5),
            "champ_brier": round(float(np.sum((p - y) ** 2)), 5)}


def finals_matches_with_features(year: int) -> pd.DataFrame:
    """The year's 64 real finals matches WITH pre-match feature differentials
    (for GBM scoring). Leakage-safe: online Elo and shift(1) rolling form are
    strictly pre-match for every row; only the models are fit pre-as_of."""
    first = pd.Timestamp(config.WC_FIRST_MATCH[year])
    end = (first + pd.Timedelta(days=46)).strftime("%Y-%m-%d")
    mt = build_match_table.build(end, write=False)
    wc = mt[(mt["tournament"] == "FIFA World Cup") & (mt["date"] >= first)].copy()
    assert len(wc) == 64, f"expected 64 finals matches for {year}, got {len(wc)}"
    return wc


def backtest_year(year: int, n_sims: int = config.N_SIMS_DEFAULT,
                  seed: int = config.RANDOM_SEED,
                  favorite_shrink_alpha: float = FAVORITE_SHRINK_ALPHA,
                  host_gamma_frac: float = HOST_GAMMA_FRAC) -> dict:
    from .train import GBM_ENABLED, GBM_BLEND_W   # late import (round toggles)

    as_of = config.WC_ASOF[year]
    try:
        mt = build_match_table.load(as_of)
    except FileNotFoundError:
        mt = build_match_table.build(as_of)
    assert mt["date"].max() < pd.Timestamp(as_of), "leakage in backtest table"

    model = DixonColesModel().fit(mt)
    try:
        tf = build_team_features.load(as_of)
    except FileNotFoundError:
        tf = build_team_features.build(as_of, year=year)
    model, _ = shrink_to_prior(model, tf, n0=SHRINK_N0)

    fx = tournament_fixture(year)
    hosts = tuple(fx["_meta"]["hosts"])
    table = simulate_tournament(model, fx["groups"], hosts,
                                n_sims=n_sims, seed=seed, fmt="wc32",
                                shootout_rates=shootout_rates_from_features(tf),
                                host_gamma_frac=host_gamma_frac,
                                favorite_shrink_alpha=favorite_shrink_alpha)

    actual = ACTUAL_CHAMPION[year]
    ranked = table.reset_index(drop=True)
    rank = int(ranked.index[ranked["team"] == actual][0]) + 1
    p_actual = float(ranked.loc[ranked["team"] == actual, "p_win"].iloc[0])
    champ = _champion_scores(table, actual)

    # ---- match-level scoring on the real finals -------------------------
    wc = finals_matches_with_features(year)
    probs = model.outcome_probs_df(wc)
    if GBM_ENABLED:
        gbm = GBMModel().fit(mt.dropna(subset=["form_ppg_diff", "rest_diff"]), None)
        wc_g = wc.fillna({"form_ppg_diff": 0, "form_gf_diff": 0,
                          "form_ga_diff": 0, "rest_diff": 0})
        probs = blend(probs, gbm.outcome_probs_df(wc_g), GBM_BLEND_W)
    scores = metrics.score_all(probs, wc["result"])
    cal = wc[["date", "home_team", "away_team", "result"]].copy()
    cal[["p_home", "p_draw", "p_away"]] = probs
    write_parquet(cal.assign(year=year), f"backtest_match_scores_{year}")

    out = {
        "year": year, "as_of": as_of, "n_matches_scored": int(len(wc)),
        "rps": scores["rps"], "log_loss": scores["log_loss"],
        "brier": scores["brier"], "accuracy": scores["accuracy"],
        "actual": actual, "champion_prob_rank_of_actual": rank,
        "p_win_actual": round(p_actual, 4),
        "champ_log_loss": champ["champ_log_loss"], "champ_brier": champ["champ_brier"],
        "favorite_shrink_alpha": favorite_shrink_alpha,
        "top5": ranked["team"].head(5).tolist(),
        "top5_p": [round(float(x), 4) for x in ranked["p_win"].head(5)],
    }
    print(f"[backtest] {year}: rps={out['rps']} ll={out['log_loss']} "
          f"acc={out['accuracy']} | {actual} rank={rank} p={p_actual:.3f} "
          f"champLL={champ['champ_log_loss']} | top5={out['top5']}")
    return out


def run(n_sims: int = config.N_SIMS_DEFAULT, seed: int = config.RANDOM_SEED,
        favorite_shrink_alpha: float = FAVORITE_SHRINK_ALPHA,
        host_gamma_frac: float = HOST_GAMMA_FRAC) -> dict:
    years = {}
    for year in config.BACKTEST_YEARS:
        years[f"wc{year}"] = backtest_year(
            year, n_sims=n_sims, seed=seed,
            favorite_shrink_alpha=favorite_shrink_alpha,
            host_gamma_frac=host_gamma_frac)
    from .match_model import XI_PER_YEAR
    from .train import GBM_ENABLED, GBM_BLEND_W
    summary = {
        "wc2018": years["wc2018"], "wc2022": years["wc2022"],
        "mean_rps": round(float(np.mean([years[k]["rps"] for k in years])), 5),
        "mean_champ_log_loss": round(float(np.mean(
            [years[k]["champ_log_loss"] for k in years])), 5),
        "mean_champ_brier": round(float(np.mean(
            [years[k]["champ_brier"] for k in years])), 5),
        "params": {"xi_per_year": XI_PER_YEAR, "shrink_n0": SHRINK_N0,
                   "gbm_enabled": GBM_ENABLED,
                   "gbm_blend_w": GBM_BLEND_W if GBM_ENABLED else 0.0,
                   "favorite_shrink_alpha": favorite_shrink_alpha,
                   "host_gamma_frac": host_gamma_frac},
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[backtest] mean_rps={summary['mean_rps']} "
          f"mean_champ_LL={summary['mean_champ_log_loss']} -> {SUMMARY_PATH}")
    return summary


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sims", type=int, default=config.N_SIMS_DEFAULT)
    args = ap.parse_args()
    run(n_sims=args.n_sims)
