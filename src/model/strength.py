"""Feature -> rating prior + empirical-Bayes shrinkage.

This is the bridge that makes engineered team features actually move match
predictions: we regress the Dixon-Coles fitted attack / defensive-weakness
parameters on the (standardized) team feature snapshot, predict a feature-based
prior for every tournament team, and shrink each team's DC parameters toward
that prior with pseudo-count ``n0`` (relative to the team's decayed effective
match count).

Imputed enrichment (NaN) is median-filled inside the snapshot, so an all-NaN
column (e.g. market value in the 2018 backtest) becomes constant and gets a
~zero ridge coefficient — graceful degradation, no leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .match_model import DixonColesModel

# numeric feature columns used for the prior (must exist in every snapshot)
# round 2: + p-1-01 (era-correct market value, ablation -0.00106 rps),
# p-1-02 (WC pedigree, -0.00030 combined), p-1-03 (squad_caps_top11, -0.00016).
# Excluded after one-at-a-time backtest ablation at xi=0.10/n0=32 (they WORSEN
# mean_rps; columns stay in the feature table and are revertible here):
#   form_ppg_comp_10 (+0.00001, collinearity churn — Agent-2 m-1-06)
#   n_players_ucl_qf (+0.00028), form_vs_elo_10 (+0.00009), pct_peak_age (+0.00005)
PRIOR_FEATURES = [
    "elo", "form_ppg_10", "gf_rate_10", "ga_rate_10",
    "matches_24m", "market_value_eur_m", "squad_avg_age",
    "coach_wc_experience", "coach_major_experience",
    "squad_caps_top11",
    # round 3 (Agent-2 p-2-01/02/03):
    #   wc_pedigree_decayed  REPLACES the {wc_ppg_shrunk, wc_deep_runs,
    #     wc_matches_since98} trio — one recency-weighted term, kills the
    #     wc_deep_runs +0.13 Brazil artifact (collinear sign-split).
    #   squad_club_coef      continuous elite-club exposure (replaces reverted
    #     n_players_ucl_qf).
    #   elo_trend_48m        rising/fading trajectory (shades coasting giants).
    "wc_pedigree_decayed", "squad_club_coef", "elo_trend_48m",
]
LOG_FEATURES = {"market_value_eur_m"}   # heavy-tailed -> log1p
# round 3 m-2-03: raised 1.0 -> 2.0 to damp the form/WC collinearity sign-split
# (form_ppg_10 was -0.10 vs gf_rate_10 +; stronger ridge stabilizes attributions).
RIDGE_ALPHA = 2.0
N_EFF_MIN = 8.0      # teams below this effective count don't inform the prior fit
SHRINK_N0 = 32.0     # pseudo-matches of prior weight (round 2 grid: 12 -> 32)


def _design(team_features: pd.DataFrame) -> tuple[np.ndarray, list[str], pd.Index]:
    df = team_features.set_index("team")
    cols, mats = [], []
    for c in PRIOR_FEATURES:
        if c not in df.columns:
            continue
        v = pd.to_numeric(df[c], errors="coerce")
        if v.notna().sum() == 0:
            continue  # fully imputed in this snapshot (e.g. enrichment in backtests)
        if c in LOG_FEATURES:
            v = np.log1p(v)
        v = v.fillna(v.median())
        sd = v.std()
        if not np.isfinite(sd) or sd < 1e-9:
            continue  # constant (e.g. fully-imputed in a backtest snapshot)
        mats.append(((v - v.mean()) / sd).to_numpy())
        cols.append(c)
    X = np.column_stack(mats) if mats else np.zeros((len(df), 0))
    return X, cols, df.index


def feature_prior(team_features: pd.DataFrame, model: DixonColesModel,
                  *, n_eff_min: float = N_EFF_MIN,
                  ) -> tuple[dict, dict, pd.DataFrame]:
    """Fit ridge att~features and defw~features across tournament teams.

    Returns (prior_att, prior_defw, coef_table)."""
    X, cols, teams = _design(team_features)
    if X.shape[1] == 0:
        return {}, {}, pd.DataFrame()

    have = np.array([
        t in model.att and model.n_eff.get(t, 0.0) >= n_eff_min for t in teams])
    if have.sum() < max(10, X.shape[1] + 2):   # not enough teams to fit
        return {}, {}, pd.DataFrame()

    y_att = np.array([model.att.get(t, 0.0) for t in teams])
    y_def = np.array([model.defw.get(t, 0.0) for t in teams])

    r_att = Ridge(alpha=RIDGE_ALPHA).fit(X[have], y_att[have])
    r_def = Ridge(alpha=RIDGE_ALPHA).fit(X[have], y_def[have])

    pa = r_att.predict(X)
    pdw = r_def.predict(X)
    prior_att = {t: float(v) for t, v in zip(teams, pa)}
    prior_defw = {t: float(v) for t, v in zip(teams, pdw)}

    coef_table = pd.DataFrame({
        "feature": cols,
        "coef_attack": r_att.coef_,
        "coef_def_weakness": r_def.coef_,
    })
    coef_table["net_strength_effect"] = coef_table["coef_attack"] - coef_table["coef_def_weakness"]
    return prior_att, prior_defw, coef_table


def shrink_to_prior(model: DixonColesModel, team_features: pd.DataFrame,
                    *, n0: float = SHRINK_N0) -> tuple[DixonColesModel, pd.DataFrame]:
    """Apply EB shrinkage in place; returns (model, coef_table for viz)."""
    prior_att, prior_defw, coefs = feature_prior(team_features, model)
    if prior_att:
        model.apply_shrinkage(prior_att, prior_defw, n0)
    return model, coefs
