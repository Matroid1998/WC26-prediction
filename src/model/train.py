"""Fit the match model for a snapshot ``as_of``.

- Holdout validation (clean, no shrinkage leakage): fit DC on matches with
  ``days_to_asof > HOLDOUT_DAYS``, score 3-way probabilities on the most recent
  ``HOLDOUT_DAYS`` window. The optional GBM is scored on the same split.
- Final model: refit on ALL matches before ``as_of``, then EB-shrink team
  parameters toward the feature prior (strength.py).

Persists: processed/model_<asof>.json, processed/match_metrics_<asof>.json,
processed/prior_coefs_<asof>.parquet.
"""
from __future__ import annotations

import json

import pandas as pd

from ..common import config
from ..common.io import write_parquet
from ..features import build_match_table, build_team_features
from . import metrics
from .match_model import DixonColesModel, GBMModel, blend
from .strength import shrink_to_prior, SHRINK_N0

HOLDOUT_DAYS = 730.0
# round 2: GBM blend ENABLED (Agent-2 model change #1), w from the backtest
# gate at xi=0.10/n0=32: w=0.45 -> mean_rps 0.21063 vs 0.21221 DC-only
# (holdout rps 0.16540 vs 0.16811). The blend applies to MATCH-LEVEL
# probabilities (holdout + backtest scoring); the Monte-Carlo simulator stays
# scoreline-driven (Dixon-Coles), which the GBM cannot produce.
GBM_ENABLED = True
GBM_BLEND_W = 0.45


def _tag(as_of: str) -> str:
    return as_of.replace("-", "")


def model_path(as_of: str):
    return config.PROCESSED / f"model_{_tag(as_of)}.json"


def train_for(as_of: str, *, year: int | None = None, with_gbm_eval: bool = True,
              use_gbm: bool = GBM_ENABLED) -> tuple[DixonColesModel, dict]:
    try:
        mt = build_match_table.load(as_of)
    except FileNotFoundError:
        mt = build_match_table.build(as_of)
    assert mt["date"].max() < pd.Timestamp(as_of)

    # ---- holdout metrics (no shrinkage: prior features at as_of would peek
    # past the validation matches) -------------------------------------
    tr = mt[mt["days_to_asof"] > HOLDOUT_DAYS]
    va = mt[mt["days_to_asof"] <= HOLDOUT_DAYS]
    out_metrics: dict = {"as_of": as_of, "n_train": len(tr), "n_holdout": len(va)}
    if len(va) >= 200:
        dc_h = DixonColesModel().fit(tr)
        p_dc = dc_h.outcome_probs_df(va)
        out_metrics["dixon_coles_holdout"] = metrics.score_all(p_dc, va["result"])
        if with_gbm_eval:
            try:
                gbm = GBMModel().fit(tr.dropna(subset=["form_ppg_diff", "rest_diff"]),
                                     None)
                va_g = va.fillna({"form_ppg_diff": 0, "form_gf_diff": 0,
                                  "form_ga_diff": 0, "rest_diff": 0})
                p_gbm = gbm.outcome_probs_df(va_g)
                out_metrics["gbm_holdout"] = metrics.score_all(p_gbm, va["result"])
                out_metrics["blend_holdout"] = metrics.score_all(
                    blend(p_dc, p_gbm, GBM_BLEND_W), va["result"])
            except Exception as exc:
                out_metrics["gbm_holdout"] = f"failed: {exc!r}"

    # ---- final fit on everything + feature-prior shrinkage -------------
    model = DixonColesModel().fit(mt)
    if year is not None:
        try:
            tf = build_team_features.load(as_of)
        except FileNotFoundError:
            tf = build_team_features.build(as_of, year=year)
        model, coefs = shrink_to_prior(model, tf, n0=SHRINK_N0)
        if len(coefs):
            write_parquet(coefs, f"prior_coefs_{_tag(as_of)}")
    out_metrics["params"] = {
        "xi_per_year": model.xi, "friendly_weight": model.friendly_weight,
        "alpha_l2": model.alpha, "mu": round(model.mu, 4),
        "home_advantage_gamma": round(model.gamma, 4), "rho": round(model.rho, 4),
        "shrink_n0": model.shrink_n0, "n_teams": len(model.att),
        "gbm_enabled": use_gbm, "gbm_blend_w": GBM_BLEND_W if use_gbm else 0.0,
    }

    model.to_json(model_path(as_of))
    (config.PROCESSED / f"match_metrics_{_tag(as_of)}.json").write_text(
        json.dumps(out_metrics, indent=2), encoding="utf-8")
    hold = out_metrics.get("dixon_coles_holdout", {})
    print(f"[train] as_of={as_of}: {len(mt):,} matches; "
          f"holdout({out_metrics['n_holdout']}) DC rps={hold.get('rps')} "
          f"ll={hold.get('log_loss')} acc={hold.get('accuracy')}; "
          f"gamma={model.gamma:.3f} rho={model.rho:.4f}")
    return model, out_metrics


def load_model(as_of: str) -> DixonColesModel:
    return DixonColesModel.from_json(model_path(as_of))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2026, choices=(2018, 2022, 2026))
    args = ap.parse_args()
    train_for(config.WC_ASOF[args.year], year=args.year)
