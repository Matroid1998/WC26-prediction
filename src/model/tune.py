"""Round-2 tuning experiments (Agent-2 model-change proposals).

All selection is MATCH-LEVEL on the 2018+2022 backtest finals (the 128 real WC
matches): mean RPS primary, log-loss tie-break. No simulation needed — RPS does
not depend on the Monte-Carlo stage.

1. Joint grid over xi_per_year (time decay) x shrink_n0 (EB shrinkage).
2. GBM blend weight w in {0, 0.25, 0.35, 0.45} at the chosen (xi, n0).
   GBM features for the scored finals matches are pre-match by construction
   (online Elo + shift(1) rolling form), built from a table cut AFTER the
   tournament but selecting only the tournament rows; the models themselves
   are fit strictly on pre-as_of data.
3. Host home-advantage fraction in {0.0, 0.5, 0.75, 1.0, 1.25} applied to the
   host's non-neutral finals matches (8 of 128 — low power, report only).

Writes processed/tuning_round2.json. Run: py -m src.model.tune
"""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd

from ..common import config
from ..features import build_match_table, build_team_features
from . import metrics
from .match_model import DixonColesModel, GBMModel, blend
from .strength import shrink_to_prior

OUT_PATH = config.PROCESSED / "tuning_round2.json"

GRID_XI = (0.10, 0.15, 0.20, 0.30, 0.40)
GRID_N0 = (6.0, 12.0, 20.0, 32.0)
GRID_W = (0.0, 0.25, 0.35, 0.45)
GRID_HOST_FRAC = (0.0, 0.5, 0.75, 1.0, 1.25)


def _year_inputs(year: int):
    from .backtest import finals_matches_with_features
    as_of = config.WC_ASOF[year]
    mt = build_match_table.load(as_of)
    assert mt["date"].max() < pd.Timestamp(as_of)
    tf = build_team_features.load(as_of)
    wc = finals_matches_with_features(year)
    return mt, tf, wc


def run() -> dict:
    data = {y: _year_inputs(y) for y in config.BACKTEST_YEARS}

    # ---- 1. xi x n0 grid -------------------------------------------------
    rows = []
    for xi in GRID_XI:
        base = {y: DixonColesModel(xi=xi).fit(data[y][0]) for y in data}
        for n0 in GRID_N0:
            rps_l, ll_l = [], []
            for y, (mt, tf, wc) in data.items():
                m = copy.deepcopy(base[y])
                m, _ = shrink_to_prior(m, tf, n0=n0)
                s = metrics.score_all(m.outcome_probs_df(wc), wc["result"])
                rps_l.append(s["rps"])
                ll_l.append(s["log_loss"])
            rows.append({"xi": xi, "n0": n0,
                         "rps_2018": rps_l[0], "rps_2022": rps_l[1],
                         "mean_rps": round(float(np.mean(rps_l)), 5),
                         "mean_ll": round(float(np.mean(ll_l)), 5)})
            print(f"[tune] xi={xi:.2f} n0={n0:>4} mean_rps={rows[-1]['mean_rps']} "
                  f"mean_ll={rows[-1]['mean_ll']}")
    grid = pd.DataFrame(rows).sort_values(["mean_rps", "mean_ll"]).reset_index(drop=True)
    best = grid.iloc[0]
    xi_b, n0_b = float(best["xi"]), float(best["n0"])
    print(f"[tune] BEST grid cell: xi={xi_b} n0={n0_b} mean_rps={best['mean_rps']}")

    # shrunk models at the chosen cell (reused below)
    shrunk = {}
    for y, (mt, tf, wc) in data.items():
        m = DixonColesModel(xi=xi_b).fit(mt)
        m, _ = shrink_to_prior(m, tf, n0=n0_b)
        shrunk[y] = m

    # ---- 2. GBM blend weight --------------------------------------------
    gbm_rows = []
    for w in GRID_W:
        rps_l, ll_l = [], []
        for y, (mt, tf, wc) in data.items():
            p_dc = shrunk[y].outcome_probs_df(wc)
            if w > 0:
                tr = mt.dropna(subset=["form_ppg_diff", "rest_diff"])
                gbm = GBMModel().fit(tr, None)
                wc_g = wc.fillna({"form_ppg_diff": 0, "form_gf_diff": 0,
                                  "form_ga_diff": 0, "rest_diff": 0})
                p = blend(p_dc, gbm.outcome_probs_df(wc_g), w)
            else:
                p = p_dc
            s = metrics.score_all(p, wc["result"])
            rps_l.append(s["rps"])
            ll_l.append(s["log_loss"])
        gbm_rows.append({"w": w, "rps_2018": rps_l[0], "rps_2022": rps_l[1],
                         "mean_rps": round(float(np.mean(rps_l)), 5),
                         "mean_ll": round(float(np.mean(ll_l)), 5)})
        print(f"[tune] gbm w={w} mean_rps={gbm_rows[-1]['mean_rps']} "
              f"mean_ll={gbm_rows[-1]['mean_ll']}")
    gbm_tab = pd.DataFrame(gbm_rows).sort_values(["mean_rps", "mean_ll"]).reset_index(drop=True)
    w_b = float(gbm_tab.iloc[0]["w"])

    # ---- 3. host home-advantage fraction (8/128 matches -> report only) --
    host_rows = []
    for frac in GRID_HOST_FRAC:
        rps_l = []
        for y, (mt, tf, wc) in data.items():
            wc2 = wc.copy()
            wc2["home_adv_active"] = wc2["home_adv_active"] * frac
            s = metrics.score_all(shrunk[y].outcome_probs_df(wc2), wc2["result"])
            rps_l.append(s["rps"])
        host_rows.append({"host_frac": frac,
                          "mean_rps": round(float(np.mean(rps_l)), 5)})
        print(f"[tune] host_frac={frac} mean_rps={host_rows[-1]['mean_rps']}")

    out = {
        "grid": grid.to_dict("records"),
        "best": {"xi_per_year": xi_b, "shrink_n0": n0_b,
                 "mean_rps": float(best["mean_rps"]), "mean_ll": float(best["mean_ll"])},
        "gbm_blend": gbm_tab.to_dict("records"),
        "gbm_best_w": w_b,
        "host_frac": host_rows,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[tune] wrote {OUT_PATH}")
    return out


if __name__ == "__main__":
    run()
