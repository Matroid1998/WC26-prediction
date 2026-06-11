"""Targeted pipeline tests: leakage guards + simulation invariants.
Run: py -m pytest tests/test_pipeline.py -q
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# synthetic 1998-window match data (no network, no cache dependency)
# ---------------------------------------------------------------------------
def _synthetic_results(n: int = 120, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    teams = ["Alphaland", "Betagua", "Gammastan", "Deltavia", "Epsilonia", "Zetania"]
    dates = pd.date_range("2016-01-15", "2019-06-20", periods=n)
    rows = []
    for d in dates:
        h, a = rng.choice(teams, size=2, replace=False)
        hs, as_ = int(rng.poisson(1.5)), int(rng.poisson(1.1))
        rows.append({
            "date": d, "home_team": h, "away_team": a,
            "home_score": hs, "away_score": as_,
            "neutral": bool(rng.random() < 0.3), "tournament": "Friendly",
            "is_competitive": False, "is_friendly": True, "is_world_cup": False,
            "result": "H" if hs > as_ else ("A" if hs < as_ else "D"),
            "shootout_winner": pd.NA,
        })
    return pd.DataFrame(rows)


def test_match_table_leakage_guard():
    from src.features import build_match_table
    res = _synthetic_results()
    as_of = "2018-06-13"
    mt = build_match_table.build(as_of, results=res, write=False)
    assert mt["date"].max() < pd.Timestamp(as_of)
    # rows on/after the cutoff must be excluded even though the source has them
    assert (res["date"] >= pd.Timestamp(as_of)).any()
    assert len(mt) < len(res)


def test_context_rejects_future_rows():
    from src.features.registry import Context
    res = _synthetic_results()
    with pytest.raises(AssertionError, match="leakage"):
        Context(as_of="2017-01-01", teams=["Alphaland"], hosts=(),
                results=res, elo=pd.Series(dtype=float))


def test_elo_is_strictly_pre_match():
    from src.features.elo_engine import compute_elo, BASE_RATING
    res = _synthetic_results()
    elo = compute_elo(res)
    # first appearance of every team must start at the base rating (no future info)
    seen = set()
    for _, row in elo.iterrows():
        for side in ("home", "away"):
            t = row[f"{side}_team"]
            if t not in seen:
                assert row[f"elo_{side}_pre"] == BASE_RATING
                seen.add(t)


def _uniform_model(teams):
    from src.model.match_model import DixonColesModel
    m = DixonColesModel()
    m.mu, m.gamma, m.rho = 0.25, 0.25, 0.0
    m.att = {t: 0.0 for t in teams}
    m.defw = {t: 0.0 for t in teams}
    m.n_eff = {t: 30.0 for t in teams}
    return m


def test_simulation_invariants_wc48():
    import json
    from src.common import config
    from src.model.simulate import simulate_tournament

    fixture = json.loads(
        (config.RAW / "fixtures" / "wc2026_groups.json").read_text(encoding="utf-8"))
    groups = fixture["groups"]
    teams = [t for g in groups.values() for t in g]
    model = _uniform_model(teams)
    table = simulate_tournament(model, groups, config.HOST_NATIONS_2026,
                                n_sims=400, seed=42, fmt="wc48")

    assert len(table) == 48 and set(table["team"]) == set(teams)
    assert abs(table["p_win"].sum() - 1.0) < 1e-9          # exactly one champion/sim
    assert ((table["p_win"] >= 0) & (table["p_win"] <= 1)).all()
    # survival monotonicity: P(reach later round) <= P(reach earlier round)
    chain = ["p_r32", "p_r16", "p_qf", "p_semi", "p_final", "p_win"]
    M = table[chain].to_numpy()
    assert (np.diff(M, axis=1) <= 1e-12).all()
    assert abs(table["p_final"].sum() - 2.0) < 1e-9        # two finalists/sim
    # with equal strengths, hosts (home advantage) should beat the field average
    host_p = table.loc[table["team"].isin(config.HOST_NATIONS_2026), "p_win"].mean()
    assert host_p > 1.0 / 48


def test_simulation_invariants_wc32():
    import json
    from src.common import config
    from src.model.simulate import simulate_tournament

    fixture = json.loads(
        (config.RAW / "fixtures" / "wc2018_groups.json").read_text(encoding="utf-8"))
    groups = fixture["groups"]
    teams = [t for g in groups.values() for t in g]
    model = _uniform_model(teams)
    table = simulate_tournament(model, groups, ("Russia",), n_sims=400, seed=42, fmt="wc32")
    assert len(table) == 32
    assert abs(table["p_win"].sum() - 1.0) < 1e-9
    assert abs(table["p_r16"].sum() - 16.0) < 1e-9         # 16 teams reach the R16


# ---------------------------------------------------------------------------
# round-2 builders (p-1-01 .. p-1-06): leakage + correctness on synthetic data
# ---------------------------------------------------------------------------
def _ctx(as_of="2018-06-13", teams=("Alphaland", "Betagua"), results=None):
    from src.features.registry import Context
    res = _synthetic_results() if results is None else results
    res = res[res["date"] < pd.Timestamp(as_of)].reset_index(drop=True)
    return Context(as_of=as_of, teams=list(teams), hosts=(), results=res,
                   elo=pd.Series(dtype=float))


def _with_wc(res, rows):
    """Mark given row indices as WC finals matches."""
    res = res.copy()
    res["tournament"] = "Friendly"
    res.loc[rows, "tournament"] = "FIFA World Cup"
    res.loc[rows, "is_world_cup"] = True
    return res


def test_wc_pedigree_counts_only_pre_asof_finals():
    from src.features.registry import _b_wc_matches_since98, _b_wc_ppg_shrunk, WC_PPG_PRIOR
    res = _synthetic_results()
    # matches 5..9 are WC-2017; everything after as_of is WC too (must not count)
    late = res.index[res["date"] >= pd.Timestamp("2018-06-13")]
    res = _with_wc(res, list(range(5, 10)) + list(late))
    ctx = _ctx(results=res)
    n = _b_wc_matches_since98(ctx)
    # only the 5 pre-cutoff WC matches can contribute (2 teams each)
    assert n.sum() <= 10
    # qualifiers must not count: ppg prior holds exactly for a no-WC team
    res2 = res.copy()
    res2.loc[5:9, "tournament"] = "FIFA World Cup qualification"
    ppg = _b_wc_ppg_shrunk(_ctx(results=res2))
    assert (ppg == WC_PPG_PRIOR).all()


def test_market_value_is_era_selected():
    from src.features.registry import _b_market_value
    # non-tournament cutoff -> NaN regardless of crawled files (no era file)
    vals = _b_market_value(_ctx(as_of="2019-01-01"))
    assert vals.isna().all()


def test_squad_features_nan_for_non_tournament_asof():
    from src.features.registry import (_b_squad_caps_top11, _b_pct_peak_age,
                                       _b_n_players_ucl_qf)
    ctx = _ctx(as_of="2019-01-01")
    for b in (_b_squad_caps_top11, _b_pct_peak_age, _b_n_players_ucl_qf):
        assert b(ctx).isna().all(), b.__name__


def test_shootout_rate_prior_and_counting():
    from src.features.registry import _b_shootout_rate
    res = _synthetic_results()
    res.loc[3, "shootout_winner"] = "Alphaland"  # involves whoever played match 3
    res.loc[3, ["home_team", "away_team"]] = ["Alphaland", "Betagua"]
    s = _b_shootout_rate(_ctx(results=res))
    assert abs(s["Alphaland"] - 6.0 / 11.0) < 1e-12   # (1+5)/(1+10)
    assert abs(s["Betagua"] - 5.0 / 11.0) < 1e-12     # (0+5)/(1+10)


def test_form_vs_elo_is_bounded_and_pre_match():
    from src.features.registry import _b_form_vs_elo_10
    ctx = _ctx()
    v = _b_form_vs_elo_10(ctx)
    assert v.notna().all() and (v.abs() <= 1.0).all()
    # computed elo table must respect the cutoff
    assert ctx.get_elo_matches()["date"].max() < pd.Timestamp(ctx.as_of)


def test_shootout_skill_moves_ko_probability():
    m = _uniform_model(["A", "B"])
    p_fair = m.p_advance_knockout("A", "B", p_shootout_home=0.5)
    p_good = m.p_advance_knockout("A", "B", p_shootout_home=0.9)
    assert p_good > p_fair > m.p_advance_knockout("A", "B", p_shootout_home=0.1)


def test_rps_known_values():
    from src.model.metrics import rps
    # certain correct prediction -> 0; uniform on a home win -> ((1/3-1)^2+(2/3-1)^2)/2
    assert rps(np.array([[1.0, 0.0, 0.0]]), ["H"]) == 0.0
    expected = ((1 / 3 - 1) ** 2 + (2 / 3 - 1) ** 2) / 2
    assert abs(rps(np.array([[1 / 3, 1 / 3, 1 / 3]]), ["H"]) - expected) < 1e-12
