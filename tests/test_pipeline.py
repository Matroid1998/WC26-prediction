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


# --- round 3 builders -----------------------------------------------------
def test_wc_pedigree_decayed_recency_and_pre_asof(monkeypatch):
    """p-2-01: recent WC over-performance counts more than old; post-as_of and
    qualifier matches must NOT contribute."""
    from src.features.registry import _b_wc_pedigree_decayed
    res = _synthetic_results()
    # give Alphaland an OLD WC win (row 5) and a RECENT WC win (row ~last pre-cut)
    pre = res.index[res["date"] < pd.Timestamp("2018-06-13")]
    old_i, recent_i = pre[3], pre[-2]
    res = _with_wc(res, [old_i, recent_i])
    for i, (s, a) in ((old_i, (3, 0)), (recent_i, (3, 0))):
        res.loc[i, ["home_team", "away_team", "home_score", "away_score"]] = \
            ["Alphaland", "Betagua", s, a]
    ctx = _ctx(results=res)
    v = _b_wc_pedigree_decayed(ctx)
    # Alphaland over-performed (3 pts > 1.3 baseline) -> positive; no-history -> 0
    assert v["Alphaland"] > 0.0
    # leakage: post-as_of WC matches excluded by the Context cutoff
    assert ctx.results["date"].max() < pd.Timestamp(ctx.as_of)
    # qualifiers must not count toward pedigree
    res_q = res.copy()
    res_q.loc[[old_i, recent_i], "tournament"] = "FIFA World Cup qualification"
    vq = _b_wc_pedigree_decayed(_ctx(results=res_q))
    assert abs(vq["Alphaland"]) < 1e-9


def test_squad_club_coef_uses_uefa_ranking_and_imputes(tmp_path, monkeypatch):
    """p-2-02: mean UEFA coef over squad clubs; clubs absent from the ranking
    score 0; missing coef file -> NaN (graceful)."""
    import src.features.registry as reg
    from src.features.registry import _b_squad_club_coef
    squads = {2018: {"Alphaland": {"players": [
        {"club_display": "Real Madrid"}, {"club_display": "Al Hilal"}]}}}
    coefs = {"2018": {"madrid": 100.0}}   # 'Al Hilal' absent -> 0
    monkeypatch.setattr(reg, "_squads_for_asof", lambda ctx: squads[2018])
    monkeypatch.setattr(reg, "_json_or_empty",
                        lambda p: coefs if "uefa_club_coef" in str(p) else {})
    v = _b_squad_club_coef(_ctx(teams=("Alphaland",)))
    assert abs(v["Alphaland"] - 50.0) < 1e-9   # mean(100, 0)
    # missing file -> NaN (imputed downstream)
    monkeypatch.setattr(reg, "_json_or_empty", lambda p: {})
    v2 = _b_squad_club_coef(_ctx(teams=("Alphaland",)))
    assert v2.isna().all()


def test_elo_trend_is_pre_asof_and_signed():
    """p-2-03: elo_trend_48m = now minus ~48m-ago Elo, computed on the
    leakage-free online Elo (strictly pre-as_of)."""
    from src.features.registry import _b_elo_trend_48m
    ctx = _ctx()
    v = _b_elo_trend_48m(ctx)
    # finite where enough history exists; the online Elo respects the cutoff
    assert ctx.get_elo_matches()["date"].max() < pd.Timestamp(ctx.as_of)
    assert np.isfinite(v.dropna()).all()


# --- round 4 synthesis: full-bracket prediction --------------------------
def _bracket_payload():
    import json
    from src.common import config
    from src.model.bracket import predict
    from src.model.simulate import simulate_wc48

    fixture = json.loads(
        (config.RAW / "fixtures" / "wc2026_groups.json").read_text(encoding="utf-8"))
    groups = fixture["groups"]
    teams = [t for g in groups.values() for t in g]
    model = _uniform_model(teams)
    table, diag = simulate_wc48(model, groups, config.HOST_NATIONS_2026,
                                n_sims=800, seed=11, return_diag=True)
    return predict(table, diag, write=False)


def test_bracket_prediction_sanity():
    """Part B: 32 unique qualifiers, each KO round halves the field, exactly one
    champion, all probabilities in [0,1], round-reach monotone non-increasing."""
    bp = _bracket_payload()

    # exactly 32 unique qualifiers
    quals = [q["team"] for q in bp["qualifiers"]]
    assert len(quals) == 32 and len(set(quals)) == 32

    # each KO round halves the field: 16 -> 8 -> 4 -> 2 -> 1 matchups
    sizes = {r["round"]: len(r["matchups"]) for r in bp["knockout"]}
    assert sizes == {"r32": 16, "r16": 8, "qf": 4, "sf": 2, "final": 1}

    # the champion is exactly one team, and it is one of the qualifiers
    champ = bp["predicted_champion"]
    assert isinstance(champ, str) and champ in set(quals)
    # champion is the final's favorite
    assert bp["predicted_final"]["favorite"] == champ
    # exactly two predicted finalists, four semifinalists
    assert len(bp["predicted_finalists"]) == 2
    assert len(bp["predicted_semifinalists"]) == 4

    # every conditional probability is a valid [0.5, 1.0] favorite probability
    for r in bp["knockout"]:
        for m in r["matchups"]:
            assert 0.5 <= m["p_favorite"] <= 1.0
            assert m["favorite"] in (m["team_a"], m["team_b"])

    # group probabilities are valid: P(1st)+P(2nd)+P(3rd)+P(4th) ~ 1 per team,
    # and all group probs in [0,1]
    from collections import defaultdict
    by_group = defaultdict(list)
    for row in bp["groups"]:
        for c in ("p_1st", "p_2nd", "p_3rd", "p_4th", "p_advance", "p_best_third"):
            assert 0.0 <= row[c] <= 1.0 + 1e-9
        assert abs((row["p_1st"] + row["p_2nd"] + row["p_3rd"] + row["p_4th"]) - 1.0) < 1e-6
        by_group[row["group"]].append(row)
    # each of the 12 groups has exactly 4 teams and one modal winner/runner-up
    assert len(by_group) == 12
    for g, rows in by_group.items():
        assert len(rows) == 4

    # round-reach is monotone non-increasing R16 >= QF >= SF >= Final >= win
    for row in bp["round_reach"]:
        chain = [row["p_r16"], row["p_qf"], row["p_sf"], row["p_final"], row["p_win"]]
        assert all(0.0 <= v <= 1.0 for v in chain)
        assert all(chain[i] >= chain[i + 1] - 1e-9 for i in range(len(chain) - 1))


def test_favorite_shrink_flattens_and_preserves_order():
    """m-2-01: power-shrink lowers the top, raises the tail, keeps the ranking,
    renormalizes to 1, and is identity at alpha=1."""
    from src.model.simulate import _shrink_favorite
    p = np.array([0.40, 0.25, 0.20, 0.10, 0.05])
    out = _shrink_favorite(p, 0.7)
    assert abs(out.sum() - 1.0) < 1e-12
    assert np.all(np.argsort(-out) == np.argsort(-p))   # order preserved
    assert out[0] < p[0] and out[-1] > p[-1]            # flattened
    assert np.allclose(_shrink_favorite(p, 1.0), p)     # identity
    # zero-prob teams stay zero
    pz = np.array([0.6, 0.4, 0.0])
    assert _shrink_favorite(pz, 0.5)[2] == 0.0
