"""Full-bracket prediction (Part B deliverable).

From the final N=50,000 Monte-Carlo simulation of the REAL 2026 structure
(12 groups -> top 2 + 8 best thirds -> R32 -> ... -> Final), produce a single,
concrete predicted bracket:

1. Predicted group standings for all 12 groups (P(1st/2nd/3rd/4th), P(advance),
   expected points), plus the modal winner / runner-up / best thirds.
2. The 32 modal qualifiers (12 modal winners + 12 modal runners-up + the 8
   teams most likely to finish among the best thirds), slotted into the official
   FIFA bracket (data/raw/fixtures/wc2026_bracket.json).
3. The most-likely knockout tree (R32 -> R16 -> QF -> SF -> Final), built by
   advancing the higher-conditional-probability team at every tie; each tie
   reports both teams + the favorite's conditional win probability.
4. Per-team round-reach probabilities (P(R16), P(QF), P(SF), P(Final), p_win).

Writes:
  reports/bracket_prediction.json          (machine-readable, full bracket)
  reports/predicted_group_standings.csv
  reports/round_reach_probabilities.csv
"""
from __future__ import annotations

import json

import pandas as pd

from ..common import config
from ..common.io import read_json
from .simulate import (simulate_wc48, _assign_third_slots,
                       HOST_GAMMA_FRAC, FAVORITE_SHRINK_ALPHA)

BRACKET_JSON = config.REPORTS / "bracket_prediction.json"
STANDINGS_CSV = config.REPORTS / "predicted_group_standings.csv"
REACH_CSV = config.REPORTS / "round_reach_probabilities.csv"


def _modal_qualifiers(diag: dict) -> tuple[dict, dict, list[str], dict]:
    """Modal group winner & runner-up per group + the 8 best-third teams.

    Returns (winners{g->team}, runners{g->team}, best_thirds[list of 8 teams],
    third_group{team->group})."""
    gdf = pd.DataFrame(diag["groups"])
    winners, runners, third_group = {}, {}, {}
    group_third_cand = {}   # g -> (team, p_best_third) for the group's likely 3rd
    for g in diag["letters"]:
        sub = gdf[gdf["group"] == g]
        winners[g] = sub.loc[sub["p_1st"].idxmax(), "team"]
        # modal runner-up = highest P(2nd) among the NON-winner teams
        rem = sub[sub["team"] != winners[g]]
        runners[g] = rem.loc[rem["p_2nd"].idxmax(), "team"]
        # group's most-likely qualifying-third candidate, excluding its modal
        # winner/runner-up (only one team per group can take the 3rd-place slot,
        # and that team is by construction not the group's top two)
        third_pool = sub[~sub["team"].isin([winners[g], runners[g]])]
        cand = third_pool.loc[third_pool["p_best_third"].idxmax()]
        group_third_cand[g] = (cand["team"], float(cand["p_best_third"]))
    # 8 best thirds: the 8 groups whose 3rd-place candidate is most likely to be
    # among the best thirds (at most one qualifying third per group)
    ranked = sorted(group_third_cand.items(), key=lambda kv: -kv[1][1])[:8]
    best_thirds = [team for _, (team, _p) in ranked]
    for g, (team, _p) in ranked:
        third_group[team] = g
    return winners, runners, best_thirds, third_group


def _seed_r32(diag: dict, winners: dict, runners: dict,
              best_thirds: list[str], third_group: dict) -> dict[str, tuple[str, str]]:
    """Fill the official R32 slots with the modal qualifiers.

    W_<g>/RU_<g> come straight from the modal winner/runner-up; the T:<groups>
    third-place slots are filled with the deterministic Annex-C-style assignment
    (same backtracking the simulator uses), seeded from the modal best-third
    groups."""
    bracket = diag["bracket"]
    # third slots in match-number order with their allowed groups
    slots = [(mid, frozenset(spec.split(":")[1].split("/")))
             for mid, pair in bracket["r32"].items()
             for spec in pair if spec.startswith("T:")]
    qualified_groups = tuple(sorted(third_group[t] for t in best_thirds))
    assign = _assign_third_slots(qualified_groups, slots, {})   # mid -> group
    group_to_third = {third_group[t]: t for t in best_thirds}

    def team_for(spec: str, mid: str) -> str:
        if spec.startswith("W_"):
            return winners[spec[2:]]
        if spec.startswith("RU_"):
            return runners[spec[3:]]
        # T: third-place slot
        g = assign.get(mid)
        return group_to_third.get(g, f"3rd({g})")

    r32: dict[str, tuple[str, str]] = {}
    for mid, (sa, sb) in bracket["r32"].items():
        r32[mid] = (team_for(sa, mid), team_for(sb, mid))
    return r32


def _build_tree(diag: dict, r32: dict[str, tuple[str, str]]) -> dict:
    """Advance the higher-conditional-probability team at every tie.

    Returns {round_name: [ {match, team_a, team_b, favorite, p_favorite}, ... ]}
    plus the realized winner per match-id (for chaining)."""
    sim = diag["sim"]
    bracket = diag["bracket"]
    winner_of: dict[str, str] = {}
    rounds: dict[str, list] = {}

    def play(mid: str, a: str, b: str) -> str:
        pa = sim.p_advance_named(a, b)
        fav, pf = (a, pa) if pa >= 0.5 else (b, 1.0 - pa)
        rounds.setdefault(_round, []).append({
            "match": mid, "team_a": a, "team_b": b,
            "favorite": fav, "p_favorite": round(float(pf), 4),
        })
        winner_of[mid] = fav
        return fav

    _round = "r32"
    for mid, (a, b) in r32.items():
        play(mid, a, b)
    for _round, key_ in (("r16", "r16"), ("qf", "qf"), ("sf", "sf"), ("final", "final")):
        for mid, (ma, mb) in bracket[key_].items():
            play(mid, winner_of[ma], winner_of[mb])

    champion = winner_of["M104"]
    return {"rounds": rounds, "winner_of": winner_of, "champion": champion}


def _live_status(diag: dict) -> tuple[dict, dict]:
    """From the live state in ``diag``, return (realized{team->row},
    status{team->'qualified'|'eliminated'|'in_contention'}). Empty when there is
    no live conditioning (pre-tournament)."""
    live = diag.get("live")
    if live is None or not getattr(live, "any_played", lambda: False)():
        return {}, {}
    from .live_state import realized_group_points
    rp = realized_group_points(live)
    realized = {r["team"]: {k: int(r[k]) for k in
                ("played", "points", "gf", "ga", "gd")}
                for _, r in rp.iterrows()}
    # qualification status from the conditioned sim placement distribution:
    #   p_advance == 1 -> mathematically through; == 0 -> mathematically out.
    gdf = pd.DataFrame(diag["groups"]).set_index("team")
    status = {}
    for t in realized:
        padv = float(gdf.loc[t, "p_advance"]) if t in gdf.index else 0.0
        if padv >= 0.9995:
            status[t] = "qualified"
        elif padv <= 0.0005:
            status[t] = "eliminated"
        else:
            status[t] = "in_contention"
    return realized, status


def predict(table: pd.DataFrame, diag: dict, *, write: bool = True) -> dict:
    """Assemble + (optionally) persist the full bracket prediction."""
    p_win = table.set_index("team")
    winners, runners, best_thirds, third_group = _modal_qualifiers(diag)
    r32 = _seed_r32(diag, winners, runners, best_thirds, third_group)
    tree = _build_tree(diag, r32)
    realized, status = _live_status(diag)

    # ---- group standings table -------------------------------------------
    gdf = pd.DataFrame(diag["groups"]).copy()
    gdf["modal_winner"] = gdf["group"].map(winners)
    gdf["modal_runner_up"] = gdf["group"].map(runners)
    bt_set = set(best_thirds)
    gdf["is_predicted_best_third"] = gdf["team"].isin(bt_set)
    if realized:    # LIVE: surface already-earned points + qualification status
        gdf["points_so_far"] = gdf["team"].map(lambda t: realized.get(t, {}).get("points"))
        gdf["played_so_far"] = gdf["team"].map(lambda t: realized.get(t, {}).get("played"))
        gdf["gd_so_far"] = gdf["team"].map(lambda t: realized.get(t, {}).get("gd"))
        gdf["live_status"] = gdf["team"].map(lambda t: status.get(t, ""))
    gdf = gdf.sort_values(["group", "p_advance"], ascending=[True, False])
    if write:
        gcols = ["group", "team", "p_1st", "p_2nd", "p_3rd", "p_4th",
                 "p_advance", "p_best_third", "exp_points",
                 "modal_winner", "modal_runner_up", "is_predicted_best_third"]
        if realized:
            gcols += ["points_so_far", "played_so_far", "gd_so_far", "live_status"]
        out = gdf[gcols].copy()
        for c in ("p_1st", "p_2nd", "p_3rd", "p_4th", "p_advance", "p_best_third"):
            out[c] = out[c].round(4)
        out.to_csv(STANDINGS_CSV, index=False)

    # ---- per-team round-reach table --------------------------------------
    reach = table[["team", "p_r32", "p_r16", "p_qf", "p_semi", "p_final", "p_win"]].copy()
    reach = reach.rename(columns={"p_semi": "p_sf"})
    reach = reach.sort_values("p_win", ascending=False)
    for c in ("p_r32", "p_r16", "p_qf", "p_sf", "p_final", "p_win"):
        reach[c] = reach[c].round(4)
    if write:
        reach.to_csv(REACH_CSV, index=False)

    # ---- qualifiers list (32) --------------------------------------------
    qualifiers = []
    for g in diag["letters"]:
        qualifiers.append({"team": winners[g], "group": g, "as": "winner",
                           "p": round(float(gdf.loc[(gdf["group"] == g) &
                                       (gdf["team"] == winners[g]), "p_1st"].iloc[0]), 4)})
        qualifiers.append({"team": runners[g], "group": g, "as": "runner_up",
                           "p": round(float(gdf.loc[(gdf["group"] == g) &
                                       (gdf["team"] == runners[g]), "p_2nd"].iloc[0]), 4)})
    for t in best_thirds:
        qualifiers.append({"team": t, "group": third_group[t], "as": "best_third",
                           "p": round(float(gdf.loc[gdf["team"] == t, "p_best_third"].iloc[0]), 4)})

    # ---- knockout rounds (machine-readable, with display labels) ---------
    round_order = [("r32", "Round of 32"), ("r16", "Round of 16"),
                   ("qf", "Quarter-finals"), ("sf", "Semi-finals"),
                   ("final", "Final")]
    knockout = []
    for key_, label in round_order:
        knockout.append({"round": key_, "label": label,
                         "matchups": tree["rounds"][key_]})

    champion = tree["champion"]
    final_match = tree["rounds"]["final"][0]
    sf = tree["rounds"]["sf"]

    live = diag.get("live")
    live_block = None
    if live is not None and getattr(live, "any_played", lambda: False)():
        live_block = {
            "conditioned": True,
            "played_matches": int(live.n_played_total),
            "remaining_group_matches": int(live.n_remaining_total),
            "last_played_date": live.last_played_date,
            "qualified": sorted([t for t, s in status.items() if s == "qualified"]),
            "eliminated": sorted([t for t, s in status.items() if s == "eliminated"]),
        }
    as_of = (live.as_of if live is not None else None) or config.WC_ASOF[config.LIVE_YEAR]

    payload = {
        "generated_for": "WC2026",
        "as_of": as_of,
        "n_sims": int(diag["n_sims"]),
        "config": {"host_gamma_frac": HOST_GAMMA_FRAC,
                   "favorite_shrink_alpha": FAVORITE_SHRINK_ALPHA},
        "live": live_block,
        "method": ("Single most-likely bracket conditioned on played group "
                   "results: already-played matches are locked, remaining group "
                   "fixtures + knockouts are Monte-Carlo simulated; groups seeded "
                   "by modal P(1st)/P(2nd) and the 8 highest P(best-third) teams, "
                   "slotted into the official FIFA bracket; each knockout tie "
                   "advances the team with the higher conditional win probability "
                   "(host venue + shootout skill honored)."),
        "groups": gdf.to_dict(orient="records"),
        "qualifiers": qualifiers,
        "knockout": knockout,
        "predicted_semifinalists": sorted({m["favorite"] for m in tree["rounds"]["qf"]}),
        "predicted_finalists": [final_match["team_a"], final_match["team_b"]],
        "predicted_final": {
            "team_a": final_match["team_a"], "team_b": final_match["team_b"],
            "favorite": final_match["favorite"],
            "p_favorite": final_match["p_favorite"],
        },
        "predicted_champion": champion,
        "champion_p_win": round(float(p_win.loc[champion, "p_win"]), 4),
        "round_reach": reach.to_dict(orient="records"),
    }
    if write:
        BRACKET_JSON.write_text(json.dumps(payload, indent=2, default=float),
                                encoding="utf-8")
        print(f"[bracket] champion={champion} | final={final_match['team_a']} vs "
              f"{final_match['team_b']} (fav {final_match['favorite']} "
              f"{final_match['p_favorite']:.1%}) | SFs={payload['predicted_semifinalists']}")
        print(f"[bracket] wrote {BRACKET_JSON}, {STANDINGS_CSV}, {REACH_CSV}")
    return payload


def run(n_sims: int = config.N_SIMS_FINAL) -> dict:
    """Convenience entrypoint: load the live model, run the diag sim, predict.

    Conditions on played WC2026 matches via the dynamic live cutoff."""
    from ..features import build_team_features
    from ..features.build_team_features import tournament_fixture
    from . import train
    from .live_state import build_live_state
    from .simulate import shootout_rates_from_features

    as_of = config.live_as_of()
    model = train.load_model(as_of)
    structure = read_json(config.INTERIM / "wc2026_structure.json")
    if structure:
        groups, hosts = structure["groups"], tuple(structure["hosts"])
    else:
        fx = tournament_fixture(2026)
        groups, hosts = fx["groups"], tuple(fx["_meta"]["hosts"])
    try:
        shoot = shootout_rates_from_features(build_team_features.load(as_of))
    except FileNotFoundError:
        shoot = None
    live = build_live_state(groups, as_of=as_of)
    table, diag = simulate_wc48(model, groups, hosts, n_sims=n_sims,
                                seed=config.RANDOM_SEED, shootout_rates=shoot,
                                return_diag=True, live=live)
    return predict(table, diag)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sims", type=int, default=config.N_SIMS_FINAL)
    args = ap.parse_args()
    run(n_sims=args.n_sims)
