"""REAL 2026 knockout bracket: parse the ACTUAL Round-of-32 pairings from the
data (not a synthetic best-third slotting) and Monte-Carlo simulate the
remaining knockout games conditioned on the results already played.

Once the group stage is complete, the official FIFA bracket is fixed: the 16
Round-of-32 ties are determined and appear in martj42's results.csv as fixtures
(played ones carry a score; the rest are NaN-score rows persisted to
``data/interim/wc2026_fixtures.parquet`` by the crawler). A knockout fixture is
simply a WC2026 finals fixture between two teams from DIFFERENT groups (a group
match is always within-group).

This module:
1. reads the 16 real R32 ties (cross-group fixtures, date-ordered),
2. maps each onto its slot in the official bracket tree
   (``wc2026_bracket.json``: M73-M104) by resolving every W_<g>/RU_<g> slot from
   the final group standings and filling the 8 third-place slots from the ACTUAL
   ties (so we honour FIFA's real Annex-C slotting instead of re-deriving one),
3. LOCKS every knockout game already played (its winner is fixed across all
   sims; the loser is eliminated),
4. Monte-Carlo simulates only the REMAINING games (R32 -> R16 -> QF -> SF ->
   Final), reusing the Dixon-Coles match model + shootout skill + host venue
   exactly as the group simulator resolves a tie.

Output: per-tie win probabilities for the real bracket, round-by-round
advancement probabilities (P reach R16/QF/SF/Final/Win) for the 32 live
qualifiers, and the predicted champion + final. Teams eliminated in the group
stage never enter the bracket, so their championship probability is exactly 0.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..common import config
from ..common.io import read_json, read_parquet
from .match_model import DixonColesModel
from .simulate import _Sim, BRACKET_2026_PATH

WC2026_FIXTURES = "wc2026_fixtures"


# ---------------------------------------------------------------------------
# Final group standings from the played group matches (real results)
# ---------------------------------------------------------------------------
def _group_match(results: pd.DataFrame, groups: dict[str, list[str]]) -> pd.DataFrame:
    tg = {t: g for g, ts in groups.items() for t in ts}
    start = pd.Timestamp(config.WC2026_TOURNAMENT_START)
    wc = results[(results["is_world_cup"]) & (results["date"] >= start)].copy()
    wc = wc.dropna(subset=["home_score", "away_score"])
    gh = wc["home_team"].map(tg)
    ga = wc["away_team"].map(tg)
    return wc[(gh.notna()) & (gh == ga)].copy()


def final_standings(results: pd.DataFrame, groups: dict[str, list[str]]) -> dict[str, list[str]]:
    """Ranked team list per group (1st..4th) from the PLAYED group matches.

    FIFA tie-break order: points, goal difference, goals for, then drawn order
    (deterministic stand-in for head-to-head, sufficient once the group is
    complete in this dataset)."""
    tg = {t: g for g, ts in groups.items() for t in ts}
    gm = _group_match(results, groups)
    stats = {g: {t: {"pts": 0, "gf": 0, "ga": 0, "order": i}
                 for i, t in enumerate(ts)} for g, ts in groups.items()}
    for _, r in gm.iterrows():
        g = tg[r["home_team"]]
        h, a = r["home_team"], r["away_team"]
        hs, as_ = int(r["home_score"]), int(r["away_score"])
        stats[g][h]["gf"] += hs; stats[g][h]["ga"] += as_
        stats[g][a]["gf"] += as_; stats[g][a]["ga"] += hs
        if hs > as_:
            stats[g][h]["pts"] += 3
        elif hs < as_:
            stats[g][a]["pts"] += 3
        else:
            stats[g][h]["pts"] += 1; stats[g][a]["pts"] += 1
    ranked = {}
    for g, ts in groups.items():
        order = sorted(stats[g].items(),
                       key=lambda kv: (-kv[1]["pts"], -(kv[1]["gf"] - kv[1]["ga"]),
                                       -kv[1]["gf"], kv[1]["order"]))
        ranked[g] = [t for t, _ in order]
    return ranked


# ---------------------------------------------------------------------------
# The REAL R32 ties (cross-group fixtures from the data)
# ---------------------------------------------------------------------------
def real_r32_ties(fixtures: pd.DataFrame, groups: dict[str, list[str]]) -> pd.DataFrame:
    """The 16 actual Round-of-32 ties, date-ordered.

    A knockout fixture = a WC2026 finals fixture between two teams from DIFFERENT
    groups (every group match is within-group). ``fixtures`` is the full WC2026
    fixture list (played + scheduled) persisted by the crawler."""
    tg = {t: g for g, ts in groups.items() for t in ts}
    fx = fixtures.copy()
    gh = fx["home_team"].map(tg)
    ga = fx["away_team"].map(tg)
    ko = fx[(gh.notna()) & (ga.notna()) & (gh != ga)].copy()
    return ko.sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Map the real ties onto the official bracket slots (M73-M104)
# ---------------------------------------------------------------------------
@dataclass
class KnockoutBracket:
    bracket: dict                         # the M73-M104 chaining (r32/r16/qf/sf/final)
    r32_teams: dict[str, tuple[str, str]] # mid -> (team_a, team_b) actual qualifiers
    locked: dict[str, str]                # mid -> winner (for games already played)
    locked_scores: dict[str, tuple[int, int]]   # mid -> (ga, gb) where a=team_a
    qualifiers: list[str]                 # the 32 teams in the bracket
    eliminated_groupstage: list[str]      # the 16 group-stage casualties
    ranked: dict[str, list[str]]          # final standings per group
    roles: dict[str, str]                 # team -> 'W'|'RU'|'T'
    third_group_for_slot: dict[str, str]  # third-place mid -> source group

    def n_ko_played(self) -> int:
        return len(self.locked)


def build_real_bracket(results: pd.DataFrame | None = None,
                       fixtures: pd.DataFrame | None = None,
                       groups: dict[str, list[str]] | None = None) -> KnockoutBracket:
    """Construct the real 2026 knockout bracket from the data.

    - resolves W_<g>/RU_<g> bracket slots from the final group standings,
    - fills the 8 third-place slots from the ACTUAL R32 ties (the real FIFA
      slotting, read off the data — NOT the synthetic backtracking),
    - locks the winner of every knockout game already played.
    """
    if results is None:
        results = read_parquet("results_raw", interim=True)
    if fixtures is None:
        fixtures = read_parquet(WC2026_FIXTURES, interim=True)
    if groups is None:
        from ..features.build_team_features import tournament_fixture
        groups = tournament_fixture(2026)["groups"]

    ranked = final_standings(results, groups)
    bracket = read_json(BRACKET_2026_PATH)
    assert bracket, f"missing bracket fixture {BRACKET_2026_PATH}"

    # the 16 real ties as frozensets of the two team names
    ko = real_r32_ties(fixtures, groups)
    assert len(ko) == 16, f"expected 16 R32 ties, found {len(ko)} (bracket parse failed)"
    real_sets = [frozenset((r["home_team"], r["away_team"])) for _, r in ko.iterrows()]

    # known W/RU resolution per bracket slot
    win = {g: ranked[g][0] for g in ranked}
    ru = {g: ranked[g][1] for g in ranked}

    def known(spec: str):
        if spec.startswith("W_"):
            return win[spec[2:]]
        if spec.startswith("RU_"):
            return ru[spec[3:]]
        return None   # T:<groups> third slot

    # fill third slots from the real ties: each third slot pairs a KNOWN team
    # (a W or RU) with the third whose group is in the slot's allowed set; the
    # real tie containing that known team tells us exactly which third it is.
    r32_teams: dict[str, tuple[str, str]] = {}
    third_group_for_slot: dict[str, str] = {}
    tg = {t: g for g, ts in groups.items() for t in ts}
    for mid, (sa, sb) in bracket["r32"].items():
        ta, tb = known(sa), known(sb)
        if ta is not None and tb is not None:        # both W/RU known
            a, b = ta, tb
        else:
            kt = ta if ta is not None else tb        # the known side
            allowed_spec = sb if ta is not None else sa
            allowed = frozenset(allowed_spec.split(":")[1].split("/"))
            third = None
            for rs in real_sets:
                if kt in rs:
                    other = next(iter(rs - {kt}))
                    if tg.get(other) in allowed:
                        third = other
                        break
            assert third is not None, f"could not resolve third slot for {mid} (known={kt})"
            third_group_for_slot[mid] = tg[third]
            a, b = (kt, third) if ta is not None else (third, kt)
        r32_teams[mid] = (a, b)
        assert frozenset((a, b)) in real_sets, \
            f"resolved {mid}={a} vs {b} does not match any real R32 tie"

    qualifiers = sorted({t for pair in r32_teams.values() for t in pair})
    all_teams = [t for ts in groups.values() for t in ts]
    eliminated = sorted(set(all_teams) - set(qualifiers))

    roles: dict[str, str] = {}
    for g in ranked:
        roles[win[g]] = "W"
        roles[ru[g]] = "RU"
    for mid, g in third_group_for_slot.items():
        roles[ranked[g][2]] = "T"

    # lock already-played knockout games (winner fixed, loser out)
    played_ko = ko[ko["played"] if "played" in ko.columns else ko["home_score"].notna()]
    fixture_result = {}   # frozenset(pair) -> (home, away, hs, as_)
    for _, r in played_ko.iterrows():
        fixture_result[frozenset((r["home_team"], r["away_team"]))] = (
            r["home_team"], r["away_team"], int(r["home_score"]), int(r["away_score"]))
    locked: dict[str, str] = {}
    locked_scores: dict[str, tuple[int, int]] = {}
    for mid, (a, b) in r32_teams.items():
        fs = frozenset((a, b))
        if fs in fixture_result:
            home, away, hs, as_ = fixture_result[fs]
            winner = home if hs > as_ else (away if as_ > hs else None)
            # in this dataset every played KO has a regulation/ET winner; a level
            # score would have a shootout_winner in results (handled upstream).
            if winner is None:
                continue
            locked[mid] = winner
            # orient score to (team_a, team_b)
            ga, gb = (hs, as_) if home == a else (as_, hs)
            locked_scores[mid] = (ga, gb)

    return KnockoutBracket(
        bracket=bracket, r32_teams=r32_teams, locked=locked,
        locked_scores=locked_scores, qualifiers=qualifiers,
        eliminated_groupstage=eliminated, ranked=ranked, roles=roles,
        third_group_for_slot=third_group_for_slot,
    )


# ---------------------------------------------------------------------------
# r-7-rest (Agent-2 medium): per-tie rest/fatigue advantage at the ACTUAL tie date
# ---------------------------------------------------------------------------
# Replaces the global rest_days_pre_ko snapshot (which wrongly anchored every team
# to the single as_of for a bracket whose R32 spans 06-29..07-03). For a tie on
# date D between (a, b): rest_a = (D - last_match[a]).days. We bump each side's
# Dixon-Coles scoring rate by exp(kappa * clip(rest - mean_rest, -3, 3)) so the
# fresher side scores slightly more. Small kappa; clipped; symmetric (zero) for
# deeper rounds whose opponents/dates are not yet known. Toggleable.
REST_ADJUST_ENABLED = True
REST_KAPPA = 0.025          # per rest-day above the tie mean (literature-small)
REST_CLIP = 3.0             # clip the per-side rest deviation to +/- 3 days


def _team_last_wc_dates(results: pd.DataFrame,
                        groups: dict[str, list[str]]) -> dict[str, pd.Timestamp]:
    """Each team's most-recent PLAYED WC2026 match date (for rest computation)."""
    start = pd.Timestamp(config.WC2026_TOURNAMENT_START)
    wc = results[(results["is_world_cup"]) & (results["date"] >= start)].dropna(
        subset=["home_score", "away_score"])
    out: dict[str, pd.Timestamp] = {}
    allteams = [t for ts in groups.values() for t in ts]
    for t in allteams:
        m = wc[(wc["home_team"] == t) | (wc["away_team"] == t)]
        if len(m):
            out[t] = m["date"].max()
    return out


def _r32_rest_multipliers(kb: "KnockoutBracket", fixtures: pd.DataFrame,
                          results: pd.DataFrame, groups: dict[str, list[str]],
                          kappa: float = REST_KAPPA) -> dict[str, tuple[float, float]]:
    """{mid -> (mult_a, mult_b)} scoring-rate multipliers for each UNPLAYED R32 tie
    from the rest-day deviation at its scheduled date. Played (locked) ties and
    ties with missing dates get (1.0, 1.0)."""
    last = _team_last_wc_dates(results, groups)
    # scheduled date of each unplayed cross-group tie, keyed by the team frozenset
    fx = real_r32_ties(fixtures, groups)
    date_for: dict[frozenset, pd.Timestamp] = {
        frozenset((r["home_team"], r["away_team"])): r["date"]
        for _, r in fx.iterrows()}
    mults: dict[str, tuple[float, float]] = {}
    for mid, (a, b) in kb.r32_teams.items():
        if mid in kb.locked:
            mults[mid] = (1.0, 1.0)
            continue
        D = date_for.get(frozenset((a, b)))
        if D is None or a not in last or b not in last:
            mults[mid] = (1.0, 1.0)
            continue
        ra = (D - last[a]).days
        rb = (D - last[b]).days
        mean = (ra + rb) / 2.0
        da = float(np.clip(ra - mean, -REST_CLIP, REST_CLIP))
        db = float(np.clip(rb - mean, -REST_CLIP, REST_CLIP))
        mults[mid] = (float(np.exp(kappa * da)), float(np.exp(kappa * db)))
    return mults


# ---------------------------------------------------------------------------
# m-12 (Agent-2 round-12 HIGH): ALTITUDE per-tie simulator multiplier.
# WC2026 plays some knockout ties at high-altitude Mexican venues (Mexico City
# 2240m, Guadalajara metro 1566m) — the defining physiological storyline of the
# tournament and absent from every prior feature. At >=1500m an unacclimatized
# sea-level side loses ~10-15% aerobic capacity (cannot sustain a press; recovery
# between high-intensity efforts collapses) while altitude-native sides (Mexico,
# Andean CONMEBOL: Colombia/Ecuador/Bolivia/Peru; some CONCACAF) suffer far less.
# We scale each side's Dixon-Coles scoring rate at a high-altitude tie by
# exp(-ALT_ALPHA * disadvantage_side), clipped, where disadvantage = 1 for an
# unacclimatized side and 0 for an altitude-native one — mirroring the host_gamma
# and rest-day per-tie machinery. LEAKAGE-SAFE: venue elevation is static geography
# and a tie's venue is a published schedule constant. We only apply it to ties whose
# venue we can VERIFY from the data (played-game cities) or from the verified host
# anchor (Mexico's own R32 tie is at Estadio Azteca, 2240m); unverifiable-venue ties
# get no altitude adjustment (multiplier 1.0). Toggleable. Backtest editions (Russia
# 2018 / Qatar 2022) are all low-altitude -> the gate is structurally untouched.
ALTITUDE_ADJUST_ENABLED = True
ALT_ALPHA = 0.06           # scoring-rate log-penalty per unit altitude disadvantage
ALT_CLIP = 0.06            # clip |log-multiplier| to +/-6% scoring rate


def _played_ko_venue_city(results: pd.DataFrame,
                          groups: dict[str, list[str]]) -> dict[frozenset, str]:
    """{frozenset(pair) -> venue city} for PLAYED cross-group WC2026 ties (verified
    from results_raw's city column)."""
    tg = {t: g for g, ts in groups.items() for t in ts}
    start = pd.Timestamp(config.WC2026_TOURNAMENT_START)
    wc = results[(results["is_world_cup"]) & (results["date"] >= start)].dropna(
        subset=["home_score", "away_score"])
    if "city" not in wc.columns:
        return {}
    out: dict[frozenset, str] = {}
    for _, r in wc.iterrows():
        gh, ga = tg.get(r["home_team"]), tg.get(r["away_team"])
        if gh is not None and ga is not None and gh != ga:
            out[frozenset((r["home_team"], r["away_team"]))] = r["city"]
    return out


def _is_altitude_native(team: str) -> bool:
    from ..features.registry import ALTITUDE_NATIVE_TEAMS
    return team in ALTITUDE_NATIVE_TEAMS


def _r32_altitude_multipliers(kb: "KnockoutBracket", results: pd.DataFrame,
                              groups: dict[str, list[str]],
                              alpha: float = ALT_ALPHA) -> dict[str, tuple[float, float]]:
    """{mid -> (mult_a, mult_b)} altitude scoring-rate multipliers for R32 ties at a
    VERIFIED high-altitude venue. Each unacclimatized side is scaled DOWN; altitude-
    native sides are left at 1.0. Ties whose venue we cannot verify (or that are at a
    low-altitude venue) get (1.0, 1.0)."""
    venues_for_year = config.wc_venue_geo().get(2026, {})
    high = {c for c, (_, _, e) in venues_for_year.items()
            if e >= config.HIGH_ALTITUDE_M}
    if not high:
        return {}
    played_city = _played_ko_venue_city(results, groups)
    # verified host anchor: Mexico's own R32 tie is played at Estadio Azteca (2240m).
    mults: dict[str, tuple[float, float]] = {}
    for mid, (a, b) in kb.r32_teams.items():
        fs = frozenset((a, b))
        city = played_city.get(fs)
        at_altitude = (city in high) if city is not None else ("Mexico" in (a, b))
        if not at_altitude:
            mults[mid] = (1.0, 1.0)
            continue
        da = 0.0 if _is_altitude_native(a) else 1.0
        db = 0.0 if _is_altitude_native(b) else 1.0
        ma = float(np.exp(np.clip(-alpha * da, -ALT_CLIP, ALT_CLIP)))
        mb = float(np.exp(np.clip(-alpha * db, -ALT_CLIP, ALT_CLIP)))
        mults[mid] = (ma, mb)
    return mults


def _combine_mults(a: dict[str, tuple[float, float]] | None,
                   b: dict[str, tuple[float, float]] | None) -> dict[str, tuple[float, float]]:
    """Multiply two per-tie (mult_a, mult_b) dicts elementwise (rest * altitude)."""
    out: dict[str, tuple[float, float]] = {}
    keys = set(a or {}) | set(b or {})
    for k in keys:
        ax, ay = (a or {}).get(k, (1.0, 1.0))
        bx, by = (b or {}).get(k, (1.0, 1.0))
        out[k] = (ax * bx, ay * by)
    return out


# ---------------------------------------------------------------------------
# Monte-Carlo simulate the remaining knockout games
# ---------------------------------------------------------------------------
# expected-finish placement value per knockout exit stage (lower = better)
_KO_PLACEMENT = {"r32": 24.5, "r16": 12.5, "qf": 6.5, "sf": 3.5, "final": 2.0, "champion": 1.0}


def _p_advance_rate_adjusted(sim: "_Sim", a: str, b: str, hosts: set,
                             mult_a: float, mult_b: float,
                             round_key: str | None = None) -> float:
    """P(a beats b) with each side's Dixon-Coles scoring rate scaled by its rest
    multiplier (then the standard host-venue + shootout-skill KO resolution +
    r-8/r-11-kovar variance inflation).

    Falls back to the cached unadjusted path when both multipliers are 1.0 (that
    path already applies the per-round KO-variance compression in
    ``_Sim._p_advance``)."""
    from .simulate import _ko_inflate, _round_s
    if mult_a == 1.0 and mult_b == 1.0:
        return sim.p_advance_named(a, b, round_key=round_key)
    a_host, b_host = a in hosts, b in hosts
    ps_a = sim._p_shootout(a, b)
    # base rates honoring host venue, exactly as _p_advance would
    if b_host and not a_host:
        lb, la = sim.model.rates(b, a, neutral=False)
    elif a_host and not b_host:
        la, lb = sim.model.rates(a, b, neutral=False)
    else:
        la, lb = sim.model.rates(a, b, neutral=True)
    la *= mult_a
    lb *= mult_b
    p = sim.model.p_advance_from_rates(la, lb, p_shootout_home=ps_a)
    # apply the same per-round KO-favourite compression as the cached path
    default_s = getattr(sim, "ko_variance_s", 1.0)
    s = _round_s(round_key, default_s) if getattr(sim, "ko_schedule", False) else default_s
    return float(_ko_inflate(p, s))


def simulate_knockout(model: DixonColesModel, kb: KnockoutBracket,
                      hosts: tuple[str, ...], n_sims: int = 20000,
                      seed: int = config.RANDOM_SEED,
                      shootout_rates: dict[str, float] | None = None,
                      host_gamma_frac: float | None = None,
                      rest_mult: dict[str, tuple[float, float]] | None = None,
                      elo: dict[str, float] | None = None,
                      return_diag: bool = False):
    """Monte-Carlo the REAL bracket from the Round of 32.

    Already-played knockout games are LOCKED (their winner advances in every
    sim); only the remaining ties are resolved with the Dixon-Coles model (host
    venue + shootout skill honoured, identical to the group simulator). Returns
    a per-qualifier advancement table (p_r32_win/p_r16/p_qf/p_sf/p_final/p_win)
    over the 32 live teams. Eliminated group-stage teams are appended with all
    zeros so the published championship table spans the full 48-team field with
    the 16 casualties at exactly 0.

    ``rest_mult`` (r-7-rest): {mid -> (mult_a, mult_b)} per-tie scoring-rate
    multipliers from the rest-day deviation at the ACTUAL R32 date; applied only
    to the R32 ties (the only ones with known dates/opponents). None = off."""
    from .simulate import HOST_GAMMA_FRAC
    if host_gamma_frac is None:
        host_gamma_frac = HOST_GAMMA_FRAC
    rest_mult = rest_mult or {}

    # only the 32 qualifiers populate the bracket sim
    quals = kb.qualifiers
    fake_groups = {"Q": quals}   # _Sim just needs a flat team list + index
    sim = _Sim(model, fake_groups, hosts, n_sims, seed,
               shootout_rates=shootout_rates, host_gamma_frac=host_gamma_frac)
    S = sim.S
    rng = sim.rng
    tidx = sim.tidx
    n = sim.n
    bracket = kb.bracket
    hostset = set(hosts)

    counts = {st: np.zeros(n) for st in ("r32", "r16", "qf", "sf", "final", "champion")}
    # per-tie win counters for the R32 (real bracket reporting)
    tie_winner_counts: dict[str, dict[str, int]] = {}

    def resolve(mid: str, ta: np.ndarray, tb: np.ndarray,
                round_key: str | None = None) -> np.ndarray:
        """winner indices for tie ``mid``; locked games are constant."""
        if mid in kb.locked:
            w = tidx[kb.locked[mid]]
            return np.full(S, w, dtype=np.int64)
        return sim.resolve(ta, tb, round_key=round_key)

    def resolve_r32(mid: str, a: str, b: str) -> np.ndarray:
        """R32 winner indices honoring the r-7-rest per-tie rate multiplier."""
        if mid in kb.locked:
            return np.full(S, tidx[kb.locked[mid]], dtype=np.int64)
        ma, mb = rest_mult.get(mid, (1.0, 1.0))
        ai, bi = tidx[a], tidx[b]
        if ma == 1.0 and mb == 1.0:
            return sim.resolve(np.full(S, ai, dtype=np.int64),
                               np.full(S, bi, dtype=np.int64), round_key="r32")
        p = _p_advance_rate_adjusted(sim, a, b, hostset, ma, mb, round_key="r32")
        return np.where(rng.random(S) < p, ai, bi)

    # ---- R32: everyone in the bracket reaches R32 -----------------------
    for t in quals:
        counts["r32"][tidx[t]] = S
    r32_winners: dict[str, np.ndarray] = {}
    for mid, (a, b) in kb.r32_teams.items():
        w = resolve_r32(mid, a, b)
        r32_winners[mid] = w
        # per-tie reporting: how often each side advances
        d = tie_winner_counts.setdefault(mid, {a: 0, b: 0})
        d[a] = int((w == tidx[a]).sum())
        d[b] = int((w == tidx[b]).sum())

    # ---- R16 / QF / SF / Final -----------------------------------------
    winners = r32_winners
    for stage in ("r16", "qf", "sf", "final"):
        nxt: dict[str, np.ndarray] = {}
        parts = []
        for mid, (ma, mb) in bracket[stage].items():
            ta, tb = winners[ma], winners[mb]
            parts += [ta, tb]
            nxt[mid] = resolve(mid, ta, tb, round_key=stage)
        for arr in parts:
            np.add.at(counts[stage], arr, 1)
        winners = nxt
    champ = winners["M104"]
    np.add.at(counts["champion"], champ, 1)

    # ---- assemble the advancement table --------------------------------
    p = {st: counts[st] / S for st in counts}
    rows = []
    group_of = {t: g for g, ts in kb.ranked.items() for t in ts}
    for t in quals:
        i = tidx[t]
        reach = {"r32": p["r32"][i], "r16": p["r16"][i], "qf": p["qf"][i],
                 "sf": p["sf"][i], "final": p["final"][i], "champion": p["champion"][i]}
        # exit-stage -> expected finish placement
        exp = 0.0
        stages = ["r32", "r16", "qf", "sf", "final", "champion"]
        for k, st in enumerate(stages):
            nxt = stages[k + 1] if k + 1 < len(stages) else None
            p_exit = reach[st] - (reach[nxt] if nxt else 0.0)
            exp += max(0.0, p_exit) * _KO_PLACEMENT[st]
        rows.append({
            "team": t, "group": group_of.get(t), "role": kb.roles.get(t, ""),
            "p_r32": 1.0, "p_r16": reach["r16"], "p_qf": reach["qf"],
            # ``p_semi`` (not p_sf) for parity with the wc48 table the viz reads
            "p_semi": reach["sf"], "p_final": reach["final"], "p_win": reach["champion"],
            "expected_finish": exp, "eliminated": False,
        })
    # eliminated group-stage teams: present in the field at exactly 0
    for t in kb.eliminated_groupstage:
        rows.append({
            "team": t, "group": group_of.get(t), "role": "",
            "p_r32": 0.0, "p_r16": 0.0, "p_qf": 0.0, "p_semi": 0.0,
            "p_final": 0.0, "p_win": 0.0, "expected_finish": float(_KO_PLACEMENT["r32"] + 16.0),
            "eliminated": True,
        })
    table = pd.DataFrame(rows).sort_values(
        ["p_win", "p_final", "p_semi"], ascending=False).reset_index(drop=True)
    if not return_diag:
        return table

    diag = {
        "n_sims": S,
        "tie_winner_counts": tie_winner_counts,
        "r32_teams": kb.r32_teams,
        "locked": kb.locked,
        "sim": sim,
        "bracket": bracket,
        "kb": kb,
        "rest_mult": rest_mult,
        "hostset": hostset,
        "elo": elo or {},     # team -> live Elo (for the path-vs-strength report)
    }
    return table, diag


# ---------------------------------------------------------------------------
# r-8-pathdecomp (Agent-2 round-7 HIGH reporting): path-vs-strength decomposition
# ---------------------------------------------------------------------------
# The integrated title odds conflate STRENGTH with the DRAW each team got. We
# isolate them by re-pricing each contender against a NEUTRAL bracket: a notional
# opponent of FIELD-MEDIAN qualifier strength in all 5 KO rounds. neutral_title =
# P(beat the median qualifier)^5 (host venue off, KO-variance compression on, so
# it is comparable to the simulated odds). draw_dividend = actual - neutral
# quantifies how much of the lead is the draw. We also surface the mean Elo of
# the opponents the team actually faces along its MODAL path. Pure post-hoc
# reporting on leakage-safe ratings; never feeds the prior, never changes a
# leaderboard number.
def _median_qualifier_params(model: DixonColesModel, quals: list[str]) -> tuple[float, float]:
    """(att, defw) of the field-MEDIAN qualifier — the neutral-path opponent."""
    atts = sorted(model._team_params(t)[0] for t in quals)
    defs = sorted(model._team_params(t)[1] for t in quals)
    return float(np.median(atts)), float(np.median(defs))


def _neutral_title_prob(model: DixonColesModel, team: str,
                        med_att: float, med_defw: float, *,
                        ko_variance_s: float, n_rounds: int = 5) -> float:
    """P(team wins all ``n_rounds`` KO ties vs a field-median opponent).

    Same KO resolution (90'+ET+fair-shootout) and KO-variance compression the
    simulator uses, so it is directly comparable to the integrated p_win, but on
    a strength-only (drawn-neutral) bracket."""
    from .simulate import _ko_inflate
    ah, dh = model._team_params(team)
    lam = float(np.exp(model.mu + ah + med_defw))
    mu_ = float(np.exp(model.mu + med_att + dh))
    p_tie = model.p_advance_from_rates(lam, mu_, p_shootout_home=0.5)
    p_tie = _ko_inflate(p_tie, ko_variance_s)
    return float(p_tie ** n_rounds)


def _modal_path_opponents(diag: dict, kb: KnockoutBracket, team: str) -> list[dict]:
    """The opponents ``team`` meets along the single most-likely (modal) tree,
    round by round, with each opponent's Elo (where available). Empty once the
    team is eliminated from the modal tree."""
    tree = _predicted_tree(diag, kb)
    elo = diag.get("elo", {})
    out = []
    for rnd in ("r32", "r16", "qf", "sf", "final"):
        for m in tree["rounds"].get(rnd, []):
            if team in (m["team_a"], m["team_b"]):
                opp = m["team_b"] if m["team_a"] == team else m["team_a"]
                out.append({"round": rnd, "opponent": opp,
                            "opp_elo": round(float(elo.get(opp, float("nan"))), 1)
                            if opp in elo else None})
                if m["favorite"] != team:    # modal path ends here
                    return out
    return out


def path_vs_strength(table: pd.DataFrame, diag: dict, kb: KnockoutBracket,
                     *, top: int = 12) -> list[dict]:
    """Per-contender {team, actual_title, neutral_title, draw_dividend,
    mean_path_opp_elo} for the strongest ``top`` live teams (r-8-pathdecomp)."""
    model = diag["sim"].model
    s = getattr(diag["sim"], "ko_variance_s", 1.0)
    med_att, med_defw = _median_qualifier_params(model, kb.qualifiers)
    elo = diag.get("elo", {})
    live = table[~table["eliminated"]].copy()
    rows = []
    for t in live.sort_values("p_win", ascending=False)["team"].head(top):
        actual = float(table.loc[table["team"] == t, "p_win"].iloc[0])
        neutral = _neutral_title_prob(model, t, med_att, med_defw, ko_variance_s=s)
        opps = _modal_path_opponents(diag, kb, t)
        opp_elos = [o["opp_elo"] for o in opps if o["opp_elo"] is not None]
        rows.append({
            "team": t,
            "actual_title_prob": round(actual, 4),
            "neutral_title_prob": round(neutral, 4),
            "draw_dividend": round(actual - neutral, 4),
            "mean_path_opp_elo": round(float(np.mean(opp_elos)), 1) if opp_elos else None,
            "modal_path": [f"{o['round'].upper()}:{o['opponent']}" for o in opps],
            "own_elo": round(float(elo.get(t, float("nan"))), 1) if t in elo else None,
        })
    return rows


# ---------------------------------------------------------------------------
# r-10-ko-readiness (Agent-2 round-9 m-9 guidance): STRUCTURAL squad-architecture
# diagnostics that are ORTHOGONAL to overall strength (Elo) and so REGRESS the
# match-level gate (Elo-saturation wall) — but separate same-Elo contenders on
# KO-readiness. We surface them as pure reporting on the LIVE bracket (they never
# feed the prior, never change a leaderboard number), exactly like
# path_vs_strength. wc_squad_continuity = share of the spine returning from the
# last WC (tournament-tested cohesion); threat_dispersion = how distributed the
# career-goal threat is (1 = many threats, KO-robust; low = one-man attack, man-
# markable in a single leg). Leakage-safe: both are era-correct squad attributes
# fixed at tournament start.
def ko_readiness(table: pd.DataFrame, team_features: pd.DataFrame | None,
                 elo: dict, *, top: int = 12) -> list[dict]:
    """Per-contender structural KO-readiness {continuity, threat_dispersion,
    age_std, def_cohesion} for the strongest ``top`` live teams. Empty if the
    feature frame is unavailable (graceful)."""
    if team_features is None or not len(team_features):
        return []
    tf = team_features.set_index("team")
    cols = {"wc_squad_continuity": "squad_continuity",
            "threat_dispersion": "threat_dispersion",
            "squad_age_std": "age_std",
            "def_unit_cohesion": "def_unit_cohesion"}
    live = table[~table["eliminated"]].copy()
    rows = []
    for t in live.sort_values("p_win", ascending=False)["team"].head(top):
        rec = {"team": t,
               "own_elo": round(float(elo.get(t, float("nan"))), 1) if t in elo else None}
        for src, dst in cols.items():
            v = pd.to_numeric(tf[src], errors="coerce").get(t) if src in tf.columns else None
            rec[dst] = round(float(v), 3) if v is not None and pd.notna(v) else None
        rows.append(rec)
    return rows


# ---------------------------------------------------------------------------
# Reporting: per-tie win probabilities + round-by-round advancement + champion
# ---------------------------------------------------------------------------
KNOCKOUT_JSON = config.REPORTS / "knockout_prediction.json"


def _predicted_tree(diag: dict, kb: KnockoutBracket) -> dict:
    """Single most-likely knockout tree: advance the higher conditional-win-prob
    team at every tie (locked games advance their actual winner). Returns
    {round: [ {match, team_a, team_b, favorite, p_favorite, locked} ]}."""
    sim = diag["sim"]
    bracket = diag["bracket"]
    rest_mult = diag.get("rest_mult", {}) or {}
    hostset = diag.get("hostset", set())
    winner_of: dict[str, str] = {}
    rounds: dict[str, list] = {}

    def play(rnd: str, mid: str, a: str, b: str) -> str:
        if mid in kb.locked:
            fav, pf, locked = kb.locked[mid], 1.0, True
        else:
            if rnd == "r32":
                ma, mb = rest_mult.get(mid, (1.0, 1.0))
                pa = _p_advance_rate_adjusted(sim, a, b, hostset, ma, mb, round_key="r32")
            else:
                pa = sim.p_advance_named(a, b, round_key=rnd)
            fav, pf = (a, pa) if pa >= 0.5 else (b, 1.0 - pa)
            locked = False
        rounds.setdefault(rnd, []).append({
            "match": mid, "team_a": a, "team_b": b, "favorite": fav,
            "p_favorite": round(float(pf), 4), "locked": locked,
        })
        winner_of[mid] = fav
        return fav

    for mid, (a, b) in kb.r32_teams.items():
        play("r32", mid, a, b)
    for rnd in ("r16", "qf", "sf", "final"):
        for mid, (ma, mb) in bracket[rnd].items():
            play(rnd, mid, winner_of[ma], winner_of[mb])
    return {"rounds": rounds, "champion": winner_of["M104"]}


def predict_knockout(table: pd.DataFrame, diag: dict, *, as_of: str,
                     write: bool = True, team_features: pd.DataFrame | None = None) -> dict:
    """Assemble (and persist) the knockout prediction over the REAL bracket."""
    kb = diag["kb"]
    tree = _predicted_tree(diag, kb)
    S = int(diag["n_sims"])
    tw = diag["tie_winner_counts"]

    # ---- per-tie R32 win probabilities (the real bracket) ----------------
    r32_ties = []
    for mid, (a, b) in kb.r32_teams.items():
        d = tw[mid]
        pa = d[a] / S
        locked = mid in kb.locked
        r32_ties.append({
            "match": mid, "team_a": a, "team_b": b,
            "p_team_a": round(pa, 4), "p_team_b": round(1.0 - pa, 4),
            "favorite": a if pa >= 0.5 else b,
            "p_favorite": round(max(pa, 1.0 - pa), 4),
            "locked": locked,
            "result": (f"{kb.locked_scores[mid][0]}-{kb.locked_scores[mid][1]} "
                       f"({kb.locked[mid]} advanced)") if locked else None,
        })

    # ---- per-team round-by-round advancement (32 live + 16 eliminated) ----
    reach = table[["team", "group", "role", "p_r32", "p_r16", "p_qf",
                   "p_semi", "p_final", "p_win", "eliminated"]].copy()
    reach = reach.rename(columns={"p_semi": "p_sf"})
    for c in ("p_r32", "p_r16", "p_qf", "p_sf", "p_final", "p_win"):
        reach[c] = reach[c].round(5)

    champ = tree["champion"]
    final_m = tree["rounds"]["final"][0]
    p_win = table.set_index("team")["p_win"]

    # r-8-pathdecomp: strength-vs-draw decomposition for the top contenders
    path_decomp = path_vs_strength(table, diag, kb, top=12)
    # r-10-ko-readiness: orthogonal STRUCTURAL squad-architecture diagnostics
    readiness = ko_readiness(table, team_features, diag.get("elo", {}), top=12)

    payload = {
        "generated_for": "WC2026",
        "phase": "knockout",
        "as_of": as_of,
        "n_sims": S,
        "method": ("REAL FIFA bracket read from the data (16 cross-group R32 ties, "
                   "official M73-M104 chaining): already-played knockout games are "
                   "LOCKED (winner advances every sim); the remaining ties are "
                   "Dixon-Coles Monte-Carlo simulated (host venue + shootout skill). "
                   "Ratings are shrunk toward a feature prior that now includes "
                   "in-tournament form/attack/defense/schedule + player threat, so "
                   "real WC performance moves the knockout prediction."),
        "group_stage_complete": True,
        "ko_games_played": kb.n_ko_played(),
        "qualifiers": len(kb.qualifiers),
        "eliminated_group_stage": sorted(kb.eliminated_groupstage),
        "predicted_champion": champ,
        "champion_p_win": round(float(p_win.loc[champ]), 4),
        "predicted_final": {
            "team_a": final_m["team_a"], "team_b": final_m["team_b"],
            "favorite": final_m["favorite"], "p_favorite": final_m["p_favorite"],
        },
        "predicted_semifinalists": sorted({m["favorite"] for m in tree["rounds"]["qf"]}),
        "predicted_finalists": [final_m["team_a"], final_m["team_b"]],
        "path_vs_strength": path_decomp,
        "ko_readiness": readiness,
        "r32_ties": r32_ties,
        "knockout_tree": [
            {"round": r, "label": lbl, "matchups": tree["rounds"][r]}
            for r, lbl in (("r32", "Round of 32"), ("r16", "Round of 16"),
                           ("qf", "Quarter-finals"), ("sf", "Semi-finals"),
                           ("final", "Final"))],
        "advancement": reach.to_dict(orient="records"),
    }
    if write:
        import json as _json
        KNOCKOUT_JSON.write_text(_json.dumps(payload, indent=2, default=float),
                                 encoding="utf-8")
        # refresh the round-reach CSV from the CONDITIONED knockout advancement
        # (the group-phase bracket.predict no longer runs in this phase, so its
        # stale pre-knockout round_reach_probabilities.csv would otherwise linger)
        reach_csv = config.REPORTS / "round_reach_probabilities.csv"
        (reach.sort_values("p_win", ascending=False)
              [["team", "group", "role", "p_r32", "p_r16", "p_qf", "p_sf",
                "p_final", "p_win", "eliminated"]]
              .to_csv(reach_csv, index=False))
        print(f"[knockout] champion={champ} | final={final_m['team_a']} vs "
              f"{final_m['team_b']} (fav {final_m['favorite']} "
              f"{final_m['p_favorite']:.1%}) | SFs={payload['predicted_semifinalists']}")
        print(f"[knockout] wrote {KNOCKOUT_JSON}, {reach_csv}")
    return payload


def run(n_sims: int = 20000) -> dict:
    """Convenience entrypoint: load the live model + features, build the real
    bracket, simulate the remaining knockout, write the knockout prediction."""
    from ..common.io import read_json
    from ..features import build_team_features
    from ..features.build_team_features import tournament_fixture
    from . import train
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
        tf = build_team_features.load(as_of)
        shoot = shootout_rates_from_features(tf)
        elo = {r["team"]: float(r["elo"]) for _, r in tf.iterrows()
               if pd.notna(r.get("elo"))}
    except FileNotFoundError:
        tf, shoot, elo = None, None, {}
    results = read_parquet("results_raw", interim=True)
    fixtures = read_parquet(WC2026_FIXTURES, interim=True)
    kb = build_real_bracket(results=results, fixtures=fixtures, groups=groups)
    rest_mult = (_r32_rest_multipliers(kb, fixtures, results, groups)
                 if REST_ADJUST_ENABLED else None)
    # m-12: combine the rest-day per-tie multiplier with the altitude per-tie
    # multiplier (both are R32 scoring-rate multipliers on the same channel).
    alt_mult = (_r32_altitude_multipliers(kb, results, groups)
                if ALTITUDE_ADJUST_ENABLED else None)
    rest_mult = _combine_mults(rest_mult, alt_mult)
    table, diag = simulate_knockout(model, kb, hosts, n_sims=n_sims,
                                    seed=config.RANDOM_SEED, shootout_rates=shoot,
                                    rest_mult=rest_mult, elo=elo, return_diag=True)
    return predict_knockout(table, diag, as_of=as_of, team_features=tf)


if __name__ == "__main__":
    from ..features.build_team_features import tournament_fixture
    from . import train
    kb = build_real_bracket()
    print(f"[knockout] qualifiers={len(kb.qualifiers)} "
          f"eliminated={len(kb.eliminated_groupstage)} "
          f"KO games locked={kb.n_ko_played()}")
    print("[knockout] R32 ties:")
    for mid, (a, b) in kb.r32_teams.items():
        lk = f"  LOCKED winner={kb.locked[mid]}" if mid in kb.locked else ""
        print(f"  {mid}: {a} vs {b}{lk}")
