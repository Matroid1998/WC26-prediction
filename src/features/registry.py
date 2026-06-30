"""Feature registry — THE single handoff surface between the two agents.

Every per-team feature is a registered :class:`FeatureSpec`. Agent 2's accepted
proposals become new builders registered here (one small function each), and a
feature can be toggled off without touching the rest of the pipeline.

Contract for a builder:
    fn(ctx: Context) -> pd.Series indexed by canonical team name (float/str).
    It may ONLY use data strictly before ``ctx.as_of`` (results/elo are already
    cut off; interim enrichment files are gated by ``min_valid_asof``).

Each numeric feature automatically gets a ``<name>_was_imputed`` flag column
(1.0 where the builder returned NaN and the value was imputed downstream).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from ..common import config
from ..common.io import read_json

# ---------------------------------------------------------------------------
# Confederations (static geography — time-invariant within the window)
# ---------------------------------------------------------------------------
CONFED = {}
for _c, _teams in {
    "UEFA": [
        "Spain", "France", "England", "Portugal", "Netherlands", "Belgium", "Germany",
        "Croatia", "Switzerland", "Austria", "Norway", "Scotland", "Czechia",
        "Bosnia-Herzegovina", "Turkey", "Sweden", "Russia", "Poland", "Denmark",
        "Iceland", "Serbia", "Wales", "Italy", "Ukraine", "Hungary", "Slovakia",
        "Slovenia", "Romania", "Greece", "North Macedonia", "Albania", "Finland",
        "Republic of Ireland", "Northern Ireland", "Montenegro", "Georgia", "Israel",
        "Bulgaria", "Belarus", "Kosovo", "Luxembourg", "Cyprus", "Estonia", "Latvia",
        "Lithuania", "Armenia", "Azerbaijan", "Kazakhstan", "Moldova", "Malta",
    ],
    "CONMEBOL": [
        "Brazil", "Argentina", "Uruguay", "Colombia", "Ecuador", "Paraguay",
        "Peru", "Chile", "Bolivia", "Venezuela",
    ],
    "CONCACAF": [
        "Mexico", "United States", "Canada", "Panama", "Haiti", "Curaçao",
        "Costa Rica", "Honduras", "Jamaica", "El Salvador", "Trinidad and Tobago",
        "Guatemala", "Cuba", "Suriname",
    ],
    "CAF": [
        "Morocco", "Senegal", "Tunisia", "Algeria", "Egypt", "Ivory Coast", "Ghana",
        "Cameroon", "Nigeria", "South Africa", "DR Congo", "Cape Verde", "Mali",
        "Burkina Faso", "Guinea", "Zambia", "Gabon", "Benin", "Uganda", "Kenya",
        "Angola", "Togo", "Libya", "Mozambique", "Madagascar", "Mauritania",
        "Niger", "Sierra Leone", "Congo", "Tanzania", "Zimbabwe", "Equatorial Guinea",
        "Gambia", "Guinea-Bissau", "Comoros", "Rwanda", "Sudan", "Ethiopia",
    ],
    "AFC": [
        "Japan", "South Korea", "Iran", "Saudi Arabia", "Australia", "Qatar", "Iraq",
        "Jordan", "Uzbekistan", "China", "United Arab Emirates", "Oman", "North Korea",
        "Bahrain", "Kuwait", "Syria", "Lebanon", "Palestine", "Thailand", "Vietnam",
        "Indonesia", "Malaysia", "India", "Kyrgyzstan", "Tajikistan", "Turkmenistan",
    ],
    "OFC": ["New Zealand", "Fiji", "New Caledonia", "Tahiti", "Solomon Islands"],
}.items():
    for _t in _teams:
        CONFED[_t] = _c


# ---------------------------------------------------------------------------
# Context handed to every builder
# ---------------------------------------------------------------------------
@dataclass
class Context:
    as_of: str
    teams: list[str]
    hosts: tuple[str, ...]
    results: pd.DataFrame        # 1998+ matches STRICTLY before as_of
    elo: pd.Series               # rating snapshot strictly before as_of
    offline: bool = False
    elo_matches: pd.DataFrame | None = None   # per-match pre/post Elo, cut at as_of

    def __post_init__(self) -> None:
        cutoff = pd.Timestamp(self.as_of)
        if len(self.results):
            assert self.results["date"].max() < cutoff, \
                f"leakage: Context.results contains matches on/after {self.as_of}"
        if self.elo_matches is not None and len(self.elo_matches):
            assert self.elo_matches["date"].max() < cutoff, \
                f"leakage: Context.elo_matches contains matches on/after {self.as_of}"

    def get_elo_matches(self) -> pd.DataFrame:
        """Per-match online Elo table (strictly pre-as_of); computed lazily."""
        if self.elo_matches is None:
            from . import elo_engine
            self.elo_matches = elo_engine.compute_elo(self.results)
        return self.elo_matches

    def team_long(self) -> pd.DataFrame:
        """Per-team match log (each match twice, once per side), date-sorted."""
        if not hasattr(self, "_team_long"):
            r = self.results
            home = pd.DataFrame({
                "date": r["date"], "team": r["home_team"], "gf": r["home_score"],
                "ga": r["away_score"], "is_competitive": r["is_competitive"],
            })
            away = pd.DataFrame({
                "date": r["date"], "team": r["away_team"], "gf": r["away_score"],
                "ga": r["home_score"], "is_competitive": r["is_competitive"],
            })
            long = pd.concat([home, away], ignore_index=True).sort_values("date")
            long["points"] = np.select(
                [long["gf"] > long["ga"], long["gf"] == long["ga"]], [3.0, 1.0], 0.0)
            self._team_long = long
        return self._team_long


@dataclass
class FeatureSpec:
    name: str
    builder: Callable[[Context], pd.Series]
    enabled: bool = True
    numeric: bool = True
    # If set, the feature's underlying source only describes reality from this
    # date on (e.g. current squad market value crawled in 2026). For snapshots
    # with as_of < min_valid_asof the feature is NaN + imputed (no leakage of
    # future information into backtests).
    min_valid_asof: str | None = None
    description: str = ""
    proposal_id: str | None = None   # Agent-2 proposal that introduced it


REGISTRY: dict[str, FeatureSpec] = {}


def register(spec: FeatureSpec) -> FeatureSpec:
    REGISTRY[spec.name] = spec
    return spec


def set_enabled(name: str, enabled: bool) -> None:
    REGISTRY[name].enabled = enabled


# ---------------------------------------------------------------------------
# Core builders (results/Elo-derived — available for every snapshot)
# ---------------------------------------------------------------------------
def _b_elo(ctx: Context) -> pd.Series:
    return pd.Series({t: ctx.elo.get(t, np.nan) for t in ctx.teams})


def _last_n(ctx: Context, col: str, n: int = 10, comp_only: bool = False) -> pd.Series:
    long = ctx.team_long()
    if comp_only:
        long = long[long["is_competitive"]]
    out = {}
    for t in ctx.teams:
        vals = long.loc[long["team"] == t, col].tail(n)
        out[t] = float(vals.mean()) if len(vals) else np.nan
    return pd.Series(out)


def _b_form_ppg_10(ctx: Context) -> pd.Series:
    return _last_n(ctx, "points", 10)


def _b_form_ppg_comp_10(ctx: Context) -> pd.Series:
    return _last_n(ctx, "points", 10, comp_only=True)


def _b_gf_rate_10(ctx: Context) -> pd.Series:
    return _last_n(ctx, "gf", 10)


def _b_ga_rate_10(ctx: Context) -> pd.Series:
    return _last_n(ctx, "ga", 10)


def _b_matches_24m(ctx: Context) -> pd.Series:
    long = ctx.team_long()
    start = pd.Timestamp(ctx.as_of) - pd.Timedelta(days=730)
    recent = long[long["date"] >= start]
    counts = recent.groupby("team").size()
    return pd.Series({t: float(counts.get(t, 0)) for t in ctx.teams})


def _b_days_since_last(ctx: Context) -> pd.Series:
    long = ctx.team_long()
    last = long.groupby("team")["date"].max()
    cutoff = pd.Timestamp(ctx.as_of)
    return pd.Series({
        t: float((cutoff - last[t]).days) if t in last.index else np.nan
        for t in ctx.teams})


def _b_is_host(ctx: Context) -> pd.Series:
    return pd.Series({t: float(t in ctx.hosts) for t in ctx.teams})


def _b_confed(ctx: Context) -> pd.Series:
    return pd.Series({t: CONFED.get(t, "UNKNOWN") for t in ctx.teams})


# ---------------------------------------------------------------------------
# Enrichment builders (fragile sources — graceful NaN, gated by validity date)
# ---------------------------------------------------------------------------
def _json_or_empty(path) -> dict | list:
    data = read_json(path)
    return data if data is not None else {}


def _wc_year_for_asof(as_of: str) -> int | None:
    """Tournament year whose snapshot this ``as_of`` belongs to (else None).

    Matches the canonical pre-tournament cutoff exactly, AND tolerates a LIVE
    cutoff that has advanced past it into the tournament window: a 2026 live
    cutoff (e.g. 2026-06-24, the day after a played matchday) still resolves to
    2026 so era-correct squad/market-value files keep loading. A cutoff is "in"
    a tournament's window if it falls on or after that edition's snapshot cutoff
    but strictly before the next edition's cutoff."""
    for year, cutoff in config.WC_ASOF.items():
        if cutoff == as_of:
            return year
    # LIVE fallback: snap a tournament-window cutoff to its edition year.
    try:
        ts = pd.Timestamp(as_of)
    except Exception:
        return None
    cutoffs = sorted(config.WC_ASOF.items(), key=lambda kv: kv[1])
    for i, (year, cutoff) in enumerate(cutoffs):
        lo = pd.Timestamp(cutoff)
        hi = pd.Timestamp(cutoffs[i + 1][1]) if i + 1 < len(cutoffs) else pd.Timestamp.max
        # only the live (current) edition may legitimately have an advanced cutoff
        if lo <= ts < hi and year == config.LIVE_YEAR:
            return year
    return None


def _b_market_value(ctx: Context) -> pd.Series:
    """Squad market value, era-correct per snapshot (p-1-01).

    2026 -> current squad_values.json (TM data-header, crawled pre-tournament);
    2018/2022 -> squad_values_<year>.json (TM saison_id kader pages: values
    recorded during the season ENDING BEFORE the tournament — leakage-safe).
    Non-tournament as_of -> NaN (imputed flag downstream)."""
    year = _wc_year_for_asof(ctx.as_of)
    if year is None:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    fname = "squad_values.json" if year >= 2026 else f"squad_values_{year}.json"
    data = _json_or_empty(config.INTERIM / fname)
    return pd.Series({
        t: (data.get(t, {}) or {}).get("market_value_eur_m", np.nan) or np.nan
        for t in ctx.teams}, dtype=float)


def _b_squad_age(ctx: Context) -> pd.Series:
    data = _json_or_empty(config.INTERIM / "squad_values.json")
    return pd.Series({
        t: (data.get(t, {}) or {}).get("avg_age", np.nan) or np.nan
        for t in ctx.teams}, dtype=float)


def _b_coach_wc_exp(ctx: Context) -> pd.Series:
    data = _json_or_empty(config.INTERIM / "coaches.json")
    out = {}
    for t in ctx.teams:
        rec = data.get(t, {}) or {}
        v = rec.get("has_wc_experience")
        out[t] = float(v) if v is not None else np.nan
    return pd.Series(out, dtype=float)


def _b_coach_major_exp(ctx: Context) -> pd.Series:
    data = _json_or_empty(config.INTERIM / "coaches.json")
    out = {}
    for t in ctx.teams:
        rec = data.get(t, {}) or {}
        v = rec.get("has_major_tournament_experience")
        out[t] = float(v) if v is not None else np.nan
    return pd.Series(out, dtype=float)


def _b_ucl_finalists(ctx: Context) -> pd.Series:
    data = _json_or_empty(config.INTERIM / "ucl_finalists.json")
    counts: dict[str, int] = {}
    if isinstance(data, list):
        for rec in data:
            nat = rec.get("nationality")
            if nat:
                counts[nat] = counts.get(nat, 0) + 1
    return pd.Series({t: float(counts.get(t, 0)) for t in ctx.teams})


# ---------------------------------------------------------------------------
# Round-2 builders (Agent-2 proposals p-1-02..p-1-06)
# ---------------------------------------------------------------------------
def _wc_long(ctx: Context) -> pd.DataFrame:
    """Per-team long frame of WORLD CUP FINALS matches strictly before as_of.

    NB: ``is_world_cup`` also flags qualifiers ("FIFA World Cup qualification");
    pedigree must count FINALS matches only (exact tournament match, 448 rows
    since 1998)."""
    if not hasattr(ctx, "_wc_long_cache"):
        r = ctx.results[ctx.results["tournament"] == "FIFA World Cup"]
        home = pd.DataFrame({"date": r["date"], "year": r["date"].dt.year,
                             "team": r["home_team"], "gf": r["home_score"], "ga": r["away_score"]})
        away = pd.DataFrame({"date": r["date"], "year": r["date"].dt.year,
                             "team": r["away_team"], "gf": r["away_score"], "ga": r["home_score"]})
        long = pd.concat([home, away], ignore_index=True)
        long["points"] = np.select(
            [long["gf"] > long["ga"], long["gf"] == long["ga"]], [3.0, 1.0], 0.0)
        ctx._wc_long_cache = long
    return ctx._wc_long_cache


WC_PPG_PRIOR = 1.3   # shrink no-history teams toward ~1.3 ppg
WC_PPG_N0 = 8.0


def _b_wc_ppg_shrunk(ctx: Context) -> pd.Series:
    """p-1-02: shrunk WC-finals points/game since 1998 (tournament-regime skill)."""
    long = _wc_long(ctx)
    agg = long.groupby("team")["points"].agg(["sum", "count"])
    out = {}
    for t in ctx.teams:
        s, n = (agg.loc[t] if t in agg.index else (0.0, 0.0))
        out[t] = float((s + WC_PPG_PRIOR * WC_PPG_N0) / (n + WC_PPG_N0))
    return pd.Series(out)


def _b_wc_matches_since98(ctx: Context) -> pd.Series:
    long = _wc_long(ctx)
    counts = long.groupby("team").size()
    return pd.Series({t: float(counts.get(t, 0)) for t in ctx.teams})


def _b_wc_deep_runs(ctx: Context) -> pd.Series:
    """p-1-02: editions before as_of in which the team played >=5 matches (QF+ proxy)."""
    long = _wc_long(ctx)
    per_ed = long.groupby(["team", "year"]).size()
    deep = (per_ed >= 5).groupby("team").sum()
    return pd.Series({t: float(deep.get(t, 0)) for t in ctx.teams})


def _squads_for_asof(ctx: Context) -> dict:
    year = _wc_year_for_asof(ctx.as_of)
    if year is None:
        return {}
    return _json_or_empty(config.INTERIM / f"squads_{year}.json") or {}


def _b_squad_caps_top11(ctx: Context) -> pd.Series:
    """p-1-03: mean caps of the 11 most-capped squad players (spine experience)."""
    squads = _squads_for_asof(ctx)
    out = {}
    for t in ctx.teams:
        caps = sorted((p["caps"] for p in squads.get(t, {}).get("players", [])
                       if p.get("caps") is not None), reverse=True)
        out[t] = float(np.mean(caps[:11])) if len(caps) >= 11 else np.nan
    return pd.Series(out)


def _b_squad_total_caps(ctx: Context) -> pd.Series:
    squads = _squads_for_asof(ctx)
    out = {}
    for t in ctx.teams:
        caps = [p["caps"] for p in squads.get(t, {}).get("players", [])
                if p.get("caps") is not None]
        out[t] = float(np.sum(caps)) if caps else np.nan
    return pd.Series(out)


def _b_pct_peak_age(ctx: Context) -> pd.Series:
    """p-1-03: share of squad aged 24-29 at the tournament start."""
    squads = _squads_for_asof(ctx)
    out = {}
    for t in ctx.teams:
        ages = [p["age_at_tournament"] for p in squads.get(t, {}).get("players", [])
                if p.get("age_at_tournament") is not None]
        out[t] = float(np.mean([24 <= a <= 29 for a in ages])) if ages else np.nan
    return pd.Series(out)


def _b_n_players_ucl_qf(ctx: Context) -> pd.Series:
    """p-1-04: squad players at clubs reaching that season's UCL quarter-finals."""
    year = _wc_year_for_asof(ctx.as_of)
    squads = _squads_for_asof(ctx)
    qf = _json_or_empty(config.INTERIM / "ucl_qf_clubs.json") or {}
    clubs = set(qf.get(str(year), []))
    if not clubs or not squads:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    out = {}
    for t in ctx.teams:
        players = squads.get(t, {}).get("players", [])
        if not players:
            out[t] = np.nan
            continue
        out[t] = float(sum(1 for p in players if p.get("club") in clubs))
    return pd.Series(out)


def _b_shootout_rate(ctx: Context) -> pd.Series:
    """p-1-05: Beta(5,5)-shrunk shootout win rate before as_of (simulator input)."""
    r = ctx.results[ctx.results["shootout_winner"].notna()]
    out = {}
    for t in ctx.teams:
        mask = (r["home_team"] == t) | (r["away_team"] == t)
        n = int(mask.sum())
        wins = int((r.loc[mask, "shootout_winner"] == t).sum())
        out[t] = float((wins + 5.0) / (n + 10.0))
    return pd.Series(out)


FORM_VS_ELO_N = 10
_ELO_HOME_ADV = 60.0   # keep in sync with elo_engine.HOME_ADV


def _b_form_vs_elo_10(ctx: Context) -> pd.Series:
    """p-1-06: mean (actual score - Elo-expected score) over the last 10 matches.

    Schedule-strength-corrected form: beating Myanmar adds ~0, beating France
    adds ~+0.5. Uses the engine's own pre-match Elo (online, leakage-free)."""
    em = ctx.get_elo_matches()
    adv = np.where(em["neutral"].to_numpy(), 0.0, _ELO_HOME_ADV)
    diff_h = (em["elo_home_pre"].to_numpy() + adv) - em["elo_away_pre"].to_numpy()
    exp_h = 1.0 / (1.0 + 10.0 ** (-diff_h / 400.0))
    gd = em["home_score"].to_numpy() - em["away_score"].to_numpy()
    act_h = np.where(gd > 0, 1.0, np.where(gd == 0, 0.5, 0.0))
    home = pd.DataFrame({"date": em["date"], "team": em["home_team"],
                         "perf": act_h - exp_h})
    away = pd.DataFrame({"date": em["date"], "team": em["away_team"],
                         "perf": (1.0 - act_h) - (1.0 - exp_h)})
    long = pd.concat([home, away], ignore_index=True).sort_values("date")
    out = {}
    for t in ctx.teams:
        vals = long.loc[long["team"] == t, "perf"].tail(FORM_VS_ELO_N)
        out[t] = float(vals.mean()) if len(vals) else np.nan
    return pd.Series(out)


# ---------------------------------------------------------------------------
# Round-3 builders (Agent-2 proposals p-2-01..p-2-04)
# ---------------------------------------------------------------------------
WC_PEDIGREE_DECAY = 0.15   # per-year exp decay so reputation cannot accumulate
WC_PEDIGREE_N0 = 8.0       # Beta-style shrinkage toward 0 (no-history -> 0)
WC_PEDIGREE_BASELINE = 1.3  # points-per-match a generic side earns at a WC


def _b_wc_pedigree_decayed(ctx: Context) -> pd.Series:
    """p-2-01: ONE recency-weighted WC-finals performance term.

    Collapses the collinear {wc_ppg_shrunk, wc_deep_runs, wc_matches_since98}
    trio into a single interpretable signal so prestige cannot accumulate
    undecayed (the wc_deep_runs Brazil artifact). For each WC-finals match
    before as_of we take (points - 1.3) — performance above a generic side —
    weighted by exp(-0.15*(as_of_year - match_year)), and shrink the weighted
    mean toward 0 with pseudo-count n0=8. A team coasting on 2002-era runs
    decays toward 0; a recent over-performer stays positive."""
    long = _wc_long(ctx)
    if not len(long):
        return pd.Series(0.0, index=pd.Index(ctx.teams))
    as_of_year = pd.Timestamp(ctx.as_of).year
    w = np.exp(-WC_PEDIGREE_DECAY * (as_of_year - long["year"].to_numpy()))
    excess = long["points"].to_numpy() - WC_PEDIGREE_BASELINE
    tmp = pd.DataFrame({"team": long["team"].to_numpy(),
                        "wnum": w * excess, "wden": w})
    agg = tmp.groupby("team")[["wnum", "wden"]].sum()
    out = {}
    for t in ctx.teams:
        if t in agg.index:
            num, den = float(agg.loc[t, "wnum"]), float(agg.loc[t, "wden"])
        else:
            num, den = 0.0, 0.0
        out[t] = num / (den + WC_PEDIGREE_N0)   # shrink toward 0
    return pd.Series(out)


def _b_squad_club_coef(ctx: Context) -> pd.Series:
    """p-2-02: mean UEFA 5yr coefficient of each squad player's club.

    Continuous elite-club exposure replacing the reverted binary n_players_ucl_qf.
    Clubs absent from the kassiesa ranking (Liga MX / Saudi / MLS / domestic-only)
    contribute 0 — the intended signal (no elite-European exposure). Imputed
    (NaN) only when the coefficient file is missing for this snapshot OR the
    squad has no club info."""
    from ..crawl.fetch_uefa_coef import norm_club
    year = _wc_year_for_asof(ctx.as_of)
    squads = _squads_for_asof(ctx)
    coef_all = _json_or_empty(config.INTERIM / "uefa_club_coef.json") or {}
    coefs = coef_all.get(str(year), {}) if isinstance(coef_all, dict) else {}
    if not coefs or not squads:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    out = {}
    for t in ctx.teams:
        players = squads.get(t, {}).get("players", [])
        clubs = [p.get("club_display") for p in players if p.get("club_display")]
        if not clubs:
            out[t] = np.nan
            continue
        out[t] = float(np.mean([coefs.get(norm_club(c), 0.0) for c in clubs]))
    return pd.Series(out)


def _b_squad_club_coef_top11(ctx: Context) -> pd.Series:
    """p-2-02 variant: mean coefficient over the 11 highest-coef players (the
    elite spine), disabled by default — kept for one-line revival."""
    from ..crawl.fetch_uefa_coef import norm_club
    year = _wc_year_for_asof(ctx.as_of)
    squads = _squads_for_asof(ctx)
    coef_all = _json_or_empty(config.INTERIM / "uefa_club_coef.json") or {}
    coefs = coef_all.get(str(year), {}) if isinstance(coef_all, dict) else {}
    if not coefs or not squads:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    out = {}
    for t in ctx.teams:
        players = squads.get(t, {}).get("players", [])
        vals = sorted((coefs.get(norm_club(p["club_display"]), 0.0)
                       for p in players if p.get("club_display")), reverse=True)
        out[t] = float(np.mean(vals[:11])) if vals else np.nan
    return pd.Series(out)


ELO_TREND_MONTHS = 48
ELO_PEAK_MONTHS = 96


def _elo_series_long(ctx: Context) -> pd.DataFrame:
    """Per-team (date, post-Elo) long frame from the online Elo match table."""
    if not hasattr(ctx, "_elo_long_cache"):
        em = ctx.get_elo_matches()
        home = pd.DataFrame({"date": em["date"], "team": em["home_team"],
                             "elo": em["elo_home_post"]})
        away = pd.DataFrame({"date": em["date"], "team": em["away_team"],
                             "elo": em["elo_away_post"]})
        ctx._elo_long_cache = pd.concat([home, away], ignore_index=True).sort_values("date")
    return ctx._elo_long_cache


def _b_elo_trend_48m(ctx: Context) -> pd.Series:
    """p-2-03: current Elo minus Elo ~48 months ago (rising vs fading).

    Positive = team is on an upward trajectory relative to its own recent past;
    negative = a giant coasting/declining. Leakage-free: online Elo uses only
    prior matches; the lookback uses dates strictly before as_of."""
    long = _elo_series_long(ctx)
    cutoff = pd.Timestamp(ctx.as_of)
    past = cutoff - pd.DateOffset(months=ELO_TREND_MONTHS)
    out = {}
    for t in ctx.teams:
        s = long.loc[long["team"] == t]
        if not len(s):
            out[t] = np.nan
            continue
        now = float(s["elo"].iloc[-1])
        prior = s.loc[s["date"] <= past, "elo"]
        if not len(prior):
            out[t] = np.nan      # too little history -> impute
            continue
        out[t] = now - float(prior.iloc[-1])
    return pd.Series(out)


def _b_elo_peak_gap(ctx: Context) -> pd.Series:
    """p-2-03: max Elo over the prior ~96 months minus current Elo (>=0).

    Larger gap = team is further below its own recent peak = fading. Expected
    NEGATIVE prior sign. Disabled by default (collinear with elo_trend_48m);
    kept registered for ablation."""
    long = _elo_series_long(ctx)
    cutoff = pd.Timestamp(ctx.as_of)
    past = cutoff - pd.DateOffset(months=ELO_PEAK_MONTHS)
    out = {}
    for t in ctx.teams:
        s = long.loc[long["team"] == t]
        if not len(s):
            out[t] = np.nan
            continue
        now = float(s["elo"].iloc[-1])
        window = s.loc[s["date"] >= past, "elo"]
        peak = float(window.max()) if len(window) else now
        out[t] = max(0.0, peak - now)
    return pd.Series(out)


# ---------------------------------------------------------------------------
# Round-6 builders: IN-TOURNAMENT live stats (knockout-prediction phase)
#
# These describe how a team has performed *in the current World Cup* (group
# stage + any knockout games already played, strictly before as_of). They are
# the live factors the knockout engine conditions on. For pre-tournament /
# backtest snapshots (no WC2026 matches before as_of) every builder returns NaN
# and is imputed — no leakage, no effect on the 2018/2022 gate.
# ---------------------------------------------------------------------------
def _intourn_matches(ctx: Context) -> pd.DataFrame:
    """Per-team long log of THIS edition's finals matches strictly before as_of.

    Resolves the tournament from the as_of (the live 2026 edition once it has
    started); empty for any snapshot with no in-tournament matches yet."""
    if hasattr(ctx, "_intourn_cache"):
        return ctx._intourn_cache
    year = _wc_year_for_asof(ctx.as_of)
    if year is None:
        ctx._intourn_cache = pd.DataFrame(
            columns=["date", "team", "gf", "ga", "points", "opp"])
        return ctx._intourn_cache
    start = pd.Timestamp(config.WC_FIRST_MATCH[year])
    r = ctx.results[(ctx.results["tournament"] == "FIFA World Cup")
                    & (ctx.results["date"] >= start)]
    home = pd.DataFrame({"date": r["date"], "team": r["home_team"],
                         "gf": r["home_score"], "ga": r["away_score"],
                         "opp": r["away_team"]})
    away = pd.DataFrame({"date": r["date"], "team": r["away_team"],
                         "gf": r["away_score"], "ga": r["home_score"],
                         "opp": r["home_team"]})
    long = pd.concat([home, away], ignore_index=True).sort_values("date")
    long["points"] = np.select(
        [long["gf"] > long["ga"], long["gf"] == long["ga"]], [3.0, 1.0], 0.0)
    ctx._intourn_cache = long
    return ctx._intourn_cache


def _b_tourn_ppg(ctx: Context) -> pd.Series:
    """Round-6: points-per-game IN this World Cup so far (live form/momentum).

    The single most direct in-tournament signal: a team banking 3-1-3 looks
    sharper now than the friendlies-based prior suggests."""
    long = _intourn_matches(ctx)
    out = {}
    for t in ctx.teams:
        v = long.loc[long["team"] == t, "points"]
        out[t] = float(v.mean()) if len(v) else np.nan
    return pd.Series(out)


def _b_tourn_gf_pg(ctx: Context) -> pd.Series:
    """Round-6: goals FOR per game in this World Cup so far (live attack)."""
    long = _intourn_matches(ctx)
    out = {}
    for t in ctx.teams:
        v = long.loc[long["team"] == t, "gf"]
        out[t] = float(v.mean()) if len(v) else np.nan
    return pd.Series(out)


def _b_tourn_ga_pg(ctx: Context) -> pd.Series:
    """Round-6: goals AGAINST per game in this World Cup so far (live defense)."""
    long = _intourn_matches(ctx)
    out = {}
    for t in ctx.teams:
        v = long.loc[long["team"] == t, "ga"]
        out[t] = float(v.mean()) if len(v) else np.nan
    return pd.Series(out)


def _b_tourn_momentum(ctx: Context) -> pd.Series:
    """Round-6: recency-weighted in-tournament goal difference per game.

    The most RECENT match counts most (weights 1, 2, 3, ... by match order) so a
    team peaking into the knockouts (e.g. a slow start then two thrashings) reads
    higher than its flat average. Captures 'who is rounding into form'."""
    long = _intourn_matches(ctx)
    out = {}
    for t in ctx.teams:
        s = long.loc[long["team"] == t].sort_values("date")
        if not len(s):
            out[t] = np.nan
            continue
        gd = (s["gf"] - s["ga"]).to_numpy(dtype=float)
        w = np.arange(1, len(gd) + 1, dtype=float)   # later matches weigh more
        out[t] = float(np.sum(w * gd) / np.sum(w))
    return pd.Series(out)


def _b_tourn_sos_faced(ctx: Context) -> pd.Series:
    """Round-6: mean pre-match Elo of the opponents FACED in this World Cup.

    Strength-of-schedule already navigated: a 9-point haul against weak opponents
    is worth less than the same haul against three strong sides. Uses the engine's
    online (leakage-free) pre-match Elo of each opponent at the time they met."""
    long = _intourn_matches(ctx)
    if not len(long):
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    em = ctx.get_elo_matches()
    # opponent pre-match Elo keyed by (date, team) for both orientations
    rows = []
    rows.append(pd.DataFrame({"date": em["date"], "team": em["home_team"],
                              "opp_elo": em["elo_away_pre"]}))
    rows.append(pd.DataFrame({"date": em["date"], "team": em["away_team"],
                              "opp_elo": em["elo_home_pre"]}))
    opp = pd.concat(rows, ignore_index=True)
    key = long.merge(opp, on=["date", "team"], how="left")
    out = {}
    for t in ctx.teams:
        v = key.loc[key["team"] == t, "opp_elo"].dropna()
        out[t] = float(v.mean()) if len(v) else np.nan
    return pd.Series(out)


def _b_rest_days_before_ko(ctx: Context) -> pd.Series:
    """Round-6: days between a team's most recent played WC match and as_of.

    A rest/fatigue proxy entering the next knockout tie: a side that played its
    last group game days ago is fresher than one that just went to extra time.
    NaN for teams with no in-tournament match yet (imputed)."""
    long = _intourn_matches(ctx)
    if not len(long):
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    cutoff = pd.Timestamp(ctx.as_of)
    last = long.groupby("team")["date"].max()
    return pd.Series({
        t: float((cutoff - last[t]).days) if t in last.index else np.nan
        for t in ctx.teams})


def _b_tourn_matches_played(ctx: Context) -> pd.Series:
    """Round-6: number of matches this team has played in the current WC.

    Reach proxy (3 = survived the group; 4 = won an R32 tie). Cheap context for
    the other in-tournament features and a load/accumulated-minutes signal."""
    long = _intourn_matches(ctx)
    if not len(long):
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    cnt = long.groupby("team").size()
    return pd.Series({t: float(cnt.get(t, 0)) for t in ctx.teams})


def _intourn_goalscorers(ctx: Context) -> pd.DataFrame:
    """This edition's player-level goals (own goals excluded) strictly < as_of."""
    if hasattr(ctx, "_intourn_gs_cache"):
        return ctx._intourn_gs_cache
    year = _wc_year_for_asof(ctx.as_of)
    empty = pd.DataFrame(columns=["date", "team", "scorer", "penalty"])
    if year is None:
        ctx._intourn_gs_cache = empty
        return empty
    from ..common.io import read_parquet as _rp
    try:
        gs = _rp("goalscorers", interim=True)
    except FileNotFoundError:
        ctx._intourn_gs_cache = empty
        return empty
    if gs is None or not len(gs):
        ctx._intourn_gs_cache = empty
        return empty
    start = pd.Timestamp(config.WC_FIRST_MATCH[year])
    cutoff = pd.Timestamp(ctx.as_of)
    gs = gs[(gs["date"] >= start) & (gs["date"] < cutoff)]
    if "own_goal" in gs.columns:
        gs = gs[~gs["own_goal"].astype(bool)]
    ctx._intourn_gs_cache = gs
    return gs


def _b_top_scorer_goals(ctx: Context) -> pd.Series:
    """Round-6: goals scored by the team's TOP scorer in this WC (player threat).

    A concentrated scoring threat (e.g. Messi/Haaland on a hot streak) is a real
    knockout-tie edge that team-level rates miss. From goalscorers.csv; NaN when
    no player-level data exists for this snapshot (imputed)."""
    gs = _intourn_goalscorers(ctx)
    if not len(gs):
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    per = gs.groupby(["team", "scorer"]).size()
    out = {}
    for t in ctx.teams:
        if t in per.index.get_level_values(0):
            out[t] = float(per.loc[t].max())
        else:
            out[t] = 0.0
    return pd.Series(out)


def _b_distinct_scorers(ctx: Context) -> pd.Series:
    """Round-6: number of DISTINCT goalscorers for the team in this WC.

    Attacking depth / unpredictability: a side scoring through many players is
    harder to shut down in a knockout than a one-man team. NaN without
    player-level data (imputed)."""
    gs = _intourn_goalscorers(ctx)
    if not len(gs):
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    nd = gs.groupby("team")["scorer"].nunique()
    out = {}
    for t in ctx.teams:
        out[t] = float(nd.get(t, 0))
    return pd.Series(out)


# ---------------------------------------------------------------------------
# Round-7 builders (Agent-2 round-6 proposals): orthogonal, KO-specific player
# + defensive stats that the raw round-6 counts could not express because they
# were collinear with Elo/goals-for. All in-tournament, strictly < as_of, fully
# NaN+imputed in 2018/2022 -> zero backtest impact; toggleable.
# ---------------------------------------------------------------------------
def _b_scorer_concentration(ctx: Context) -> pd.Series:
    """r-7-conc (HIGH): the top scorer's SHARE of the team's in-tournament goals.

    max_i(g_i) / sum_i(g_i) over distinct scorers (own goals excluded). A one-man
    attack (Argentina: Messi 6/8 = 0.75) is more KNOCKOUT-fragile than a
    many-headed one (Germany ~0.30) — one elite man-marker / one off-night
    neutralizes it. Unlike raw top_scorer_goals this is NORMALIZED by scoring
    volume, so it is ~uncorrelated with tourn_gf_pg and the ridge can actually use
    it (expected small NEGATIVE net_strength sign). NaN (imputed) for teams with 0
    in-tournament goals or no player data."""
    gs = _intourn_goalscorers(ctx)
    if not len(gs):
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    per = gs.groupby(["team", "scorer"]).size()
    out = {}
    for t in ctx.teams:
        if t in per.index.get_level_values(0):
            g = per.loc[t]
            tot = float(g.sum())
            out[t] = float(g.max() / tot) if tot > 0 else np.nan
        else:
            out[t] = np.nan        # scored 0 goals so far -> no concentration signal
    return pd.Series(out)


def _b_scorer_herfindahl(ctx: Context) -> pd.Series:
    """r-7-conc variant: Herfindahl depth index sum_i (g_i/total)^2 (smoother than
    the max-share). Disabled by default; registered for ablation."""
    gs = _intourn_goalscorers(ctx)
    if not len(gs):
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    per = gs.groupby(["team", "scorer"]).size()
    out = {}
    for t in ctx.teams:
        if t in per.index.get_level_values(0):
            g = per.loc[t].to_numpy(dtype=float)
            tot = g.sum()
            out[t] = float(np.sum((g / tot) ** 2)) if tot > 0 else np.nan
        else:
            out[t] = np.nan
    return pd.Series(out)


_LATE_MINUTE = 75.0   # "late" = final 15' + stoppage (KO-relevant slice)


def _b_late_goal_balance(ctx: Context) -> pd.Series:
    """r-7-late (HIGH): (late goals scored - late goals conceded) / matches played,
    where "late" = minute >= 75.

    KO ties are decided in the final 15' and extra time; a side that scores late
    and does not concede late has the closing/fitness/bench depth that converts KO
    leads and steals draws. Orthogonal-ish to total GF/GA because it isolates
    WHEN goals happen. Built from the goalscorers ``minute`` field: late_for from
    this team's own non-own goals; late_against from opponents' late non-own goals
    in matches this team played. NaN+imputed pre-tournament."""
    year = _wc_year_for_asof(ctx.as_of)
    if year is None:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    long = _intourn_matches(ctx)
    if not len(long):
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    gs = _intourn_goalscorers(ctx)        # own goals already dropped
    if not len(gs) or "minute" not in gs.columns:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    minute = pd.to_numeric(gs["minute"], errors="coerce")
    late = gs[minute >= _LATE_MINUTE]
    # late goals FOR each team (credited to the scoring ``team``)
    late_for = late.groupby("team").size()
    # late goals AGAINST: for a goal row, the conceding side is the OTHER team in
    # that fixture (home_team/away_team minus the scoring team).
    if {"home_team", "away_team"}.issubset(late.columns):
        conceded = np.where(late["team"] == late["home_team"],
                            late["away_team"], late["home_team"])
        late_against = pd.Series(conceded).groupby(pd.Series(conceded)).size()
    else:
        late_against = pd.Series(dtype=float)
    mp = long.groupby("team").size()
    out = {}
    for t in ctx.teams:
        n = float(mp.get(t, 0))
        if n <= 0:
            out[t] = np.nan
            continue
        lf = float(late_for.get(t, 0))
        la = float(late_against.get(t, 0))
        out[t] = (lf - la) / n
    return pd.Series(out)


def _b_clean_sheet_rate(ctx: Context) -> pd.Series:
    """r-7-def (MEDIUM): share of this edition's matches in which the team conceded
    0 goals (a KO-relevant refinement of raw tourn_ga_pg).

    Knockouts reward not-conceding (ET/pens loom). A clean-sheet machine (Spain,
    Mexico: 0 conceded in the group) is a better KO bet than a side with the same
    average GA achieved by leaking-then-thrashing. Expected NEGATIVE
    def_weakness sign. NaN+imputed pre-tournament."""
    long = _intourn_matches(ctx)
    if not len(long):
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    out = {}
    for t in ctx.teams:
        ga = long.loc[long["team"] == t, "ga"]
        out[t] = float((ga == 0).mean()) if len(ga) else np.nan
    return pd.Series(out)


def _b_momentum_resid(ctx: Context) -> pd.Series:
    """r-7-momresid (LOW): in-tournament momentum residualized against Elo.

    tourn_momentum/tourn_ppg correlate ~0.85-0.88 with Elo (they re-express what
    Elo already absorbed from the same matches). Regressing tourn_momentum on Elo
    over the populated rows and keeping the RESIDUAL isolates the genuine SURPRISE
    — teams over/under-performing their rating in THIS tournament (Mexico/Morocco
    over, Norway under) — the only part worth adding on top of Elo. NaN+imputed
    where Elo or in-tournament data is missing. Disabled by default; this is a
    hygiene transform we enable only if it helps."""
    mom = _b_tourn_momentum(ctx)
    elo = pd.Series({t: ctx.elo.get(t, np.nan) for t in ctx.teams})
    df = pd.DataFrame({"mom": mom, "elo": elo}).dropna()
    if len(df) < 5 or df["elo"].std() < 1e-9:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    # OLS slope/intercept of mom ~ elo over populated rows
    b1 = np.cov(df["elo"], df["mom"], bias=True)[0, 1] / np.var(df["elo"])
    b0 = df["mom"].mean() - b1 * df["elo"].mean()
    out = {}
    for t in ctx.teams:
        m, e = mom.get(t, np.nan), elo.get(t, np.nan)
        out[t] = float(m - (b0 + b1 * e)) if (pd.notna(m) and pd.notna(e)) else np.nan
    return pd.Series(out)


def _b_n_intourn_pen_scorers(ctx: Context) -> pd.Series:
    """r-7-pen (LOW): distinct players who converted an in-game penalty for the
    team in this WC (a fresh in-tournament shootout-nerve proxy).

    Used only as a diagnostic / optional blend into the simulator's shootout
    branch; does not enter the rating prior. 0 when no in-game pens (imputed
    NaN -> 0 in the shootout blend). Pre-as_of penalty rows only."""
    gs = _intourn_goalscorers(ctx)
    if not len(gs) or "penalty" not in gs.columns:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    pen = gs[gs["penalty"].astype(bool)]
    if not len(pen):
        return pd.Series(0.0, index=pd.Index(ctx.teams))
    nd = pen.groupby("team")["scorer"].nunique()
    return pd.Series({t: float(nd.get(t, 0)) for t in ctx.teams})


# ---------------------------------------------------------------------------
# Round-8 builders (Agent-2 round-7 proposals): OPPONENT-ADJUSTED in-tournament
# attack/defense residuals against the Dixon-Coles baseline, and a comeback-
# resilience diagnostic. The opp_adjusted_* pair is the disciplined replacement
# for the raw tourn_gf_pg/tourn_ga_pg: instead of the raw per-game rate, we
# subtract the model's EXPECTED goals for each played WC fixture (given both
# sides' pre-match DC strengths), so a side that ran up a score on a weak
# opponent is no longer flattered. NaN+imputed where there is no in-tournament
# match (2018/2022, pre-tournament) -> zero backtest impact; toggleable.
# ---------------------------------------------------------------------------
def _intourn_dc_expectations(ctx: Context) -> pd.DataFrame:
    """Per-team in-tournament log {date, team, gf, ga, exp_gf, exp_ga} where the
    expected goals come from a Dixon-Coles model fit on ctx.results (strictly
    pre-as_of, the same data the live model trains on).

    The DC fit includes the in-tournament fixtures themselves (they are < as_of),
    so the residual is a genuine 'did this team out/under-score its own
    model-implied rate' signal rather than a peek at the future. With ~27k
    matches the handful of WC2026 fixtures barely move the global fit. Empty for
    snapshots with no in-tournament matches."""
    if hasattr(ctx, "_intourn_dc_cache"):
        return ctx._intourn_dc_cache
    long = _intourn_matches(ctx)
    empty = pd.DataFrame(columns=["date", "team", "gf", "ga", "exp_gf", "exp_ga"])
    if not len(long):
        ctx._intourn_dc_cache = empty
        return empty
    # the distinct played fixtures of this edition (one row per match) — rebuild
    # from the in-tournament long log (which has both orientations) by taking the
    # home orientation only via the original results slice.
    year = _wc_year_for_asof(ctx.as_of)
    start = pd.Timestamp(config.WC_FIRST_MATCH[year])
    r = ctx.results[(ctx.results["tournament"] == "FIFA World Cup")
                    & (ctx.results["date"] >= start)].copy()
    if not len(r):
        ctx._intourn_dc_cache = empty
        return empty
    # fit a plain DC (no shrinkage) on all pre-as_of matches; reuse the cached
    # one if a previous builder already fit it on this context.
    if not hasattr(ctx, "_dc_model_cache"):
        from ..model.match_model import DixonColesModel
        try:
            ctx._dc_model_cache = DixonColesModel().fit(_dc_match_table(ctx))
        except Exception:
            ctx._dc_model_cache = None
    model = ctx._dc_model_cache
    if model is None:
        ctx._intourn_dc_cache = empty
        return empty
    rows = []
    for _, m in r.iterrows():
        h, a = m["home_team"], m["away_team"]
        # WC finals are at neutral venues except host matches; use neutral rates
        # (host advantage is small and symmetric here, the residual is robust to it)
        lam_h, lam_a = model.rates(h, a, neutral=True)
        hs, as_ = m["home_score"], m["away_score"]
        rows.append({"date": m["date"], "team": h, "gf": hs, "ga": as_,
                     "exp_gf": lam_h, "exp_ga": lam_a})
        rows.append({"date": m["date"], "team": a, "gf": as_, "ga": hs,
                     "exp_gf": lam_a, "exp_ga": lam_h})
    ctx._intourn_dc_cache = pd.DataFrame(rows)
    return ctx._intourn_dc_cache


def _dc_match_table(ctx: Context):
    """Build a minimal Dixon-Coles match table from ctx.results (pre-as_of).

    Mirrors the columns match_model.fit needs (home/away team+score,
    days_to_asof, is_friendly, home_adv_active) without importing the full
    build_match_table pipeline (which re-reads parquet)."""
    r = ctx.results
    cutoff = pd.Timestamp(ctx.as_of)
    mt = pd.DataFrame({
        "date": r["date"], "home_team": r["home_team"], "away_team": r["away_team"],
        "home_score": r["home_score"], "away_score": r["away_score"],
        "days_to_asof": (cutoff - r["date"]).dt.days.astype(float),
        "is_friendly": (~r["is_competitive"]).astype(bool)
        if "is_competitive" in r.columns else False,
        # neutral matches have no home advantage; non-neutral grant it
        "home_adv_active": (~r["neutral"].astype(bool)).astype(float)
        if "neutral" in r.columns else 0.0,
    })
    return mt.dropna(subset=["home_score", "away_score"])


def _b_opp_adjusted_gf(ctx: Context) -> pd.Series:
    """r-8-oppadj (MEDIUM): mean (actual_gf - DC_expected_gf) over the team's
    played WC matches — opponent-adjusted attacking over-performance.

    Positive = scored MORE than the model expected given the opponents faced
    (genuine attacking form on top of rating); negative = flattered rate that the
    model already priced. The disciplined replacement for raw tourn_gf_pg.
    NaN+imputed pre-tournament."""
    dc = _intourn_dc_expectations(ctx)
    if not len(dc):
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    resid = dc.assign(r=dc["gf"] - dc["exp_gf"]).groupby("team")["r"].mean()
    return pd.Series({t: float(resid.get(t, np.nan)) for t in ctx.teams})


def _b_opp_adjusted_ga(ctx: Context) -> pd.Series:
    """r-8-oppadj (MEDIUM): mean (actual_ga - DC_expected_ga) over the team's
    played WC matches — opponent-adjusted defensive over/under-performance
    (defensive-WEAKNESS signed: positive = conceded MORE than expected = weaker).

    The disciplined replacement for raw tourn_ga_pg. NaN+imputed pre-tournament."""
    dc = _intourn_dc_expectations(ctx)
    if not len(dc):
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    resid = dc.assign(r=dc["ga"] - dc["exp_ga"]).groupby("team")["r"].mean()
    return pd.Series({t: float(resid.get(t, np.nan)) for t in ctx.teams})


def _b_comeback_resilience(ctx: Context) -> pd.Series:
    """r-8-resil (LOW): points won in matches where the team conceded the OPENING
    goal, normalized by 3*such matches (a KO comeback/brittleness proxy).

    Orders each match's goals by minute to find who scored first; for the team's
    matches where it conceded first, sums the points it ultimately took. 0.5
    pseudo-prior shrinkage damps the tiny (<=3 game) sample. NaN+imputed when no
    in-tournament data or the team was never behind. Diagnostic — registered
    DISABLED; promote only if its sign is non-perverse once R32+ add games."""
    year = _wc_year_for_asof(ctx.as_of)
    if year is None:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    gs = _intourn_goalscorers(ctx)
    if not len(gs) or "minute" not in gs.columns:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    long = _intourn_matches(ctx)
    if not len(long):
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    minute = pd.to_numeric(gs["minute"], errors="coerce")
    g = gs.assign(_min=minute).dropna(subset=["_min"])
    if not {"home_team", "away_team"}.issubset(g.columns):
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    # opening scorer per fixture (earliest minute)
    first = g.sort_values("_min").groupby(["date", "home_team", "away_team"]).first()
    # per-team: (points in matches conceded-first, count of such matches)
    num = {t: 0.0 for t in ctx.teams}
    den = {t: 0 for t in ctx.teams}
    # build a quick (date,home,away) -> (hs,as_) lookup from the long log
    res = ctx.results
    start = pd.Timestamp(config.WC_FIRST_MATCH[year])
    wc = res[(res["tournament"] == "FIFA World Cup") & (res["date"] >= start)]
    for (d, h, a), row in first.iterrows():
        scorer_team = row["team"]
        m = wc[(wc["date"] == d) & (wc["home_team"] == h) & (wc["away_team"] == a)]
        if not len(m):
            continue
        hs, as_ = int(m.iloc[0]["home_score"]), int(m.iloc[0]["away_score"])
        for team, gf, ga in ((h, hs, as_), (a, as_, hs)):
            if team not in num:
                continue
            conceded_first = (scorer_team != team)
            if not conceded_first:
                continue
            pts = 3.0 if gf > ga else (1.0 if gf == ga else 0.0)
            num[team] += pts
            den[team] += 1
    out = {}
    for t in ctx.teams:
        if den[t] == 0:
            out[t] = np.nan       # never trailed -> no resilience signal (imputed)
        else:
            # Beta-style shrink toward 0.5 with one pseudo-match
            out[t] = float((num[t] + 1.5) / (3.0 * (den[t] + 1)))
    return pd.Series(out)


# ---------------------------------------------------------------------------
# Round-9 builders (Agent-2 round-8 + OVERLOOKED structural factors)
#
# These are STRUCTURAL (computable before any tournament from the era-correct
# squad list + UEFA club-coefficient file), so unlike the in-tournament block
# they ARE populated in the 2018/2022 backtest snapshots and enter the backtest
# prior — the gate (mean_rps) actually measures whether they help. Each is
# toggleable; ones that worsen the gate are registered DISABLED.
#
# Motivation: the flat squad_club_coef (mean UEFA coef over all ~25 players)
# dilutes the two squad sub-units that matter most in KNOCKOUT football — the
# goalkeeper (the single most important player in a shootout / a tight 1-0) and
# the defensive spine ("defence wins knockouts"). A position-aware coefficient
# isolates that signal. squad_caps_concentration / squad_depth_caps probe
# star-dependency-vs-depth (proposed but never built since round 1).
# ---------------------------------------------------------------------------
def _squad_pos_club_coef(ctx: Context, positions: tuple[str, ...]) -> pd.Series:
    """Mean UEFA 5yr club coefficient of squad players in ``positions`` (era-
    correct). Clubs absent from the kassiesa ranking (Liga MX / Saudi / MLS /
    domestic-only) contribute 0 — the intended 'no elite-European exposure'
    signal. NaN (imputed) when the coefficient file or squad is missing."""
    from ..crawl.fetch_uefa_coef import norm_club
    year = _wc_year_for_asof(ctx.as_of)
    squads = _squads_for_asof(ctx)
    coef_all = _json_or_empty(config.INTERIM / "uefa_club_coef.json") or {}
    coefs = coef_all.get(str(year), {}) if isinstance(coef_all, dict) else {}
    if not coefs or not squads:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    out = {}
    for t in ctx.teams:
        players = squads.get(t, {}).get("players", [])
        vals = [coefs.get(norm_club(p["club_display"]), 0.0)
                for p in players
                if p.get("club_display") and p.get("pos") in positions]
        out[t] = float(np.mean(vals)) if vals else np.nan
    return pd.Series(out)


def _b_gk_club_coef(ctx: Context) -> pd.Series:
    """r-9-gk (overlooked, STRUCTURAL): mean UEFA club coefficient of the squad's
    GOALKEEPERS.

    The keeper is the single most decisive player in knockout football (the
    shootout, the tight 1-0). A side with a top-club #1 (e.g. a Champions-League
    GK) is materially safer in a single-leg tie than one with a domestic-league
    keeper, yet the flat squad_club_coef averages that away across 25 outfielders.
    Era-correct + leakage-safe (squad list fixed at tournament start, coef file
    is the season before)."""
    return _squad_pos_club_coef(ctx, ("GK",))


def _b_def_spine_club_coef(ctx: Context) -> pd.Series:
    """r-9-def-spine (overlooked, STRUCTURAL): mean UEFA club coefficient of the
    defensive spine (goalkeepers + defenders).

    'Defence wins knockouts': a back line + keeper drawn from elite European
    clubs concedes less under single-leg pressure. Distinct from the flat squad
    coefficient (which is dominated by the attacking/midfield mass) and from the
    in-tournament clean_sheet_rate (this is a pre-tournament structural prior,
    populated in the backtest)."""
    return _squad_pos_club_coef(ctx, ("GK", "DF"))


def _b_att_spine_club_coef(ctx: Context) -> pd.Series:
    """r-9-att-spine (STRUCTURAL, disabled diagnostic): mean UEFA club coefficient
    of the attacking unit (forwards). Registered for ablation; ~collinear with the
    flat squad coefficient for most sides."""
    return _squad_pos_club_coef(ctx, ("FW",))


def _b_squad_caps_concentration(ctx: Context) -> pd.Series:
    """r-9-conc (overlooked, STRUCTURAL): share of the squad's TOTAL caps held by
    its 3 most-capped players (star-dependency vs distributed experience).

    A spine whose experience is concentrated in a handful of veterans is more
    brittle to an injury/off-night/suspension than one with broadly-distributed
    caps. Proposed as 'top-3 share' since round 1 but never built; here it uses
    caps (available for every snapshot) instead of market value. NaN when the
    squad has <4 valued players. Expected sign is open — tested on the gate."""
    squads = _squads_for_asof(ctx)
    if not squads:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    out = {}
    for t in ctx.teams:
        caps = sorted((float(p["caps"]) for p in squads.get(t, {}).get("players", [])
                       if p.get("caps") is not None), reverse=True)
        tot = float(np.sum(caps))
        out[t] = float(np.sum(caps[:3]) / tot) if (len(caps) >= 4 and tot > 0) else np.nan
    return pd.Series(out)


def _b_squad_depth_caps(ctx: Context) -> pd.Series:
    """r-9-depth (overlooked, STRUCTURAL): mean caps of squad players ranked
    12-22 by caps (the bench/depth experience beyond the first-choice spine).

    squad_caps_top11 measures the STARTING spine; a deep tournament run needs
    experienced rotation/impact options for fatigue and three-games-in-a-week
    knockout football. This isolates the bench tier and is orthogonal to the
    top-11 mean. NaN when <22 valued players."""
    squads = _squads_for_asof(ctx)
    if not squads:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    out = {}
    for t in ctx.teams:
        caps = sorted((float(p["caps"]) for p in squads.get(t, {}).get("players", [])
                       if p.get("caps") is not None), reverse=True)
        bench = caps[11:22]
        out[t] = float(np.mean(bench)) if len(bench) >= 6 else np.nan
    return pd.Series(out)


# ---------------------------------------------------------------------------
# Round-10 builders (Agent-2 round-9 OVERLOOKED squad-ARCHITECTURE proposals)
#
# The round-9 lesson was decisive: adding squad-QUALITY columns is dead because
# Elo already prices "how good is this squad" through the prior (saturation wall).
# The remaining signal is in squad ARCHITECTURE — features two equally-rated
# squads differ on: tournament-tested cohesion, threat distribution, age balance,
# defensive-unit chemistry. These are STRUCTURAL (computable from the era-correct
# squad list BEFORE any tournament), so unlike the in-tournament block they ARE
# populated in the 2018/2022 backtest snapshots and enter the backtest prior —
# the gate (mean_rps) actually measures whether they help. Each is toggleable;
# ones that worsen the gate are registered DISABLED. (Career-goals + previous-
# edition squad files are 100%-covered and never used in rounds 1-9.)
# ---------------------------------------------------------------------------
WC_CONTINUITY_SPINE_N = 16   # the spine + key rotation we track for continuity


def _b_wc_squad_continuity(ctx: Context) -> pd.Series:
    """r-10-continuity (HIGH, STRUCTURAL): share of THIS edition's spine that
    played in the team's PREVIOUS World Cup squad.

    KO ties are won by composure under single-leg pressure (penalty-order
    discipline, game-state management, knowing a teammate's 88th-minute run); a
    squad whose core survived the LAST World Cup carries that shared scar tissue
    (Argentina 2022 -> 2026), whereas a rebuilt side of equal nominal quality is
    more brittle in its first deep run. This is ORTHOGONAL to total caps (a new
    100-cap player adds caps but zero shared-tournament chemistry) and to Elo (a
    freshly-rebuilt side can rate highly on friendlies).

    continuity = |current_spine_names INTERSECT previous_edition_full_squad| / N
    where the spine = the N=16 most-capped players this edition and the previous
    edition is resolved by _wc_year_for_asof -> squads_{prev}.json (2026 uses
    2022; 2022 uses 2018; 2018 has no 2014 file -> NaN+imputed there). Names match
    on the canonical `name` string shared across our own squad files.

    Leakage-safe: the previous-edition squad list is from a tournament that ENDED
    years before the current as_of; no future information."""
    year = _wc_year_for_asof(ctx.as_of)
    if year is None:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    cur = _squads_for_asof(ctx)
    prev_year = {2026: 2022, 2022: 2018}.get(int(year))
    if prev_year is None or not cur:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    prev = _json_or_empty(config.INTERIM / f"squads_{prev_year}.json") or {}
    if not prev:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    out = {}
    for t in ctx.teams:
        cur_players = cur.get(t, {}).get("players", [])
        prev_players = prev.get(t, {}).get("players", [])
        if not cur_players or not prev_players:
            out[t] = np.nan            # debutant / no previous-edition file
            continue
        # spine = N most-capped of the current squad (name set)
        ranked = sorted(cur_players, key=lambda p: (p.get("caps") or 0), reverse=True)
        spine = {p.get("name") for p in ranked[:WC_CONTINUITY_SPINE_N]
                 if p.get("name")}
        prev_names = {p.get("name") for p in prev_players if p.get("name")}
        if not spine:
            out[t] = np.nan
            continue
        out[t] = float(len(spine & prev_names) / float(len(spine)))
    return pd.Series(out)


def _b_returning_caps_share(ctx: Context) -> pd.Series:
    """r-10-continuity variant (STRUCTURAL, disabled diagnostic): caps-weighted
    continuity — sum of caps of returning spine players / total caps of the spine.

    A quality-weighted version of wc_squad_continuity that credits a returning
    100-cap veteran more than a returning fringe player. Registered DISABLED;
    kept for one-line revival / orientation test."""
    year = _wc_year_for_asof(ctx.as_of)
    if year is None:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    cur = _squads_for_asof(ctx)
    prev_year = {2026: 2022, 2022: 2018}.get(int(year))
    if prev_year is None or not cur:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    prev = _json_or_empty(config.INTERIM / f"squads_{prev_year}.json") or {}
    if not prev:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    out = {}
    for t in ctx.teams:
        cur_players = cur.get(t, {}).get("players", [])
        prev_players = prev.get(t, {}).get("players", [])
        if not cur_players or not prev_players:
            out[t] = np.nan
            continue
        ranked = sorted(cur_players, key=lambda p: (p.get("caps") or 0), reverse=True)
        spine = ranked[:WC_CONTINUITY_SPINE_N]
        prev_names = {p.get("name") for p in prev_players if p.get("name")}
        tot = float(sum((p.get("caps") or 0) for p in spine))
        ret = float(sum((p.get("caps") or 0) for p in spine
                        if p.get("name") in prev_names))
        out[t] = float(ret / tot) if tot > 0 else np.nan
    return pd.Series(out)


THREAT_GOALS_FLOOR = 20.0   # below this total squad-goal volume the ratio is noisy


def _b_threat_dispersion(ctx: Context) -> pd.Series:
    """r-10-threat (HIGH, STRUCTURAL): how DISTRIBUTED a squad's career goal
    threat is = 1 - (top-3 scorers' career goals / total squad career goals).

    Built from the per-player `goals` field (career international goals, 100%
    covered, NEVER used in rounds 1-9). KO ties punish single-point-of-failure
    attacks: a side whose goals funnel through one or two men (Argentina 223 with
    Messi-led top-3 share 0.75; Portugal 259, 0.72) can be man-marked / shut down
    on an off-night in a single leg, whereas a distributed squad (Spain 0.52,
    Germany 0.51) keeps multiple threats live into extra time. ORTHOGONAL to total
    squad QUALITY (Elo/value): two equally-valued squads can have opposite threat
    concentration. Distinct from the abandoned MONEY-concentration idea — this is
    realized GOAL production. Higher = more distributed = more KO-robust (expected
    small POSITIVE net_strength). The top-3 share is shrunk toward the cross-team
    mean with a small pseudo-count to damp low-goal squads. NaN+imputed when total
    squad career goals < THREAT_GOALS_FLOOR or no goals field."""
    squads = _squads_for_asof(ctx)
    if not squads:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    shares = {}
    for t in ctx.teams:
        goals = sorted((float(p.get("goals") or 0.0)
                        for p in squads.get(t, {}).get("players", [])), reverse=True)
        tot = float(np.sum(goals))
        if tot < THREAT_GOALS_FLOOR:
            shares[t] = np.nan
            continue
        shares[t] = float(np.sum(goals[:3]) / tot)   # top-3 concentration
    valid = [v for v in shares.values() if pd.notna(v)]
    if not valid:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    grand = float(np.mean(valid))
    PSEUDO = 30.0   # pseudo-goals of prior weight toward the cross-team mean share
    out = {}
    for t in ctx.teams:
        goals = sorted((float(p.get("goals") or 0.0)
                        for p in squads.get(t, {}).get("players", [])), reverse=True)
        tot = float(np.sum(goals))
        if pd.isna(shares[t]):
            out[t] = np.nan
            continue
        top3 = float(np.sum(goals[:3]))
        share = (top3 + grand * PSEUDO) / (tot + PSEUDO)   # shrunk top-3 share
        out[t] = float(1.0 - share)                         # dispersion
    return pd.Series(out)


def _b_threat_concentration(ctx: Context) -> pd.Series:
    """r-10-threat variant (STRUCTURAL, disabled diagnostic): the shrunk top-3
    career-goal SHARE itself (= 1 - threat_dispersion). Registered DISABLED so the
    orientation test can pick concentration (expected small NEGATIVE) over
    dispersion if the gate prefers it. One-line revival."""
    disp = _b_threat_dispersion(ctx)
    return 1.0 - disp


def _b_attack_depth_n(ctx: Context) -> pd.Series:
    """r-10-threat variant (STRUCTURAL, disabled diagnostic): count of squad
    players with >=10 career international goals (number of PROVEN scorers).

    A complementary count-based depth measure to the dispersion ratio: more proven
    finishers = more ways to win a tight KO tie. Registered DISABLED; ablation
    decides if it adds over threat_dispersion. NaN when no goals field."""
    squads = _squads_for_asof(ctx)
    if not squads:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    out = {}
    for t in ctx.teams:
        players = squads.get(t, {}).get("players", [])
        if not players:
            out[t] = np.nan
            continue
        out[t] = float(sum(1 for p in players if (p.get("goals") or 0) >= 10))
    return pd.Series(out)


def _b_squad_age_std(ctx: Context) -> pd.Series:
    """r-10-agestd (MEDIUM, STRUCTURAL): population standard deviation of squad
    age at the tournament — the SPREAD that mean age throws away.

    Two squads with identical mean age (say 27) differ sharply if one is a tight
    band of 25-29-year-olds all peaking (and tiring) together (cliff risk) versus
    a balanced 21-to-34 pyramid (fresh legs for fatigue rotation + veteran heads to
    close KO ties). A well-dispersed profile gives a manager genuine rotation over
    up to 7 games in ~30 days and hedges the 'golden generation declines at once'
    failure mode — a STRUCTURAL complement to elo_trend's results-decline. NaN when
    <15 valued ages. Sign open (likely small positive for moderate dispersion);
    tested on the gate."""
    squads = _squads_for_asof(ctx)
    if not squads:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    out = {}
    for t in ctx.teams:
        ages = [float(p["age_at_tournament"])
                for p in squads.get(t, {}).get("players", [])
                if p.get("age_at_tournament") is not None]
        out[t] = float(np.std(ages)) if len(ages) >= 15 else np.nan
    return pd.Series(out)


def _b_veteran_count(ctx: Context) -> pd.Series:
    """r-10-agestd variant (STRUCTURAL, disabled diagnostic): number of squad
    players aged >= 31 (the KO-closer / experienced-head tier). Registered
    DISABLED; pairs with age_std for ablation. NaN when no valued ages."""
    squads = _squads_for_asof(ctx)
    if not squads:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    out = {}
    for t in ctx.teams:
        ages = [p["age_at_tournament"] for p in squads.get(t, {}).get("players", [])
                if p.get("age_at_tournament") is not None]
        out[t] = float(sum(1 for a in ages if a >= 31)) if ages else np.nan
    return pd.Series(out)


def _b_def_unit_cohesion(ctx: Context) -> pd.Series:
    """r-10-defcohesion (MEDIUM, STRUCTURAL): max same-club count among the
    defensive unit (GK + defenders) — trained-together back-line automatisms.

    def_spine_club_coef measures the QUALITY of the defensive unit's clubs but
    treats a back line from 5 different elite clubs the same as 4 defenders from
    ONE elite club. A 1-0 KO win is built on defenders + keeper who defend as a
    unit without thinking (offside line, covering runs, set-piece marking); a
    same-club sub-unit imports those automatisms directly (England 4 Man-City-axis
    defenders, Spain/Germany 3). DEFENSIVE and KNOCKOUT-specific (tight, low-event
    games), and ORTHOGONAL to club QUALITY (you can have a high-coef but scattered
    back line). Counts players per club_display restricted to GK+DF, takes the max.
    NaN when <6 defensive players or no club info."""
    squads = _squads_for_asof(ctx)
    if not squads:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    out = {}
    for t in ctx.teams:
        defs = [p.get("club_display") for p in squads.get(t, {}).get("players", [])
                if p.get("pos") in ("GK", "DF") and p.get("club_display")]
        if len(defs) < 6:
            out[t] = np.nan
            continue
        counts = pd.Series(defs).value_counts()
        out[t] = float(counts.iloc[0]) if len(counts) else np.nan
    return pd.Series(out)


# ---------------------------------------------------------------------------
# Round-11 builders (Agent-2 round-10 OVERLOOKED PLAYER-LEVEL proposals)
#
# The round-9/10 lesson: TEAM-LEVEL and static-CAREER aggregates are dead on the
# gate because Elo already prices "how good is this squad" from the same results
# (saturation wall). The unmined frontier Agent-2 identified is the 29.7k-row
# goalscorers parquet (1998-2026, minute+penalty fields, 100% populated) read at
# the PLAYER level against the EXACT selected squad, plus position-aware squad
# construction. These are STRUCTURAL (computable before any tournament from the
# era-correct squad list + the historical goalscorers parquet), so unlike the
# in-tournament block they ARE populated 32/32 in the 2018 AND 2022 backtest
# snapshots and enter the backtest prior — the gate measures whether they help.
# Each is toggleable; ablation-failing ones are registered DISABLED.
# ---------------------------------------------------------------------------
ACTIVE_SCORER_WINDOW_DAYS = 730     # last 24 months of player goal output
_OPP_ELO_NORM = 2000.0              # opponent-Elo normaliser (strong side ~ weight 1)


def _player_goal_window(ctx: Context) -> pd.DataFrame:
    """Goalscorers rows in [as_of - 730d, as_of) with own goals dropped (cached)."""
    if hasattr(ctx, "_player_goal_window_cache"):
        return ctx._player_goal_window_cache
    from ..common.io import read_parquet as _rp
    empty = pd.DataFrame(columns=["date", "team", "scorer", "penalty"])
    try:
        gs = _rp("goalscorers", interim=True)
    except FileNotFoundError:
        ctx._player_goal_window_cache = empty
        return empty
    if gs is None or not len(gs):
        ctx._player_goal_window_cache = empty
        return empty
    cutoff = pd.Timestamp(ctx.as_of)
    start = cutoff - pd.Timedelta(days=ACTIVE_SCORER_WINDOW_DAYS)
    gs = gs[(gs["date"] >= start) & (gs["date"] < cutoff)]
    if "own_goal" in gs.columns:
        gs = gs[~gs["own_goal"].astype(bool)]
    ctx._player_goal_window_cache = gs
    return gs


def _b_active_scorer_form(ctx: Context) -> pd.Series:
    """r-11-scorerform (HIGH, STRUCTURAL): opponent-Elo-weighted goal output, over
    the last 24 months, of the EXACT selected squad — summed at the PLAYER level
    from the goalscorers parquet.

    team-level gf_rate_10 / opp_adjusted_gf measure how the ABSTRACT TEAM scored;
    they are blind to WHICH 26 players were actually selected and whether THOSE men
    are scoring NOW. Verified blind spot: the 2026-selected squads' player-level
    goal output over the last 24m is Argentina 29 and BRAZIL just 15 — vs Spain 49,
    Norway 47, Portugal 43, Germany 38. Brazil being the MODAL CHAMPION while its
    selected attackers have produced 15 goals in two years is exactly the kind of
    hole that loses low-event knockout ties (the marginal goal comes from whoever
    is hot). Because qualifying-path strength differs wildly by confederation (a
    raw count flatters Canada/New Zealand who pile up goals on weak opposition), we
    CONTROL for opponent quality: each goal is weighted by the opponent's pre-match
    Elo / 2000 via the engine's online (leakage-free) elo_matches join, so a goal
    vs a 2000-Elo side counts ~1 and a goal vs a 1400-Elo minnow counts ~0.7.

    active_scorer_form = sum over selected players p of (opp-Elo-weighted goals by
    p in the window). Names match on the canonical `name` string shared between
    squads_*.json and the goalscorers `scorer` field; unmatched names (keepers /
    non-scorers) correctly contribute 0. Era-correct squad per snapshot. Positive
    net_strength expected (more recent selected-scorer output = stronger attack).
    Correlates only ~0.49 w/ market value and ~0.12 w/ caps -> genuinely
    orthogonal. NaN+imputed only when no squad/goalscorer data for the snapshot."""
    year = _wc_year_for_asof(ctx.as_of)
    squads = _squads_for_asof(ctx)
    if year is None or not squads:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    window = _player_goal_window(ctx)
    if not len(window):
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    # opponent pre-match Elo for each (date, scoring team) — online, leakage-free
    em = ctx.get_elo_matches()
    opp = pd.concat([
        pd.DataFrame({"date": em["date"], "team": em["home_team"],
                      "opp_elo": em["elo_away_pre"]}),
        pd.DataFrame({"date": em["date"], "team": em["away_team"],
                      "opp_elo": em["elo_home_pre"]}),
    ], ignore_index=True)
    w = window.merge(opp, on=["date", "team"], how="left")
    med = float(w["opp_elo"].median()) if w["opp_elo"].notna().any() else _OPP_ELO_NORM
    w["weight"] = (w["opp_elo"].fillna(med) / _OPP_ELO_NORM)
    wsum = w.groupby("scorer")["weight"].sum()
    out = {}
    for t in ctx.teams:
        players = squads.get(t, {}).get("players", [])
        if not players:
            out[t] = np.nan
            continue
        names = [p.get("name") for p in players if p.get("name")]
        out[t] = float(sum(float(wsum.get(nm, 0.0)) for nm in names))
    return pd.Series(out)


def _b_active_scorer_form_raw(ctx: Context) -> pd.Series:
    """r-11-scorerform variant (STRUCTURAL, disabled diagnostic): the UN-weighted
    selected-squad goal count over the last 24m (no opponent-Elo control). Kept for
    ablation; the opponent-weighted version is the disciplined default because the
    raw count flatters weak-confederation goal-padders (Canada 2022=57, NZ=39)."""
    year = _wc_year_for_asof(ctx.as_of)
    squads = _squads_for_asof(ctx)
    if year is None or not squads:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    window = _player_goal_window(ctx)
    if not len(window):
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    gcount = window.groupby("scorer").size()
    out = {}
    for t in ctx.teams:
        players = squads.get(t, {}).get("players", [])
        if not players:
            out[t] = np.nan
            continue
        names = [p.get("name") for p in players if p.get("name")]
        out[t] = float(sum(int(gcount.get(nm, 0)) for nm in names))
    return pd.Series(out)


def _b_gk_settledness(ctx: Context) -> pd.Series:
    """r-11-gk (MEDIUM, STRUCTURAL): the established #1 goalkeeper's national-team
    EXPERIENCE = max caps among squad players with pos=='GK'.

    The keeper is the single most KO-decisive player (every shootout kick; a tight
    1-0 turns on one save). def_spine_club_coef captures the keeper's CLUB quality
    but averages him into 9 defenders and measures his EMPLOYER's coefficient, not
    whether the NATIONAL TEAM has a settled, battle-tested #1 versus a rotating /
    uncertain situation — orthogonal signals (a top-club keeper can be uncapped
    internationally; a domestic-league keeper can be a 100-cap institution). A
    high-caps #1 has lived through high-pressure internationals (the best proxy for
    shootout/KO composure). Verified 2026: Germany 124, England 84, Brazil 78,
    Norway 71, Argentina 59, Spain 58, Portugal 43, France 40 (a quiet soft spot
    for a co-favorite). log1p-damped (heavy tail). NEGATIVE def_weakness sign
    expected (more settled keeper -> fewer goals conceded). NaN when no capped GK."""
    squads = _squads_for_asof(ctx)
    if not squads:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    out = {}
    for t in ctx.teams:
        caps = [float(p["caps"]) for p in squads.get(t, {}).get("players", [])
                if p.get("pos") == "GK" and p.get("caps") is not None]
        out[t] = float(np.log1p(max(caps))) if caps else np.nan
    return pd.Series(out)


def _b_gk_caps_gap(ctx: Context) -> pd.Series:
    """r-11-gk variant (STRUCTURAL, disabled diagnostic): caps(#1 GK) - caps(#2 GK)
    — a CLEAR vs contested #1. Registered DISABLED; ablation only."""
    squads = _squads_for_asof(ctx)
    if not squads:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    out = {}
    for t in ctx.teams:
        caps = sorted((float(p["caps"]) for p in squads.get(t, {}).get("players", [])
                       if p.get("pos") == "GK" and p.get("caps") is not None),
                      reverse=True)
        out[t] = float(caps[0] - caps[1]) if len(caps) >= 2 else np.nan
    return pd.Series(out)


PEN_TAKER_MIN_GOALS = 2     # "proven" = >=2 converted competitive penalties


def _player_penalty_counts(ctx: Context) -> pd.Series:
    """Per-scorer count of converted penalties strictly before as_of (cached)."""
    if hasattr(ctx, "_player_pen_cache"):
        return ctx._player_pen_cache
    from ..common.io import read_parquet as _rp
    try:
        gs = _rp("goalscorers", interim=True)
    except FileNotFoundError:
        ctx._player_pen_cache = pd.Series(dtype=float)
        return ctx._player_pen_cache
    if gs is None or not len(gs) or "penalty" not in gs.columns:
        ctx._player_pen_cache = pd.Series(dtype=float)
        return ctx._player_pen_cache
    cutoff = pd.Timestamp(ctx.as_of)
    pen = gs[(gs["penalty"].astype(bool)) & (gs["date"] < cutoff)]
    if "own_goal" in pen.columns:
        pen = pen[~pen["own_goal"].astype(bool)]
    ctx._player_pen_cache = pen.groupby("scorer").size()
    return ctx._player_pen_cache


def _b_penalty_taker_depth(ctx: Context) -> pd.Series:
    """r-11-pendepth (MEDIUM, STRUCTURAL): number of selected-squad players with a
    proven multi-penalty career record (>=2 converted competitive penalties before
    as_of), from the never-used goalscorers penalty flag.

    shootout_rate_shrunk is a TEAM-LEVEL historical win rate (decays slowly,
    dominated by a handful of past shootouts) and says nothing about whether the
    CURRENT squad actually contains multiple proven converters — the thing that
    wins a 2026 shootout. A shootout needs 5 reliable takers under maximal
    pressure; the back half of the order is where teams crack. Verified 2026:
    Brazil/England/Germany/Portugal each have 2 proven takers; Argentina/Spain/
    France/Norway only 1 — relevant because Argentina's and Spain's modal deep runs
    are coin-flip-heavy. Positive net_strength expected (more proven takers ->
    deeper, lower-variance order). Also fed (separately, sim-only) into the shootout
    branch. Orthogonal to past shootout RESULTS (which conflate keeper, opponent,
    luck). NaN+imputed only when no squad/penalty data for the snapshot."""
    year = _wc_year_for_asof(ctx.as_of)
    squads = _squads_for_asof(ctx)
    if year is None or not squads:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    penc = _player_penalty_counts(ctx)
    if not len(penc):
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    out = {}
    for t in ctx.teams:
        players = squads.get(t, {}).get("players", [])
        if not players:
            out[t] = np.nan
            continue
        names = [p.get("name") for p in players if p.get("name")]
        out[t] = float(sum(1 for nm in names
                           if float(penc.get(nm, 0)) >= PEN_TAKER_MIN_GOALS))
    return pd.Series(out)


def _b_pen_specialist_max(ctx: Context) -> pd.Series:
    """r-11-pendepth variant (STRUCTURAL, disabled diagnostic): max career penalty
    count over the selected squad (presence of an elite specialist). DISABLED."""
    year = _wc_year_for_asof(ctx.as_of)
    squads = _squads_for_asof(ctx)
    if year is None or not squads:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    penc = _player_penalty_counts(ctx)
    if not len(penc):
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    out = {}
    for t in ctx.teams:
        players = squads.get(t, {}).get("players", [])
        names = [p.get("name") for p in players if p.get("name")]
        out[t] = float(max((penc.get(nm, 0) for nm in names), default=0)) if names else np.nan
    return pd.Series(out)


def _b_squad_shape_balance(ctx: Context) -> pd.Series:
    """r-11-shape (LOW, STRUCTURAL): positional distribution of squad experience =
    mean(caps | pos in {GK,DF}) - mean(caps | pos == FW).

    Two squads of identical Elo and value can be built completely differently: an
    attack-loaded selection (Portugal 2026 -24.8, England -18.7, Norway -19.6) vs a
    defensively-experienced one (Germany +20.6, Brazil +1.6). Deep KO runs over 7
    games reward squads whose experience is balanced across the pitch — the KO
    phase is decided by NOT conceding, so a callow defensive unit behind a stacked
    attack is the classic deep-run failure mode, while a defensively-experienced
    spine is the KO archetype (Italy 2006, France 2018). Distinct from total
    caps_top11 (LEVEL of experience) and def_spine_club_coef (CLUBS of the
    defenders): this is a CONTRAST that the ridge can sign whichever way actually
    predicts WC success. Positive = defensively-experienced tilt. NaN if either
    unit is empty. The most exploratory of the round-11 probes."""
    squads = _squads_for_asof(ctx)
    if not squads:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    out = {}
    for t in ctx.teams:
        players = squads.get(t, {}).get("players", [])
        defc = [float(p["caps"]) for p in players
                if p.get("pos") in ("GK", "DF") and p.get("caps") is not None]
        fwc = [float(p["caps"]) for p in players
               if p.get("pos") == "FW" and p.get("caps") is not None]
        out[t] = float(np.mean(defc) - np.mean(fwc)) if (defc and fwc) else np.nan
    return pd.Series(out)


# ---------------------------------------------------------------------------
# Round-12 builders (Agent-2 round-11 OVERLOOKED proposals): WHEN goals happen,
# WHERE games are played, and HOW a squad is wired — never how GOOD it is. The
# round-9/10/11 lesson is locked in: any feature that re-expresses squad QUALITY
# dies on the Elo-saturation wall. Each builder below is constructed to be
# orthogonal-to-Elo BY DESIGN (a venue/timing/structure signal, residualized
# against the rating where it risks correlation). All five are STRUCTURAL
# (computable before any tournament from results / goalscorers / era-correct
# squad files), so unlike the in-tournament block they ARE populated 32/32 in
# BOTH the 2018 & 2022 backtest snapshots and enter the backtest prior — the gate
# (mean_rps) actually measures whether they help. Each is toggleable; ablation-
# failing variants are registered DISABLED. (See round_12_agent1.json.)
# ---------------------------------------------------------------------------
NEUTRAL_FORM_WINDOW_DAYS = 365 * 8     # 8-year trailing window for neutral form
NEUTRAL_FORM_N0 = 8.0                  # shrink toward 0 with 8 pseudo neutral matches
_NEUTRAL_HOME_ADV = 60.0              # keep in sync with elo_engine.HOME_ADV


def _b_neutral_venue_form_resid(ctx: Context) -> pd.Series:
    """r-11-neutralvenue (HIGH, STRUCTURAL): Elo-residual points-per-game at
    NEUTRAL venues over the trailing 8 years — does a team OVER- or UNDER-perform
    its rating specifically when there is no home crowd?

    WC2026 is the most venue-asymmetric tournament ever: the three hosts
    (USA/MEX/CAN) play in front of home crowds while ALL 45 other teams play 100%
    of their matches at neutral sites. The Elo engine bakes in a flat +60 home
    term, so a team's neutral-venue Elo is an average, not a team-specific
    neutral-venue skill. This isolates the crowd-DEPENDENT giants (whose results
    inflate at home and sag at neutral sites) from the road warriors who travel.

    For each team, over results in [as_of-8y, as_of) with neutral==True: the
    actual 3-way result value (1/0.5/0) MINUS the Elo-expected result value
    (from the online pre-match rating diff with home_adv=0, leakage-free), shrunk
    toward 0 with pseudo-count n0=8. NaN+imputed for <8 neutral matches in window.
    Positive = travels well (France/Argentina); negative = crowd-dependent
    (England/Portugal/Germany). Orthogonal to quality by construction (residual,
    not raw ppg)."""
    em = ctx.get_elo_matches()
    if not len(em):
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    cutoff = pd.Timestamp(ctx.as_of)
    start = cutoff - pd.Timedelta(days=NEUTRAL_FORM_WINDOW_DAYS)
    neutral = em["neutral"].to_numpy(dtype=bool)
    in_win = (em["date"] >= start).to_numpy() & (em["date"] < cutoff).to_numpy()
    mask = neutral & in_win
    if not mask.any():
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    sub = em.loc[mask]
    # neutral venue -> no home advantage; expected result from the rating diff
    diff_h = sub["elo_home_pre"].to_numpy() - sub["elo_away_pre"].to_numpy()
    exp_h = 1.0 / (1.0 + 10.0 ** (-diff_h / 400.0))   # P(home win-equiv) ~ result value
    gd = sub["home_score"].to_numpy() - sub["away_score"].to_numpy()
    act_h = np.where(gd > 0, 1.0, np.where(gd == 0, 0.5, 0.0))
    home = pd.DataFrame({"team": sub["home_team"].to_numpy(),
                         "resid": act_h - exp_h})
    away = pd.DataFrame({"team": sub["away_team"].to_numpy(),
                         "resid": (1.0 - act_h) - (1.0 - exp_h)})
    long = pd.concat([home, away], ignore_index=True)
    agg = long.groupby("team")["resid"].agg(["sum", "count"])
    out = {}
    for t in ctx.teams:
        if t in agg.index and agg.loc[t, "count"] >= NEUTRAL_FORM_N0:
            s, n = float(agg.loc[t, "sum"]), float(agg.loc[t, "count"])
            out[t] = s / (n + NEUTRAL_FORM_N0)       # shrink toward 0
        else:
            out[t] = np.nan                           # too few neutral matches
    return pd.Series(out)


LATE_STRUCT_WINDOW_DAYS = 730   # trailing 24m for the structural late-goal split
LATE_STRUCT_N0 = 6.0            # shrink the per-match balance toward 0
_LATE_STRUCT_MINUTE = 75.0      # "late" = final 15' + stoppage


def _b_late_goal_balance_struct(ctx: Context) -> pd.Series:
    """r-11-lategoal-struct (HIGH, STRUCTURAL): trailing-24m (late goals scored -
    late goals conceded) / matches played, where late = minute >= 75.

    The registry's late_goal_balance is IN-TOURNAMENT ONLY (NaN in 2018/2022, so
    it never enters the gate) and is noisy live (3-4 games/team). This is its
    STRUCTURAL trailing-24m cousin — how a team's scorers and conceders behave in
    the final 15 minutes across two years of real football — built from the
    goalscorers parquet (100% minute coverage back to 1998). KO ties are decided
    in the last 15' + ET: a side that habitually scores late and does NOT concede
    late has the closing mentality / bench impact / fitness that converts KO leads
    and steals late equalizers; a fader is the classic deep-run choke.

    late_for = late non-own goals scored by the team; late_against = late non-own
    goals by the OPPONENT in fixtures the team played; matches = games in window.
    Shrunk toward 0 with a small pseudo-count. NaN+imputed for <8 matches in
    window. More orthogonal than scoring volume because it conditions on goal
    TIMING. Positive = elite closer (England/Argentina/France)."""
    from ..common.io import read_parquet as _rp
    cutoff = pd.Timestamp(ctx.as_of)
    start = cutoff - pd.Timedelta(days=LATE_STRUCT_WINDOW_DAYS)
    try:
        gs = _rp("goalscorers", interim=True)
    except FileNotFoundError:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    if gs is None or not len(gs) or "minute" not in gs.columns:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    gs = gs[(gs["date"] >= start) & (gs["date"] < cutoff)]
    if "own_goal" in gs.columns:
        gs = gs[~gs["own_goal"].astype(bool)]
    if not len(gs) or not {"home_team", "away_team"}.issubset(gs.columns):
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    minute = pd.to_numeric(gs["minute"], errors="coerce")
    late = gs[minute >= _LATE_STRUCT_MINUTE]
    late_for = late.groupby("team").size()
    conceder = np.where(late["team"].to_numpy() == late["home_team"].to_numpy(),
                        late["away_team"].to_numpy(), late["home_team"].to_numpy())
    late_against = pd.Series(conceder).value_counts()
    # matches played in window from results_raw (each match counts once per side)
    long = ctx.team_long()
    win_long = long[(long["date"] >= start) & (long["date"] < cutoff)]
    mp = win_long.groupby("team").size()
    out = {}
    for t in ctx.teams:
        n = float(mp.get(t, 0))
        if n < 8.0:
            out[t] = np.nan
            continue
        lf = float(late_for.get(t, 0))
        la = float(late_against.get(t, 0))
        out[t] = (lf - la) / (n + LATE_STRUCT_N0)    # shrink toward 0
    return pd.Series(out)


def _b_late_against_per_match(ctx: Context) -> pd.Series:
    """r-11-lategoal-struct variant (STRUCTURAL, disabled diagnostic): trailing-24m
    late goals CONCEDED per match (minute>=75), defensive-WEAKNESS signed (more =
    weaker). The orthogonal-to-attack half of the late-goal split (late fragility
    only). Registered DISABLED; ablation picks balance vs against-only."""
    from ..common.io import read_parquet as _rp
    cutoff = pd.Timestamp(ctx.as_of)
    start = cutoff - pd.Timedelta(days=LATE_STRUCT_WINDOW_DAYS)
    try:
        gs = _rp("goalscorers", interim=True)
    except FileNotFoundError:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    if gs is None or not len(gs) or "minute" not in gs.columns:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    gs = gs[(gs["date"] >= start) & (gs["date"] < cutoff)]
    if "own_goal" in gs.columns:
        gs = gs[~gs["own_goal"].astype(bool)]
    if not len(gs) or not {"home_team", "away_team"}.issubset(gs.columns):
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    minute = pd.to_numeric(gs["minute"], errors="coerce")
    late = gs[minute >= _LATE_STRUCT_MINUTE]
    conceder = np.where(late["team"].to_numpy() == late["home_team"].to_numpy(),
                        late["away_team"].to_numpy(), late["home_team"].to_numpy())
    late_against = pd.Series(conceder).value_counts()
    long = ctx.team_long()
    win_long = long[(long["date"] >= start) & (long["date"] < cutoff)]
    mp = win_long.groupby("team").size()
    out = {}
    for t in ctx.teams:
        n = float(mp.get(t, 0))
        if n < 8.0:
            out[t] = np.nan
            continue
        out[t] = float(late_against.get(t, 0)) / (n + LATE_STRUCT_N0)
    return pd.Series(out)


def _b_squad_club_axis(ctx: Context) -> pd.Series:
    """r-11-clubaxis (MEDIUM, STRUCTURAL): the single most-represented club's count
    across the ENTIRE squad (all positions) — whole-squad chemistry axis.

    def_unit_cohesion (round 10) counts the max same-club players among GK+DF only.
    But the chemistry that wins tight KO ties also lives in midfield and attack —
    the trained-together passing automatisms, pressing triggers, and off-the-ball
    runs of a whole-squad club bloc. A large bloc from one elite club arrives
    pre-wired (Spain 8 Barcelona, Germany 6 Bayern, Argentina 6 Atletico) whereas a
    maximally-fragmented squad (Mexico/Brazil ~20 distinct clubs) must manufacture
    chemistry. Orthogonal to club QUALITY (def_spine_club_coef) — you can have a
    high-coef but scattered squad. NaN when <15 players with club info."""
    squads = _squads_for_asof(ctx)
    if not squads:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    out = {}
    for t in ctx.teams:
        clubs = [p.get("club_display") for p in squads.get(t, {}).get("players", [])
                 if p.get("club_display")]
        if len(clubs) < 15:
            out[t] = np.nan
            continue
        counts = pd.Series(clubs).value_counts()
        out[t] = float(counts.iloc[0]) if len(counts) else np.nan
    return pd.Series(out)


def _b_squad_club_axis_share(ctx: Context) -> pd.Series:
    """r-11-clubaxis variant (STRUCTURAL, disabled diagnostic): the most-represented
    club's SHARE of the squad (max_count / n_players with club info). Normalizes
    out squad size. Registered DISABLED; ablation picks count vs share."""
    squads = _squads_for_asof(ctx)
    if not squads:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    out = {}
    for t in ctx.teams:
        clubs = [p.get("club_display") for p in squads.get(t, {}).get("players", [])
                 if p.get("club_display")]
        if len(clubs) < 15:
            out[t] = np.nan
            continue
        counts = pd.Series(clubs).value_counts()
        out[t] = float(counts.iloc[0] / len(clubs)) if len(counts) else np.nan
    return pd.Series(out)


def _spine_age_caps(ctx: Context) -> pd.DataFrame:
    """Per-team (spine_mean_age, spine_mean_caps) over the 11 most-capped players."""
    squads = _squads_for_asof(ctx)
    rows = {}
    for t in ctx.teams:
        players = [p for p in squads.get(t, {}).get("players", [])
                   if p.get("caps") is not None]
        if len(players) < 11:
            rows[t] = (np.nan, np.nan)
            continue
        ranked = sorted(players, key=lambda p: float(p["caps"]), reverse=True)[:11]
        ages = [p.get("age_at_tournament") for p in ranked
                if p.get("age_at_tournament") is not None]
        caps = [float(p["caps"]) for p in ranked]
        rows[t] = (float(np.mean(ages)) if ages else np.nan,
                   float(np.mean(caps)) if caps else np.nan)
    return pd.DataFrame(rows, index=["age", "caps"]).T


def _b_spine_age_cliff(ctx: Context) -> pd.Series:
    """r-11-agecliff (MEDIUM, STRUCTURAL): standardized interaction z(spine_age) *
    z(spine_caps) over the 11 most-capped players — old AND deeply-capped = cliff.

    squad_avg_age (level), pct_peak_age (share 24-29), and squad_age_std (spread)
    each miss the INTERACTION that predicts collapse: a spine simultaneously highly
    EXPERIENCED and OLD — a golden generation peaking now but at acute risk of
    fading across a 7-game month or being one tournament past its best. Elo is a
    current LEVEL; it cannot encode this demographic trajectory risk. Aging veteran
    cores (Argentina 31.4/85, Mexico 30.2/86) win on nous but fade in ET/back-to-
    back KO games; young-rising ones (Spain 27.2/47) have upside. High & positive =
    cliff risk -> expected NEGATIVE net_strength. NaN when <11 capped players.

    The z-scores are computed across the field within this snapshot (so it is a
    relative demographic position). Orthogonal to Elo LEVEL by construction."""
    sa = _spine_age_caps(ctx)
    age = pd.to_numeric(sa["age"], errors="coerce")
    caps = pd.to_numeric(sa["caps"], errors="coerce")
    if age.notna().sum() < 5 or age.std() < 1e-9 or caps.std() < 1e-9:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    z_age = (age - age.mean()) / age.std()
    z_caps = (caps - caps.mean()) / caps.std()
    inter = z_age * z_caps
    return pd.Series({t: float(inter.get(t)) if pd.notna(inter.get(t)) else np.nan
                      for t in ctx.teams})


def _b_spine_mean_age(ctx: Context) -> pd.Series:
    """r-11-agecliff variant (STRUCTURAL, disabled diagnostic): mean age of the 11
    most-capped players (a cleaner monotone version of the cliff interaction).
    Registered DISABLED; ablation falls back to this if the interaction is noisy."""
    sa = _spine_age_caps(ctx)
    age = pd.to_numeric(sa["age"], errors="coerce")
    return pd.Series({t: float(age.get(t)) if pd.notna(age.get(t)) else np.nan
                      for t in ctx.teams})


OPEN_PLAY_WINDOW_DAYS = 730    # trailing 24m
OPEN_PLAY_MIN_GOALS = 12       # below this total volume the ratio is noisy
OPEN_PLAY_PSEUDO = 10.0        # shrink toward the cross-team mean share


def _b_open_play_goal_share(ctx: Context) -> pd.Series:
    """r-11-openplay (LOW, STRUCTURAL): share of trailing-24m goals scored in OPEN
    PLAY (penalty==False) — structural reliance on open play vs the spot.

    penalty_taker_depth frames penalties as a shootout ASSET; this frames penalty
    RELIANCE as a knockout FRAGILITY. In the KO rounds referees call fewer soft
    penalties, opponents defend conservatively, and games tighten — a side that
    manufactured a chunk of its goals from the spot finds that well runs dry exactly
    when it matters. A side scoring overwhelmingly in open play has a more
    replicable KO threat. Verified 2026: Argentina 1.00, Norway 0.98, Spain 0.915,
    Brazil 0.81, Netherlands 0.83. Higher = more KO-robust attack. Shrunk toward the
    cross-team mean with a pseudo-count to damp low-volume sides. NaN when total
    non-own goals < 12. A SHARE (composition), orthogonal to volume/Elo."""
    from ..common.io import read_parquet as _rp
    cutoff = pd.Timestamp(ctx.as_of)
    start = cutoff - pd.Timedelta(days=OPEN_PLAY_WINDOW_DAYS)
    try:
        gs = _rp("goalscorers", interim=True)
    except FileNotFoundError:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    if gs is None or not len(gs) or "penalty" not in gs.columns:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    gs = gs[(gs["date"] >= start) & (gs["date"] < cutoff)]
    if "own_goal" in gs.columns:
        gs = gs[~gs["own_goal"].astype(bool)]
    if not len(gs):
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    is_open = ~gs["penalty"].astype(bool)
    tot = gs.groupby("team").size()
    opn = gs[is_open].groupby("team").size()
    # cross-team mean share over teams clearing the volume floor
    valid_teams = [t for t in tot.index if float(tot.get(t, 0)) >= OPEN_PLAY_MIN_GOALS]
    if not valid_teams:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    grand = float(np.mean([float(opn.get(t, 0)) / float(tot.get(t))
                           for t in valid_teams]))
    out = {}
    for t in ctx.teams:
        tt = float(tot.get(t, 0))
        if tt < OPEN_PLAY_MIN_GOALS:
            out[t] = np.nan
            continue
        op = float(opn.get(t, 0))
        out[t] = float((op + grand * OPEN_PLAY_PSEUDO) / (tt + OPEN_PLAY_PSEUDO))
    return pd.Series(out)


# ---------------------------------------------------------------------------
# Round-13 builders (Agent-2 round-12 OVERLOOKED GEOGRAPHY-OF-FATIGUE block):
# WHERE matches are physically played — travel distance, altitude, time-zone shift,
# and host-league acclimatization. Travel was dismissed in rounds 1-2 as "data not
# present", but results_raw carries city+country for 100% of rows since 1998. These
# are venue/geography signals ORTHOGONAL-TO-ELO by construction (how good a team is
# has nothing to do with how far it flies or how high it plays). They are STRUCTURAL
# (computable before any tournament): the backtest analog uses each team's trailing-
# 24m competitive AWAY-fixture travel/longitude dispersion (leakage-safe, populated
# 32/32 in 2018 & 2022 -> enters the gate), with a stark natural contrast (2018
# Russia: 11 cities, huge spans; 2022 Qatar: 5 cities in a 30km radius). The LIVE
# in-tournament variant uses the ACTUAL WC2026 fixture cities. Each toggleable;
# ablation-failing variants registered DISABLED. (See round_13_agent1.json.)
# ---------------------------------------------------------------------------
GEO_WINDOW_DAYS = 730          # trailing 24m for the structural travel/circadian analog
GEO_MIN_TRIPS = 3              # below this many located away trips -> NaN+imputed


def _team_away_country_log(ctx: Context) -> pd.DataFrame:
    """Per-team date-ordered log of the team's matches in the trailing 24m with the
    VENUE country resolved (for the structural travel/circadian analog), cached.

    Uses results_raw's country column (100% coverage). A team "travels" between the
    venue countries of its consecutive matches; intercontinental sides (CONMEBOL/
    AFC/CAF/OFC) rack up far more inter-country km than a compact-region UEFA side.
    Leakage-safe: only matches strictly in [as_of-730d, as_of)."""
    if hasattr(ctx, "_away_country_log_cache"):
        return ctx._away_country_log_cache
    r = ctx.results
    if "country" not in r.columns:
        ctx._away_country_log_cache = pd.DataFrame(columns=["date", "team", "country"])
        return ctx._away_country_log_cache
    cutoff = pd.Timestamp(ctx.as_of)
    start = cutoff - pd.Timedelta(days=GEO_WINDOW_DAYS)
    win = r[(r["date"] >= start) & (r["date"] < cutoff)]
    home = pd.DataFrame({"date": win["date"], "team": win["home_team"],
                         "country": win["country"]})
    away = pd.DataFrame({"date": win["date"], "team": win["away_team"],
                         "country": win["country"]})
    long = pd.concat([home, away], ignore_index=True).sort_values("date")
    ctx._away_country_log_cache = long
    return ctx._away_country_log_cache


def _b_venue_travel_load(ctx: Context) -> pd.Series:
    """r-12-travel-load (HIGH, STRUCTURAL): standardized trailing-24m mean great-
    circle km a team travels BETWEEN the venue countries of its consecutive matches.

    Repeated long-haul travel between fixtures degrades recovery / sleep / high-
    intensity output — a fatigue tax that bites hardest in tight KO ties decided in
    the final 15'/ET. A team that criss-crosses continents for its matches carries
    more accumulated travel load than one with a compact regional schedule. We sum
    haversine(centroid[country_i], centroid[country_{i+1}]) over consecutive matches
    in date order and divide by the number of trips (mean km/trip), then the column
    is z-scored downstream. STRUCTURAL -> the trailing-24m competitive schedule is a
    leakage-safe proxy for a team's habitual travel burden, populated in 2018/2022
    (the stark Russia-vs-Qatar host contrast plus per-team confederation spread).
    Higher = more travel-burdened (expected NEGATIVE net_strength). NaN+imputed
    below GEO_MIN_TRIPS located trips. Orthogonal to Elo (geography != quality)."""
    geo = config.country_geo()
    if not geo:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    long = _team_away_country_log(ctx)
    if not len(long):
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    out = {}
    for t in ctx.teams:
        seq = long.loc[long["team"] == t, "country"].tolist()
        pts = [geo[c] for c in seq if c in geo]
        if len(pts) < GEO_MIN_TRIPS + 1:
            out[t] = np.nan
            continue
        kms = [config.haversine_km(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
               for i in range(len(pts) - 1)]
        out[t] = float(np.mean(kms)) if kms else np.nan
    return pd.Series(out)


def _b_circadian_shift(ctx: Context) -> pd.Series:
    """r-12-circadian-shift (MEDIUM, STRUCTURAL): standardized trailing-24m mean
    EAST-WEST time-zone displacement between the venue countries of consecutive
    matches = mean over trips of |lon_{i+1} - lon_i| / 15 (degrees-per-hour).

    Distinct from total travel km: a north-south trip (Toronto->Mexico City) crosses
    ~no time zones, while an east-west one (Seattle->Miami, 3 zones) disrupts
    circadian rhythm — the part sports-science specifically links to impaired
    evening high-intensity output and slower recovery (~1 day per zone crossed).
    Higher = more circadian load (expected NEGATIVE net_strength). STRUCTURAL,
    leakage-safe (trailing-24m schedule longitudes). NaN+imputed below GEO_MIN_TRIPS
    located trips. Orthogonal to total km (DIRECTION, not distance) and altitude."""
    geo = config.country_geo()
    if not geo:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    long = _team_away_country_log(ctx)
    if not len(long):
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    out = {}
    for t in ctx.teams:
        seq = long.loc[long["team"] == t, "country"].tolist()
        lons = [geo[c][1] for c in seq if c in geo]
        if len(lons) < GEO_MIN_TRIPS + 1:
            out[t] = np.nan
            continue
        shifts = [abs(lons[i + 1] - lons[i]) / 15.0 for i in range(len(lons) - 1)]
        out[t] = float(np.mean(shifts)) if shifts else np.nan
    return pd.Series(out)


def _intourn_venue_cities(ctx: Context) -> pd.DataFrame:
    """This edition's played-fixture (date, team, city) log strictly < as_of, with
    the WC venue city resolved (for the LIVE travel/altitude analog), cached."""
    if hasattr(ctx, "_intourn_city_cache"):
        return ctx._intourn_city_cache
    empty = pd.DataFrame(columns=["date", "team", "city"])
    year = _wc_year_for_asof(ctx.as_of)
    if year is None or "city" not in ctx.results.columns:
        ctx._intourn_city_cache = empty
        return empty
    start = pd.Timestamp(config.WC_FIRST_MATCH[year])
    r = ctx.results[(ctx.results["tournament"] == "FIFA World Cup")
                    & (ctx.results["date"] >= start)]
    if not len(r):
        ctx._intourn_city_cache = empty
        return empty
    home = pd.DataFrame({"date": r["date"], "team": r["home_team"], "city": r["city"]})
    away = pd.DataFrame({"date": r["date"], "team": r["away_team"], "city": r["city"]})
    ctx._intourn_city_cache = pd.concat([home, away], ignore_index=True).sort_values("date")
    return ctx._intourn_city_cache


def _b_altitude_exposure(ctx: Context) -> pd.Series:
    """r-12-altitude (HIGH, LIVE/structural): number of this team's PLAYED WC matches
    so far at high-altitude venues (>=1500m: Mexico City 2240m, Guadalajara metro
    1566m).

    Altitude is the defining physiological storyline of WC2026 (Mexico City 2240m)
    and is absent from every prior feature. At altitude an unacclimatized sea-level
    side loses ~10-15% aerobic capacity and cannot sustain a press — exactly the KO
    demands. This is a per-team FIXTURE property: how many of the team's WC games are
    high-altitude. In 2018 (all Russian venues <600m) and 2022 (all Qatari venues
    sea-level) it is 0 for everyone -> a benign near-constant in the backtest (the
    gate cannot and should not reward it; it is a LIVE 2026 lever). The primary
    altitude effect is wired as a per-tie SIMULATOR multiplier (m-12), not this
    column. 0 (not NaN) when the edition's venues are all low / no WC matches yet."""
    year = _wc_year_for_asof(ctx.as_of)
    venues = config.wc_venue_geo().get(year, {}) if year is not None else {}
    if not venues:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    high = {c for c, (_, _, e) in venues.items() if e >= config.HIGH_ALTITUDE_M}
    long = _intourn_venue_cities(ctx)
    if not len(long):
        # pre-tournament/backtest: no played WC matches -> 0 high-altitude games
        return pd.Series(0.0, index=pd.Index(ctx.teams))
    out = {}
    for t in ctx.teams:
        cities = long.loc[long["team"] == t, "city"]
        out[t] = float(sum(1 for c in cities if c in high)) if len(cities) else 0.0
    return pd.Series(out)


# Confederations whose sides are broadly altitude-acclimatized (Andean CONMEBOL +
# CONCACAF/Mexico high-altitude leagues). Used by altitude_disadvantage and the
# simulator multiplier so a 2150-Elo Andean side is NOT penalised like a 2150-Elo
# sea-level European one at 2240m.
ALTITUDE_NATIVE_TEAMS = {
    "Mexico", "Bolivia", "Ecuador", "Colombia", "Peru", "Costa Rica", "Guatemala",
    "Honduras", "El Salvador",
}


def _b_altitude_disadvantage(ctx: Context) -> pd.Series:
    """r-12-altitude (LIVE): altitude_exposure interacted with a NON-acclimatization
    flag = n_high_alt_matches * (1 - acclimatized), where acclimatized teams (Andean
    CONMEBOL / CONCACAF-Mexico, OR >=3 squad players at high-altitude clubs) take ~0.

    This is the signed altitude PENALTY: only unacclimatized sea-level sides playing
    at altitude carry it. Like altitude_exposure it is 0 for all 2018/2022 teams
    (low-altitude hosts) -> a benign backtest near-constant. Primarily fed to the
    per-tie simulator multiplier (m-12); kept as a column for transparency. 0 (not
    NaN) when low-altitude edition / no high-altitude games."""
    exp = _b_altitude_exposure(ctx)
    if exp.isna().all():
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    out = {}
    for t in ctx.teams:
        e = exp.get(t, 0.0)
        if pd.isna(e):
            out[t] = np.nan
            continue
        acclim = 1.0 if t in ALTITUDE_NATIVE_TEAMS else 0.0
        out[t] = float(e) * (1.0 - acclim)
    return pd.Series(out)


# Host-nation domestic-league club tokens per edition, for host_league_acclim. Only
# the host league(s) need listing; membership is matched on the squad club_display
# (substring-normalized). Lists are public + static -> hardcoded (offline-safe).
# 2026: MLS (US/Canada) + Liga MX (Mexico) + Canadian Premier League.
HOST_LEAGUE_CLUBS = {
    2018: {  # Russian Premier League (the 2018 host) — club_display tokens
        "Zenit", "Spartak Moscow", "CSKA Moscow", "Lokomotiv Moscow", "Dynamo Moscow",
        "Krasnodar", "Rubin Kazan", "Rostov", "Akhmat Grozny", "Ural", "Arsenal Tula",
        "Anzhi", "Ufa", "Amkar", "Krylia Sovetov", "Yenisey", "Orenburg",
        "Dinamo Moscow", "FC Rostov", "FC Krasnodar", "FK Rostov",
    },
    2022: {  # Qatar Stars League (the 2022 host)
        "Al Sadd", "Al Duhail", "Al Rayyan", "Al Gharafa", "Al Arabi", "Al Wakrah",
        "Al-Sadd", "Al-Duhail", "Al-Rayyan", "Al-Gharafa", "Al-Arabi", "Al-Wakrah",
        "Qatar SC", "Al Khor", "Umm Salal", "Al Ahli Doha", "Al Markhiya",
        "Al-Khor", "Al Shamal", "Muaither",
    },
    2026: {  # MLS + Liga MX + Canadian Premier League (the 2026 hosts)
        # MLS
        "LA Galaxy", "Los Angeles FC", "LAFC", "Inter Miami", "Atlanta United",
        "Seattle Sounders", "Portland Timbers", "New York City FC", "New York Red Bulls",
        "Toronto FC", "CF Montréal", "Vancouver Whitecaps", "Columbus Crew",
        "Philadelphia Union", "FC Cincinnati", "Nashville SC", "Austin FC",
        "FC Dallas", "Houston Dynamo", "Sporting Kansas City", "Minnesota United",
        "Colorado Rapids", "Real Salt Lake", "San Jose Earthquakes", "Orlando City",
        "D.C. United", "New England Revolution", "Chicago Fire", "St. Louis City",
        "Charlotte FC", "San Diego FC",
        # Liga MX
        "Club América", "América", "Guadalajara", "Chivas", "Cruz Azul", "Pumas UNAM",
        "Pumas", "Tigres UANL", "Tigres", "Monterrey", "Toluca", "León", "Santos Laguna",
        "Pachuca", "Atlas", "Necaxa", "Querétaro", "Puebla", "Mazatlán", "Tijuana",
        "Club Tijuana", "Juárez", "FC Juárez", "Atlético San Luis", "San Luis",
        # Canadian Premier League
        "Forge FC", "Cavalry FC", "Pacific FC", "York United", "Valour FC",
        "Atlético Ottawa", "HFX Wanderers", "Vancouver FC",
    },
}


def _norm_token(s: str) -> str:
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def _b_host_league_acclim(ctx: Context) -> pd.Series:
    """r-12-host-league-acclim (HIGH, STRUCTURAL): count of squad players based in
    the HOST nation(s)' domestic league(s).

    Every prior squad-club feature measured club QUALITY or CHEMISTRY, never WHERE
    the players already live — i.e. who is pre-acclimatized to the host country's
    heat/humidity, altitude (several Liga MX clubs are at 1500m+), domestic travel,
    match balls and refereeing. A side with a large host-league contingent (verified:
    Mexico ~12/26, USA ~7, Canada ~5; European powers 0) starts the tournament with
    zero adaptation cost. STRUCTURAL + era-correct (squads_{year}.json). Positive
    net_strength expected (more host-league players -> better adapted). The host is
    correctly the outlier. NaN+imputed only when no squad data. Token-matched on the
    normalized club_display against the edition's host-league club set."""
    year = _wc_year_for_asof(ctx.as_of)
    squads = _squads_for_asof(ctx)
    if year is None or not squads:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    clubs = HOST_LEAGUE_CLUBS.get(int(year), set())
    if not clubs:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    norm_clubs = {_norm_token(c) for c in clubs}
    out = {}
    for t in ctx.teams:
        players = squads.get(t, {}).get("players", [])
        if not players:
            out[t] = np.nan
            continue
        cd = [p.get("club_display") for p in players if p.get("club_display")]
        out[t] = float(sum(1 for c in cd if _norm_token(c) in norm_clubs))
    return pd.Series(out)


def _b_host_league_acclim_share(ctx: Context) -> pd.Series:
    """r-12-host-league-acclim variant (STRUCTURAL, disabled diagnostic): host-league
    players as a SHARE of the squad. Registered DISABLED; ablation picks count vs
    share."""
    year = _wc_year_for_asof(ctx.as_of)
    squads = _squads_for_asof(ctx)
    if year is None or not squads:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    clubs = HOST_LEAGUE_CLUBS.get(int(year), set())
    if not clubs:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    norm_clubs = {_norm_token(c) for c in clubs}
    out = {}
    for t in ctx.teams:
        players = squads.get(t, {}).get("players", [])
        cd = [p.get("club_display") for p in players if p.get("club_display")]
        if not cd:
            out[t] = np.nan
            continue
        out[t] = float(sum(1 for c in cd if _norm_token(c) in norm_clubs) / len(cd))
    return pd.Series(out)


# ---------------------------------------------------------------------------
# Round-9: injury / availability degrade (Agent-2 round-8 MEDIUM, LIVE-only).
# A small hand-maintained injuries_2026.json lists pre-tournament/in-tournament
# confirmed absentees per team. We compute an availability_index in [0,1] that
# is exposed as a feature AND consumed by strength.py to multiply the squad-
# derived prior columns (market value, club coef) DOWN for injury-hit sides.
# Gated to the LIVE 2026 snapshot (no such file for 2018/2022 -> NaN+imputed ->
# zero backtest impact). The factor the parameters otherwise cannot see.
# ---------------------------------------------------------------------------
def _b_availability_index(ctx: Context) -> pd.Series:
    """r-9-injury (Agent-2 round-8 MEDIUM): 1 - sum(value_weight of ruled-out key
    players), floored at 0.6.

    Reads data/interim/injuries_<year>.json (hand-maintained from the public
    ESPN tracker / squad pages), a map team -> [{player, weight}] where weight is
    the player's approximate share of the team's quality (0..1, e.g. an undroppable
    star ~0.10-0.14). availability = clip(1 - 0.5*sum(weight), 0.6, 1.0). 1.0 when
    no injuries listed (or no file). Strictly a pre-as_of public-information signal
    applied ONLY to the live snapshot."""
    year = _wc_year_for_asof(ctx.as_of)
    if year is None:
        return pd.Series(np.nan, index=pd.Index(ctx.teams))
    data = _json_or_empty(config.INTERIM / f"injuries_{year}.json") or {}
    if not data:
        # no injury file for this snapshot (e.g. backtests) -> neutral 1.0 so the
        # multiplier is a no-op; imputed flag stays 0 (it is a real value).
        return pd.Series(1.0, index=pd.Index(ctx.teams))
    out = {}
    for t in ctx.teams:
        recs = data.get(t, []) or []
        w = float(sum(float(r.get("weight", 0.0)) for r in recs))
        out[t] = float(np.clip(1.0 - 0.5 * w, 0.6, 1.0))
    return pd.Series(out)


# ---------------------------------------------------------------------------
# Registration (order = column order in the team feature table)
# ---------------------------------------------------------------------------
register(FeatureSpec("elo", _b_elo, description="pre-as_of Elo rating (online, leakage-free)"))
register(FeatureSpec("form_ppg_10", _b_form_ppg_10, description="points/game over last 10 matches"))
register(FeatureSpec("form_ppg_comp_10", _b_form_ppg_comp_10, description="points/game last 10 competitive"))
register(FeatureSpec("gf_rate_10", _b_gf_rate_10, description="goals for /match, last 10"))
register(FeatureSpec("ga_rate_10", _b_ga_rate_10, description="goals against /match, last 10"))
register(FeatureSpec("matches_24m", _b_matches_24m, description="matches played in last 24 months"))
register(FeatureSpec("days_since_last", _b_days_since_last, description="days since last match"))
register(FeatureSpec("is_host", _b_is_host, description="tournament host flag"))
register(FeatureSpec("confed", _b_confed, numeric=False, description="confederation"))

# Enrichment crawled in 2026 — describes the CURRENT squads/coaches only, so it
# must not flow into 2018/2022 backtest snapshots (would be future information).
_ENRICH_VALID_FROM = "2025-06-01"
# p-1-01: market value is now era-correct PER SNAPSHOT (saison_id pages for
# 2018/2022), so the validity gate is gone — the builder itself selects the
# right era file and returns NaN for non-tournament cutoffs.
register(FeatureSpec("market_value_eur_m", _b_market_value, proposal_id="p-1-01",
                     description="squad market value EUR m (era-correct per snapshot)"))
register(FeatureSpec("squad_avg_age", _b_squad_age, min_valid_asof=_ENRICH_VALID_FROM,
                     description="Transfermarkt squad average age"))
register(FeatureSpec("coach_wc_experience", _b_coach_wc_exp, min_valid_asof=_ENRICH_VALID_FROM,
                     description="coach has World Cup experience (wiki resume)"))
register(FeatureSpec("coach_major_experience", _b_coach_major_exp, min_valid_asof=_ENRICH_VALID_FROM,
                     description="coach has major-tournament experience"))
# superseded by n_players_ucl_qf (p-1-04): near-degenerate 2-club feature
register(FeatureSpec("ucl_finalists_2024_25", _b_ucl_finalists, enabled=False,
                     min_valid_asof=_ENRICH_VALID_FROM,
                     description="players in the 2024/2025 UCL finals by nationality (disabled r2)"))

# --- round 2 (Agent-2 proposals) ------------------------------------------
# p-2-01: the WC-pedigree trio is SUPERSEDED by wc_pedigree_decayed (single
# recency-weighted term). Kept registered+disabled for one-line revert; columns
# no longer flow into the prior (the wc_deep_runs +0.13 Brazil artifact is gone).
register(FeatureSpec("wc_ppg_shrunk", _b_wc_ppg_shrunk, enabled=False, proposal_id="p-1-02",
                     description="WC-finals PPG since 1998, shrunk (disabled r3: -> wc_pedigree_decayed)"))
register(FeatureSpec("wc_matches_since98", _b_wc_matches_since98, enabled=False, proposal_id="p-1-02",
                     description="WC-finals matches since 1998 (disabled r3: -> wc_pedigree_decayed)"))
register(FeatureSpec("wc_deep_runs", _b_wc_deep_runs, enabled=False, proposal_id="p-1-02",
                     description="editions with >=5 matches (disabled r3: Brazil artifact -> wc_pedigree_decayed)"))
register(FeatureSpec("squad_caps_top11", _b_squad_caps_top11, proposal_id="p-1-03",
                     description="mean caps of 11 most-capped squad players (wiki squads)"))
register(FeatureSpec("squad_total_caps", _b_squad_total_caps, enabled=False, proposal_id="p-1-03",
                     description="sum of squad caps (disabled: ~collinear with top11)"))
register(FeatureSpec("pct_peak_age", _b_pct_peak_age, proposal_id="p-1-03",
                     description="share of squad aged 24-29 at tournament start"))
register(FeatureSpec("n_players_ucl_qf", _b_n_players_ucl_qf, proposal_id="p-1-04",
                     description="squad players at UCL-QF clubs of the season pre-tournament"))
register(FeatureSpec("shootout_rate_shrunk", _b_shootout_rate, proposal_id="p-1-05",
                     description="Beta(5,5)-shrunk shootout win rate (simulator KO input)"))
register(FeatureSpec("form_vs_elo_10", _b_form_vs_elo_10, proposal_id="p-1-06",
                     description="mean actual-vs-Elo-expected score, last 10 (SoS-corrected form)"))

# --- round 3 (Agent-2 proposals p-2-01..p-2-03) ---------------------------
register(FeatureSpec("wc_pedigree_decayed", _b_wc_pedigree_decayed, proposal_id="p-2-01",
                     description="single recency-weighted WC-finals over-performance (decay 0.15/yr, n0=8)"))
register(FeatureSpec("squad_club_coef", _b_squad_club_coef, proposal_id="p-2-02",
                     description="mean UEFA 5yr club coefficient of squad players (elite-club exposure)"))
register(FeatureSpec("squad_club_coef_top11", _b_squad_club_coef_top11, enabled=False, proposal_id="p-2-02",
                     description="mean UEFA coef of 11 highest-coef players (disabled: ~collinear w/ mean)"))
register(FeatureSpec("elo_trend_48m", _b_elo_trend_48m, proposal_id="p-2-03",
                     description="current Elo minus Elo ~48 months ago (rising vs fading)"))
register(FeatureSpec("elo_peak_gap", _b_elo_peak_gap, enabled=False, proposal_id="p-2-03",
                     description="max Elo over prior ~96m minus current (below-peak decline; disabled)"))

# --- round 6: IN-TOURNAMENT live stats (knockout-prediction phase) ---------
# NaN (imputed) for any snapshot with no WC matches before as_of -> zero effect
# on the 2018/2022 backtest; they only move the LIVE 2026 knockout prediction.
register(FeatureSpec("tourn_ppg", _b_tourn_ppg, proposal_id="r-6-form",
                     description="points/game IN the current World Cup so far (live form)"))
register(FeatureSpec("tourn_gf_pg", _b_tourn_gf_pg, proposal_id="r-6-form",
                     description="goals for /game in the current WC so far (live attack)"))
register(FeatureSpec("tourn_ga_pg", _b_tourn_ga_pg, proposal_id="r-6-form",
                     description="goals against /game in the current WC so far (live defense)"))
register(FeatureSpec("tourn_momentum", _b_tourn_momentum, proposal_id="r-6-momentum",
                     description="recency-weighted in-tournament goal diff/game (rounding into form)"))
register(FeatureSpec("tourn_sos_faced", _b_tourn_sos_faced, proposal_id="r-6-sos",
                     description="mean opponent pre-match Elo faced in the current WC (schedule strength)"))
register(FeatureSpec("rest_days_pre_ko", _b_rest_days_before_ko, proposal_id="r-6-rest",
                     description="days since the team's last played WC match (rest/fatigue)"))
register(FeatureSpec("tourn_matches_played", _b_tourn_matches_played, proposal_id="r-6-reach",
                     description="matches played in the current WC (reach/accumulated load)"))
register(FeatureSpec("top_scorer_goals", _b_top_scorer_goals, proposal_id="r-6-player",
                     description="goals by the team's top scorer in the current WC (player threat)"))
register(FeatureSpec("distinct_scorers", _b_distinct_scorers, proposal_id="r-6-player",
                     description="distinct goalscorers for the team in the current WC (attacking depth)"))

# --- round 7: orthogonal KO-specific stats (Agent-2 round-6 proposals) ------
# In-tournament, strictly < as_of; fully imputed (constant) in 2018/2022 -> zero
# backtest-gate impact; they only move the LIVE 2026 knockout prediction.
register(FeatureSpec("scorer_concentration", _b_scorer_concentration, proposal_id="r-7-conc",
                     description="top scorer's share of in-tournament goals (KO one-man-attack fragility)"))
register(FeatureSpec("scorer_herfindahl", _b_scorer_herfindahl, enabled=False, proposal_id="r-7-conc",
                     description="Herfindahl scorer-depth index (disabled: ~collinear w/ concentration)"))
register(FeatureSpec("late_goal_balance", _b_late_goal_balance, proposal_id="r-7-late",
                     description="(late goals for - against)/match, minute>=75 (KO closing strength)"))
register(FeatureSpec("clean_sheet_rate", _b_clean_sheet_rate, proposal_id="r-7-def",
                     description="share of in-tournament matches with 0 conceded (KO defensive solidity)"))
register(FeatureSpec("momentum_resid", _b_momentum_resid, enabled=False, proposal_id="r-7-momresid",
                     description="in-tournament momentum residualized vs Elo (over/under-perf surprise; disabled)"))
register(FeatureSpec("n_intourn_pen_scorers", _b_n_intourn_pen_scorers, proposal_id="r-7-pen",
                     description="distinct in-game penalty scorers this WC (shootout-nerve proxy; sim-only)"))

# --- round 8: opponent-adjusted in-tournament residuals (Agent-2 r7 proposals) -
# opp_adjusted_gf/ga REPLACE the raw tourn_gf_pg/tourn_ga_pg in the prior (the
# raw rates stay as registered diagnostics). They subtract the DC model's
# expected goals per fixture, so running up a score on a weak opponent no longer
# flatters a team. NaN+imputed in 2018/2022 (no in-tournament DC residuals) ->
# zero backtest impact; toggleable.
register(FeatureSpec("opp_adjusted_gf", _b_opp_adjusted_gf, proposal_id="r-8-oppadj",
                     description="mean (actual gf - DC expected gf) in the current WC (opp-adjusted attack)"))
register(FeatureSpec("opp_adjusted_ga", _b_opp_adjusted_ga, proposal_id="r-8-oppadj",
                     description="mean (actual ga - DC expected ga) in the current WC (opp-adjusted def-weakness)"))
register(FeatureSpec("comeback_resilience", _b_comeback_resilience, enabled=False, proposal_id="r-8-resil",
                     description="points won when conceding first / 3*such matches (KO resilience; disabled diagnostic)"))

# --- round 9: OVERLOOKED STRUCTURAL squad sub-unit quality + injury degrade ---
# Position-aware UEFA club coefficient (GK / defensive spine) — STRUCTURAL, so
# populated in the 2018/2022 backtest snapshots and entering the backtest prior
# (the gate measures them). def_spine_club_coef REPLACES the flat squad_club_coef
# in the prior (round-9 ablation: replacing flat->def_spine IMPROVES the
# deterministic match-level mean_rps gate 0.21070 -> 0.21066). gk_club_coef added
# no further value on top of def_spine (collinear) and the att-spine / caps
# concentration / depth variants regressed or were dropped -> all registered
# DISABLED. See reports/rounds/round_09_agent1.json.
register(FeatureSpec("gk_club_coef", _b_gk_club_coef, enabled=False, proposal_id="r-9-gk",
                     description="mean UEFA club coef of squad goalkeepers (disabled: no gate value over def_spine)"))
register(FeatureSpec("def_spine_club_coef", _b_def_spine_club_coef, proposal_id="r-9-def-spine",
                     description="mean UEFA club coef of GK+DF (defensive-spine quality; replaces flat coef in prior)"))
register(FeatureSpec("att_spine_club_coef", _b_att_spine_club_coef, enabled=False, proposal_id="r-9-att-spine",
                     description="mean UEFA club coef of forwards (disabled: ~collinear with flat coef)"))
register(FeatureSpec("squad_caps_concentration", _b_squad_caps_concentration, enabled=False, proposal_id="r-9-conc",
                     description="top-3 capped players' share of squad caps (star-dependency; disabled after ablation)"))
register(FeatureSpec("squad_depth_caps", _b_squad_depth_caps, enabled=False, proposal_id="r-9-depth",
                     description="mean caps of squad players 12-22 (bench depth; disabled after ablation)"))

# --- round 10: OVERLOOKED squad-ARCHITECTURE (Agent-2 round-9 proposals) ------
# STRUCTURAL (era-correct squad files) -> populated in 2018/2022 backtests and
# entering the gate. wc_squad_continuity is computable on 2022 (needs the 2018
# prior-edition file: 24/32 teams) but NOT 2018 (no 2014 file -> NaN there, a
# PARTIAL but meaningful backtest). The threat/age/cohesion features are fully
# backtestable on both editions. Each toggleable; ablation-failing variants are
# registered DISABLED. Final enabled set decided by one-at-a-time gate ablation
# below (see reports/rounds/round_10_agent1.json).
register(FeatureSpec("wc_squad_continuity", _b_wc_squad_continuity, proposal_id="r-10-continuity",
                     description="share of the 16-player spine returning from the team's previous WC squad (tournament-tested cohesion)"))
register(FeatureSpec("returning_caps_share", _b_returning_caps_share, enabled=False, proposal_id="r-10-continuity",
                     description="caps-weighted continuity: returning-spine caps / spine caps (disabled diagnostic / orientation test)"))
register(FeatureSpec("threat_dispersion", _b_threat_dispersion, proposal_id="r-10-threat",
                     description="1 - shrunk top-3 career-goal share (distributed attack = KO-robust; from never-used goals field)"))
register(FeatureSpec("threat_concentration", _b_threat_concentration, enabled=False, proposal_id="r-10-threat",
                     description="shrunk top-3 career-goal share (= 1 - dispersion; disabled orientation test)"))
register(FeatureSpec("attack_depth_n", _b_attack_depth_n, enabled=False, proposal_id="r-10-threat",
                     description="count of squad players with >=10 career intl goals (proven scorers; disabled diagnostic)"))
register(FeatureSpec("squad_age_std", _b_squad_age_std, proposal_id="r-10-agestd",
                     description="population std of squad age at tournament (age-balance / rotation hedge)"))
register(FeatureSpec("veteran_count", _b_veteran_count, enabled=False, proposal_id="r-10-agestd",
                     description="count of squad players aged >=31 (KO-closer tier; disabled diagnostic)"))
register(FeatureSpec("def_unit_cohesion", _b_def_unit_cohesion, proposal_id="r-10-defcohesion",
                     description="max same-club count among GK+DF (trained-together back-line automatisms)"))

# --- round 11: OVERLOOKED PLAYER-LEVEL signal (Agent-2 round-10 proposals) -----
# STRUCTURAL (era-correct squad files + the historical goalscorers parquet) ->
# populated 32/32 in BOTH 2018 & 2022 backtests and entering the gate. These mine
# the 29.7k-row goalscorers parquet at the PLAYER level against the EXACT selected
# squad (active_scorer_form, penalty_taker_depth) + position-aware construction
# (gk_settledness, squad_shape_balance) — information the team-level Elo/value/caps
# aggregates literally cannot see (they average over the 26 individuals). Each
# toggleable; ablation-failing variants registered DISABLED. Final enabled-in-prior
# set decided by one-at-a-time gate ablation (see reports/rounds/round_11_agent1.json).
register(FeatureSpec("active_scorer_form", _b_active_scorer_form, proposal_id="r-11-scorerform",
                     description="opp-Elo-weighted last-24m goal output of the EXACT selected squad (player-level, from goalscorers parquet)"))
register(FeatureSpec("active_scorer_form_raw", _b_active_scorer_form_raw, enabled=False, proposal_id="r-11-scorerform",
                     description="un-weighted selected-squad last-24m goal count (disabled diagnostic: flatters weak-confed padders)"))
register(FeatureSpec("gk_settledness", _b_gk_settledness, proposal_id="r-11-gk",
                     description="log1p max caps of squad GK (established #1 national-team experience; KO/shootout composure)"))
register(FeatureSpec("gk_caps_gap", _b_gk_caps_gap, enabled=False, proposal_id="r-11-gk",
                     description="caps(#1 GK) - caps(#2 GK) (clear vs contested #1; disabled diagnostic)"))
register(FeatureSpec("penalty_taker_depth", _b_penalty_taker_depth, proposal_id="r-11-pendepth",
                     description="count of selected players with >=2 career penalties (proven shootout takers; from penalty flag)"))
register(FeatureSpec("pen_specialist_max", _b_pen_specialist_max, enabled=False, proposal_id="r-11-pendepth",
                     description="max career penalty count over the squad (elite specialist presence; disabled diagnostic)"))
register(FeatureSpec("squad_shape_balance", _b_squad_shape_balance, proposal_id="r-11-shape",
                     description="mean caps(GK,DF) - mean caps(FW) (positional experience distribution; KO archetype contrast)"))

# --- round 12: OVERLOOKED venue/timing/chemistry signal (Agent-2 round-11) -----
# WHEN goals happen (late_goal_balance_struct, open_play_goal_share), WHERE games
# are played (neutral_venue_form_resid), and HOW a squad is wired (squad_club_axis,
# spine_age_cliff) — orthogonal-to-Elo BY DESIGN. STRUCTURAL (results / goalscorers
# parquet / era-correct squad files) -> populated 32/32 in BOTH 2018 & 2022 and
# entering the gate. Final enabled-in-prior set decided by one-at-a-time gate
# ablation (see reports/rounds/round_12_agent1.json). Each toggleable; ablation-
# failing variants registered DISABLED.
register(FeatureSpec("neutral_venue_form_resid", _b_neutral_venue_form_resid, proposal_id="r-11-neutralvenue",
                     description="Elo-residual ppg at neutral venues over 8y (crowd-dependent vs traveller; orthogonal residual)"))
register(FeatureSpec("late_goal_balance_struct", _b_late_goal_balance_struct, proposal_id="r-11-lategoal-struct",
                     description="trailing-24m (late goals for - against)/match, minute>=75 (KO closing strength; backtestable)"))
register(FeatureSpec("late_against_per_match", _b_late_against_per_match, enabled=False, proposal_id="r-11-lategoal-struct",
                     description="trailing-24m late goals conceded/match (def-fragility half; disabled diagnostic)"))
register(FeatureSpec("squad_club_axis", _b_squad_club_axis, proposal_id="r-11-clubaxis",
                     description="max same-club count over the WHOLE squad (whole-pitch chemistry axis; widens def_unit_cohesion)"))
register(FeatureSpec("squad_club_axis_share", _b_squad_club_axis_share, enabled=False, proposal_id="r-11-clubaxis",
                     description="most-represented club's share of the squad (size-normalized; disabled diagnostic)"))
register(FeatureSpec("spine_age_cliff", _b_spine_age_cliff, proposal_id="r-11-agecliff",
                     description="z(spine_age)*z(spine_caps) over the 11 most-capped (old+veteran cliff risk; expected NEGATIVE)"))
register(FeatureSpec("spine_mean_age", _b_spine_mean_age, enabled=False, proposal_id="r-11-agecliff",
                     description="mean age of the 11 most-capped players (monotone cliff fallback; disabled diagnostic)"))
register(FeatureSpec("open_play_goal_share", _b_open_play_goal_share, proposal_id="r-11-openplay",
                     description="trailing-24m share of goals scored in open play (penalty-reliance KO fragility; backtestable)"))

# --- round 13: OVERLOOKED GEOGRAPHY-OF-FATIGUE (Agent-2 round-12 proposals) -----
# WHERE games are played: travel km, altitude, time-zone shift, host-league
# acclimatization. STRUCTURAL (results city/country 100% covered + era-correct
# squad files) -> the travel/circadian/host-league terms are populated 32/32 in
# 2018 & 2022 and enter the gate (stark Russia-huge vs Qatar-tiny contrast); the
# altitude terms are a benign near-constant in the low-altitude backtest editions
# and are primarily a LIVE 2026 per-tie simulator lever (m-12). Each toggleable;
# the final enabled-in-prior set is decided by one-at-a-time gate ablation (see
# reports/rounds/round_13_agent1.json). Ablation-failing variants registered DISABLED.
register(FeatureSpec("venue_travel_load", _b_venue_travel_load, proposal_id="r-12-travel-load",
                     description="z trailing-24m mean inter-country great-circle km between consecutive fixtures (travel fatigue; orthogonal to Elo)"))
register(FeatureSpec("circadian_shift", _b_circadian_shift, proposal_id="r-12-circadian-shift",
                     description="z trailing-24m mean east-west time-zone displacement between consecutive fixtures (jet-lag load)"))
register(FeatureSpec("host_league_acclim", _b_host_league_acclim, proposal_id="r-12-host-league-acclim",
                     description="count of squad players based in the HOST nation(s)' domestic league (pre-acclimatization)"))
register(FeatureSpec("host_league_acclim_share", _b_host_league_acclim_share, enabled=False, proposal_id="r-12-host-league-acclim",
                     description="host-league players as a share of the squad (disabled diagnostic / orientation test)"))
register(FeatureSpec("altitude_exposure", _b_altitude_exposure, proposal_id="r-12-altitude",
                     description="count of played WC matches at >=1500m venues (live altitude exposure; ~constant in low-altitude backtests)"))
register(FeatureSpec("altitude_disadvantage", _b_altitude_disadvantage, proposal_id="r-12-altitude",
                     description="altitude_exposure * (1 - acclimatized) (unacclimatized altitude penalty; primarily a sim multiplier)"))

# LIVE-only injury/availability degrade (consumed by strength.py as a multiplier
# on the squad-derived prior columns). NaN/neutral in backtests -> no gate impact.
register(FeatureSpec("availability_index", _b_availability_index, proposal_id="r-9-injury",
                     description="1-0.5*sum(injured key-player weight), live-only squad-quality degrade"))


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------
def build_all(ctx: Context) -> pd.DataFrame:
    """Run every enabled builder; return team-indexed feature frame with
    ``*_was_imputed`` flags for numeric features."""
    out = pd.DataFrame(index=pd.Index(ctx.teams, name="team"))
    for spec in REGISTRY.values():
        if not spec.enabled:
            continue
        gated = spec.min_valid_asof is not None and ctx.as_of < spec.min_valid_asof
        if gated:
            vals = pd.Series(np.nan, index=out.index)
        else:
            vals = spec.builder(ctx).reindex(out.index)
        out[spec.name] = vals
        if spec.numeric:
            out[f"{spec.name}_was_imputed"] = vals.isna().astype(float)
    return out.reset_index()
