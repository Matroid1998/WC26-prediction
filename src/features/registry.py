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
    """Tournament year whose snapshot cutoff is exactly ``as_of`` (else None)."""
    for year, cutoff in config.WC_ASOF.items():
        if cutoff == as_of:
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
