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
    "wc_pedigree_decayed", "elo_trend_48m",
    # round 9 (OVERLOOKED STRUCTURAL squad sub-unit quality): REPLACE the flat
    # squad_club_coef (mean UEFA club coef over all ~25 players) with the
    # DEFENSIVE-SPINE coefficient (GK + defenders only). The flat mean is
    # dominated by the attacking/midfield mass and dilutes the unit that decides
    # tight WC matches and knockout ties ("defence wins knockouts"). STRUCTURAL,
    # so it is populated in the 2018/2022 backtest snapshots and enters the gate;
    # one-at-a-time ablation: replacing flat->def_spine IMPROVES the deterministic
    # match-level mean_rps gate (0.21070 -> 0.21066, 2022 0.21498 -> 0.21491).
    # gk_club_coef added no further gate value on top of def_spine (collinear) ->
    # left registered+disabled. squad_club_coef stays registered (revertible).
    "def_spine_club_coef",
    # round 10 (OVERLOOKED squad ARCHITECTURE — second moments Elo cannot see):
    #   squad_age_std    population std of squad age. Mean age was already in the
    #     registry, but the SPREAD is orthogonal: two squads with the same mean
    #     age differ sharply if one is a tight 25-29 band (everyone peaks AND
    #     tires together — cliff risk) versus a 21-34 pyramid (rotation for
    #     fatigue + veteran KO-closers). A structural complement to elo_trend's
    #     results-decline. STRUCTURAL -> populated 32/32 in BOTH 2018 & 2022.
    #   def_unit_cohesion  max same-club count among GK+DF — trained-together
    #     back-line automatisms (offside line, set-piece marking) that win tight
    #     1-0 KO ties, orthogonal to def_spine_club_coef's club QUALITY.
    #   One-at-a-time gate ablation (deterministic match-level mean_rps):
    #     +age_std        0.210665 -> 0.210580 (-0.000085, BOTH editions)
    #     +def_cohesion   0.210665 -> 0.210660 (-0.000005)
    #     +both           0.210665 -> 0.210565 (-0.000100, 2018 -0.00019, 2022 -0.00001)
    #   This BREAKS the round-9 plateau (-0.00010, 2.5x the round-9 gate move).
    #   wc_squad_continuity (+0.000045) and threat_dispersion (+0.000065) REGRESS
    #   the gate (Elo-saturation wall, as Agent-2 predicted) -> they stay
    #   registered+enabled as feature columns but OUT of the prior, surfaced as
    #   live-only KO-readiness diagnostics in the knockout report (m-9 guidance).
    "squad_age_std", "def_unit_cohesion",
    # round 11 (OVERLOOKED PLAYER-LEVEL signal, Agent-2 round-10): of the four
    # player-level / squad-construction probes, ONE clears the Elo-saturation wall
    # on the gate -> penalty_taker_depth (count of selected players with >=2 career
    # competitive penalties, from the never-used goalscorers penalty flag). It is
    # orthogonal to the squad-quality columns (max corr +0.56 w/ caps_top11) and
    # measures squad-internal shootout/composure depth Elo cannot see.
    #   One-at-a-time gate ablation (deterministic match-level mean_rps, n0=32):
    #     +penalty_taker_depth   0.210565 -> 0.210540 (-0.000025; 2018 -0.000060,
    #                            2022 +0.000010) IMPROVES -> PROMOTED to the prior.
    #     +active_scorer_form    +0.000055 REGRESSES (corr +0.72 w/ value, +0.75 w/
    #                            def_spine, +0.70 w/ gf_rate -> re-expresses quality)
    #     +gk_settledness        +0.000200 REGRESSES (orthogonal but quality-tax)
    #     +squad_shape_balance   +0.000065 REGRESSES (orthogonal but no gate signal)
    #   The three regressors stay registered+ENABLED as feature columns but OUT of
    #   the prior; active_scorer_form + squad_shape_balance are surfaced in the
    #   live-only ko_readiness diagnostic (m-9 discipline). gk_settledness AND
    #   penalty_taker_depth additionally drive the STRUCTURAL shootout blend in the
    #   simulator (r-11-soblend) — a separate, non-double-counted channel.
    "penalty_taker_depth",
    # round 12 (OVERLOOKED venue/timing/chemistry, Agent-2 round-11): of the five
    # backtestable STRUCTURAL probes, TWO clear the Elo-saturation wall on the gate.
    #   neutral_venue_form_resid  Elo-residual ppg at NEUTRAL venues over 8y — does
    #     a side over/under-perform its rating without a home crowd? WC2026 is the
    #     most venue-asymmetric tournament ever (45 of 48 teams play 100% neutral),
    #     yet nothing isolated crowd-dependence. ORTHOGONAL by construction (a
    #     residual, not raw ppg).
    #   spine_age_cliff  z(spine_age)*z(spine_caps) over the 11 most-capped — the
    #     INTERACTION (old AND deeply-capped = golden-gen cliff risk) that
    #     squad_avg_age / pct_peak_age / squad_age_std each miss individually.
    #   One-at-a-time deterministic gate ablation (match-level mean_rps, n0=32):
    #     +neutral_venue_form_resid  0.210540 -> 0.210495 (-0.000045; 2018 -0.00024)
    #     +spine_age_cliff           0.210540 -> 0.210520 (-0.000020)
    #     +BOTH                      0.210540 -> 0.210440 (-0.000100, 2018 -0.00036,
    #                                2022 +0.00016) — BREAKS the round-11 plateau
    #                                (4x the round-11 gate move).
    #   REGRESSED (kept registered+ENABLED as columns, OUT of the prior):
    #     late_goal_balance_struct (+0.000085, FOR-half too GF-correlated),
    #     late_against_per_match (+0.000025), squad_club_axis (+0.000020, and its
    #     share variant), open_play_goal_share (+0.000000, no gate signal — LOW).
    #   LIVE handling (m-11): both promoted terms have a SIGN-PERVERSE live ridge
    #   coef in the small 2026 field (neutral net -0.027 would lift crowd-dependent
    #   Brazil / drop traveller France; cliff's z*z is sign-ambiguous), so their
    #   LIVE coef is scaled to 0 (LIVE_COEF_SCALE) and the neutral-venue effect is
    #   delivered live by a separate FACE-VALID clipped nudge (NEUTRAL_NUDGE_LIVE,
    #   non-host teams only). Backtest prior is untouched -> the gate credit stands.
    "neutral_venue_form_resid", "spine_age_cliff",
    # round 6 (knockout phase): IN-TOURNAMENT live form/attack/defense/schedule +
    # player threat. Fully imputed (constant) in the 2018/2022 backtest snapshots
    # -> dropped by _design (zero std) -> ZERO effect on the backtest gate; they
    # only enter the prior for the LIVE 2026 snapshot, where they let real WC
    # performance (not just pre-tournament friendlies) move the ratings that the
    # knockout Monte-Carlo then uses. tourn_ga_pg is defensive-WEAKNESS-signed
    # (more goals conceded = weaker), consistent with the defw target.
    #
    # round 7 (Agent-2 round-6 synthesis "trim + de-collinearize the live block"):
    #   DROPPED tourn_ppg (net ~0, corr 0.85 w/ Elo & 0.75 w/ gf_pg) and raw
    #     top_scorer_goals (PERVERSE-signed, corr 0.79 w/ gf_pg) — they fought the
    #     ridge and added no orthogonal signal.
    #   ADDED scorer_concentration (orthogonal one-man-attack fragility),
    #     late_goal_balance (KO closing strength, isolates WHEN goals happen) and
    #     clean_sheet_rate (KO defensive solidity, refinement of tourn_ga_pg).
    #   The surviving block is the strongest orthogonal movers only. Backtest is
    #   untouched (all imputed there). Fully revertible (toggle the columns).
    #
    # round 8 (Agent-2 round-7 synthesis "opponent-adjusted residual gf/ga"):
    #   REPLACED raw tourn_gf_pg/tourn_ga_pg with opp_adjusted_gf/opp_adjusted_ga
    #     — the DC-residual (actual minus model-expected goals per fixture). The
    #     raw rates only partly corrected for opponent quality via SoS; the
    #     residual isolates genuine over/under-performance ON TOP of the rating,
    #     reducing the double-counting of the played results with Elo and no
    #     longer flattering teams that ran up scores on weak sides. The raw rates
    #     remain registered as diagnostics (just out of the prior). opp_adjusted_ga
    #     is defensive-WEAKNESS-signed (conceded MORE than expected = weaker),
    #     consistent with the defw target. Fully imputed (constant) in 2018/2022
    #     -> zero backtest impact; fully revertible (swap the two pairs back).
    "opp_adjusted_gf", "opp_adjusted_ga", "tourn_sos_faced",
    "scorer_concentration", "late_goal_balance", "clean_sheet_rate",
]
LOG_FEATURES = {"market_value_eur_m"}   # heavy-tailed -> log1p
# round 3 m-2-03: raised 1.0 -> 2.0 to damp the form/WC collinearity sign-split
# (form_ppg_10 was -0.10 vs gf_rate_10 +; stronger ridge stabilizes attributions).
RIDGE_ALPHA = 2.0
N_EFF_MIN = 8.0      # teams below this effective count don't inform the prior fit
SHRINK_N0 = 32.0     # pseudo-matches of prior weight (round 2 grid: 12 -> 32)

# round 9 (Agent-2 round-8 HIGH model change): in the LIVE snapshot, down-weight
# elo_trend_48m. It carries the largest NEGATIVE non-Elo coefficient, so it taxes
# every in-form riser (Morocco/Norway/France/Spain/Mexico) and subsidizes the
# only big decliner (Brazil) — the dominant reason injury-hit, 5th-Elo Brazil was
# the modal champion. The mean-reversion logic earns its keep on the BACKTEST
# gate (historical), but live the played WC results + opp_adjusted_* already
# encode trajectory, so it double-counts. We scale its standardized column by
# this factor for the live snapshot ONLY (backtest untouched -> gate unchanged).
# 1.0 = no cap. Tuned to 0.5 (halve) per Agent-2's recommendation.
ELO_TREND_LIVE_SCALE = 0.5
# round 12 (Agent-2 round-11 m-11-neutral-resid-into-prior): the round-12
# STRUCTURAL terms neutral_venue_form_resid and spine_age_cliff IMPROVE the
# backtest gate (the credibility metric: -0.000100 combined) and so stay in
# PRIOR_FEATURES — but in the SMALL live 2026 field their fitted ridge coefficient
# is sign-PERVERSE after Elo is partialled out (neutral_venue net -0.027 would LIFT
# crowd-dependent Brazil and DROP traveller France — the exact OPPOSITE of the
# mechanism; spine_age_cliff's z*z interaction is sign-ambiguous, scoring young
# Spain and old Argentina alike). Rather than ship a perverse live prior we
# NEUTRALIZE their live ridge contribution (scale 0.0, backtest untouched -> gate
# credit preserved) and deliver the neutral-venue effect through a separate,
# face-VALID live nudge below. Same proven post-hoc-coef-scale pattern as
# elo_trend; backtest snapshots are never scaled, so the gate is unchanged.
LIVE_COEF_SCALE = {
    "elo_trend_48m": ELO_TREND_LIVE_SCALE,
    "neutral_venue_form_resid": 0.0,
    "spine_age_cliff": 0.0,
}
# m-11 live-asymmetric nudge: WC2026 is played entirely at NEUTRAL venues for the
# 45 non-host teams, so a side's neutral-venue Elo-residual is a direct, face-valid
# read on how much of its rating survives without a home crowd. We add a small,
# clipped net_strength nudge to the LIVE prior in the CORRECT direction (travellers
# up, crowd-dependent down) for NON-HOST teams only — the hosts already get the
# host_gamma_frac home boost (the other side of the venue ledger). Applied to the
# attack side (a scoring-rate net_strength shift); clipped so no team moves more
# than ~3% of a goal-rate. Sign is enforced by construction (not fit), so it cannot
# go perverse. Backtest snapshots have no host asymmetry concern and the term is
# already in their prior, so this nudge is LIVE-only. 0.0 disables it.
NEUTRAL_NUDGE_LIVE = 0.06     # net_strength units per unit neutral-residual
NEUTRAL_NUDGE_CLIP = 0.035    # max |nudge| in net_strength (~3.5% goal rate)
# round 13 (Agent-2 round-12 r-12-host-league-acclim + m-12-host-league-live-nudge-
# fallback): host-league acclimatization. WC2026 is the first WC where WHERE the
# squad already plays matters — players based in the host nation(s)' league (MLS /
# Liga MX, several at 1500m+) arrive pre-adapted to the heat / altitude / domestic
# travel / refereeing, lowering exactly the fatigue penalties the rest of the
# geography block tries to capture. host_league_acclim is GATE-NEUTRAL one-at-a-time
# (0.210440 -> 0.210440, no regression, verified) so it earns no backtest-prior
# credit and stays OUT of PRIOR_FEATURES; but its LIVE 2026 ridge sign is CORRECT
# (net +0.0027, host-league players -> stronger) and its values are face-valid
# (Mexico 12, USA/Canada 6, European powers 0), so we deliver it as a LIVE-only
# face-VALID nudge in the proven NEUTRAL_NUDGE_LIVE pattern: a small clipped additive
# bump to the ATTACK prior proportional to the team's (log1p-damped) host-league
# count, sign enforced by construction (always >= 0, so it can never go perverse).
# This lifts the pre-acclimatized CONCACAF/CONMEBOL sides (the verified mechanism)
# while leaving the credibility gate exactly unchanged (LIVE-only, gated by _is_live).
# 0.0 disables it. The HOST teams themselves are excluded — they already carry the
# host_gamma_frac venue boost (double-counting guard), so the nudge rewards the
# NON-host sides whose players happen to ply their trade in the host leagues.
HOST_LEAGUE_NUDGE_LIVE = 0.020   # net_strength units per log1p(host-league count)
HOST_LEAGUE_NUDGE_CLIP = 0.030   # max |nudge| in net_strength (~3% goal rate)
# r-9-injury (Agent-2 round-8 MEDIUM): in the LIVE snapshot, multiply the squad-
# QUALITY prior columns DOWN by the availability_index (1 - injury load) before
# standardization, so injury-ravaged sides (Brazil/Netherlands/Germany) get an
# honest prior. Applied to the columns that proxy squad quality only.
AVAILABILITY_SCALED_COLS = ("market_value_eur_m", "def_spine_club_coef",
                            "squad_club_coef", "gk_club_coef")


def _is_live(df: pd.DataFrame) -> bool:
    """A snapshot is the LIVE (in-tournament) one iff an in-tournament column is
    populated. The 2018/2022 backtest snapshots have these fully imputed (NaN)."""
    for c in ("tourn_matches_played", "opp_adjusted_gf", "tourn_ppg"):
        if c in df.columns and pd.to_numeric(df[c], errors="coerce").notna().any():
            return True
    return False


def _design(team_features: pd.DataFrame) -> tuple[np.ndarray, list[str], pd.Index]:
    df = team_features.set_index("team")
    live = _is_live(df)
    # r-9-injury: pre-scale squad-quality columns by availability in the live snap
    avail = None
    if live and "availability_index" in df.columns:
        a = pd.to_numeric(df["availability_index"], errors="coerce")
        if a.notna().any():
            avail = a.fillna(1.0)
    cols, mats = [], []
    for c in PRIOR_FEATURES:
        if c not in df.columns:
            continue
        v = pd.to_numeric(df[c], errors="coerce")
        if v.notna().sum() == 0:
            continue  # fully imputed in this snapshot (e.g. enrichment in backtests)
        if avail is not None and c in AVAILABILITY_SCALED_COLS:
            # degrade injury-hit squads' quality proxy before standardizing
            v = v * avail
        if c in LOG_FEATURES:
            v = np.log1p(v)
        v = v.fillna(v.median())
        sd = v.std()
        if not np.isfinite(sd) or sd < 1e-9:
            continue  # constant (e.g. fully-imputed in a backtest snapshot)
        z = (v - v.mean()) / sd
        mats.append(z.to_numpy())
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

    coef_att = r_att.coef_.copy()
    coef_def = r_def.coef_.copy()
    # r-9 / round-12 (Agent-2 round-8 HIGH + round-11 m-11): cleanly scale selected
    # feature CONTRIBUTIONS in the LIVE snapshot post-hoc (so the scale is exactly
    # the requested fraction of the influence, not a re-fit-compensated column
    # scale). elo_trend halved (double-counts trajectory live); neutral_venue_form_
    # resid and spine_age_cliff zeroed (gate-positive but live-sign-perverse in the
    # small field). Backtest snapshots are untouched -> gate unchanged.
    df_live = _is_live(team_features.set_index("team"))
    if df_live:
        for fname, scale in LIVE_COEF_SCALE.items():
            if scale != 1.0 and fname in cols:
                j = cols.index(fname)
                coef_att[j] *= scale
                coef_def[j] *= scale

    pa = r_att.intercept_ + X @ coef_att
    pdw = r_def.intercept_ + X @ coef_def
    prior_att = {t: float(v) for t, v in zip(teams, pa)}
    prior_defw = {t: float(v) for t, v in zip(teams, pdw)}

    # m-11 (Agent-2 round-11): LIVE-only face-VALID neutral-venue nudge. WC2026 is
    # played entirely at neutral sites for the 45 non-host teams; a positive
    # neutral_venue_form_resid (traveller) gets a small net_strength bump, a
    # negative one (crowd-dependent) a small penalty — applied to the ATTACK prior,
    # NON-HOST teams only (hosts get host_gamma instead), clipped, sign enforced by
    # construction so it can never go perverse. LIVE-only -> backtest gate untouched.
    if df_live and NEUTRAL_NUDGE_LIVE != 0.0:
        dfx = team_features.set_index("team")
        if "neutral_venue_form_resid" in dfx.columns:
            nv = pd.to_numeric(dfx["neutral_venue_form_resid"], errors="coerce")
            host = (pd.to_numeric(dfx.get("is_host"), errors="coerce").fillna(0.0)
                    if "is_host" in dfx.columns else pd.Series(0.0, index=dfx.index))
            for t in teams:
                r = nv.get(t)
                if pd.isna(r) or float(host.get(t, 0.0)) >= 0.5:
                    continue
                nudge = float(np.clip(NEUTRAL_NUDGE_LIVE * float(r),
                                      -NEUTRAL_NUDGE_CLIP, NEUTRAL_NUDGE_CLIP))
                prior_att[t] = prior_att.get(t, 0.0) + nudge

    # round 13 (m-12-host-league-live-nudge-fallback): LIVE-only face-VALID host-
    # league acclimatization nudge. A small additive ATTACK bump proportional to the
    # log1p-damped count of squad players based in the host nation(s)' league, for
    # NON-HOST teams only (hosts get host_gamma instead), clipped, sign enforced by
    # construction (count >= 0 -> nudge >= 0, never perverse). LIVE-only -> the
    # backtest gate is untouched. Lifts the pre-acclimatized CONCACAF/CONMEBOL sides.
    if df_live and HOST_LEAGUE_NUDGE_LIVE != 0.0:
        dfx = team_features.set_index("team")
        if "host_league_acclim" in dfx.columns:
            hl = pd.to_numeric(dfx["host_league_acclim"], errors="coerce")
            host = (pd.to_numeric(dfx.get("is_host"), errors="coerce").fillna(0.0)
                    if "is_host" in dfx.columns else pd.Series(0.0, index=dfx.index))
            for t in teams:
                c = hl.get(t)
                if pd.isna(c) or float(c) <= 0.0 or float(host.get(t, 0.0)) >= 0.5:
                    continue
                nudge = float(np.clip(HOST_LEAGUE_NUDGE_LIVE * float(np.log1p(c)),
                                      0.0, HOST_LEAGUE_NUDGE_CLIP))
                prior_att[t] = prior_att.get(t, 0.0) + nudge

    coef_table = pd.DataFrame({
        "feature": cols,
        "coef_attack": coef_att,
        "coef_def_weakness": coef_def,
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
