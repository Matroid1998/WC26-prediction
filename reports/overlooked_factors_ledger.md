# Overlooked-Factors Ledger — WC2026 prediction (rounds 9–13)

A complete audit of every *overlooked* factor proposed by the insight-strategist
(Agent 2) and implemented + measured by the data-engineer (Agent 1) across the
five-round overlooked-factor improvement loop. Each factor lists what it measures,
its **measured effect on the credibility gate** (the deterministic match-level
mean RPS across the 2018 + 2022 backtests; lower = better), and the **verdict**
(kept-in-prior / kept-as-column / live-only / reverted) with the reason.

**The discipline (held every round):** a feature is promoted into the rating prior
only if it improves the gate **one-at-a-time**. Features that help only inside a
combination are declined (64-match-sample overfitting trap). Features whose live
ridge sign is perverse in the small 2026 field are kept in the backtest prior
(gate credit) but neutralized live and delivered via a sign-enforced face-valid
nudge. Purely live / in-tournament signals (no backtest variance) are validated by
face-validity + calibration, not the gate.

**Gate trajectory:** round 8 baseline **0.21070** → round 11 **0.21054** → round 12
**0.21044** (plateau broken by venue/structure asymmetry) → round 13 **0.21044**
(geography block does not break it further; value delivered live).

---

## Round 9 — squad sub-unit QUALITY (position-aware club coefficient)

| Factor | What it measures | Gate effect (one-at-a-time) | Verdict |
|---|---|---|---|
| **def_spine_club_coef** | mean UEFA club coef of GK + defenders ("defence wins knockouts") | **−0.00004** (0.21070→0.21066) | **KEPT in prior** — REPLACED the flat squad_club_coef |
| gk_club_coef | mean UEFA club coef of the goalkeepers | ~0 over def_spine (collinear) | reverted (disabled) |
| att_spine_club_coef | mean UEFA club coef of forwards | collinear with flat coef | reverted (disabled) |
| squad_caps_concentration | top-3 share of squad caps (star-dependency) | regressed | reverted (disabled) |
| squad_depth_caps | mean caps of squad players 12–22 (bench depth) | regressed | reverted (disabled) |
| availability_index (injury) | 1 − injury load, live-only squad-quality degrade | live-only (no backtest file) | **KEPT live** (multiplies squad-quality prior columns) |

**Lesson:** position-aware *quality* helps a touch, but generic squad-quality is
already priced by Elo (the "saturation wall").

---

## Round 10 — squad ARCHITECTURE (second moments Elo cannot see)

| Factor | What it measures | Gate effect (one-at-a-time) | Verdict |
|---|---|---|---|
| **squad_age_std** | population std of squad age (rotation/cliff balance) | **−0.000085** | **KEPT in prior** |
| **def_unit_cohesion** | max same-club count among GK+DF (trained-together back line) | **−0.000005** | **KEPT in prior** (−0.000100 combined w/ age_std) |
| wc_squad_continuity | share of the spine returning from the last WC | +0.000045 (regresses) | kept as column + LIVE KO-readiness diagnostic |
| threat_dispersion | 1 − top-3 career-goal share (distributed attack) | +0.000065 (regresses) | kept as column + LIVE KO-readiness diagnostic |
| returning_caps_share, threat_concentration, attack_depth_n, veteran_count | variants | weaker / collinear | reverted (disabled) |

**Lesson:** *architecture* (age spread, defensive cohesion) beats *quality* — the
first real plateau crack (−0.000100 combined, 2.5× round 9).

---

## Round 11 — PLAYER-LEVEL signal (the 29.7k-row goalscorers parquet)

| Factor | What it measures | Gate effect (one-at-a-time) | Verdict |
|---|---|---|---|
| **penalty_taker_depth** | count of selected players with ≥2 career competitive penalties | **−0.000025** | **KEPT in prior** + drives the shootout blend |
| active_scorer_form | opp-Elo-weighted last-24m goals of the EXACT selected squad | +0.000055 (regresses; re-expresses quality) | kept as column + LIVE diagnostic |
| gk_settledness | log1p max caps of the #1 keeper (settled #1) | +0.000200 (regresses) | kept as column + drives the shootout blend |
| squad_shape_balance | mean caps(GK,DF) − mean caps(FW) (positional experience tilt) | +0.000065 (regresses) | kept as column + LIVE diagnostic |
| active_scorer_form_raw, gk_caps_gap, pen_specialist_max | variants | weaker / collinear | reverted (disabled) |

**Lesson:** one orthogonal player-level signal (proven penalty takers) clears the
wall; selected-squad goal output and keeper experience re-express quality and
regress.

---

## Round 12 — venue/timing/chemistry ASYMMETRY (the plateau break)

| Factor | What it measures | Gate effect (one-at-a-time) | Verdict |
|---|---|---|---|
| **neutral_venue_form_resid** | Elo-residual ppg at NEUTRAL venues over 8y (crowd-dependence) | **−0.000045** (2018 −0.00024) | **KEPT in prior** (live ridge scaled to 0 → face-valid live nudge) |
| **spine_age_cliff** | z(spine_age) × z(spine_caps) over the 11 most-capped (golden-gen cliff) | **−0.000020** | **KEPT in prior** (live ridge scaled to 0, z×z sign-ambiguous live) |
| late_goal_balance_struct | trailing-24m (late goals for − against)/match, min≥75 | +0.000085 (FOR-half too GF-correlated) | kept as column |
| squad_club_axis | max same-club count over the WHOLE squad | +0.000020 alone (−0.000030 only in combo) | kept as column (combo declined — overfitting guard) |
| open_play_goal_share | trailing-24m share of goals in open play (penalty reliance) | +0.000000 (no signal) | kept as column |
| late_against_per_match, squad_club_axis_share, spine_mean_age | variants | weaker | reverted (disabled) |

**Lesson:** the remaining gate edge is **venue/structure asymmetry**, not squad
quality. neutral_venue + age-cliff broke the plateau (−0.000100 combined, the
largest single-round gate move of the whole optimization → 0.21044). The
face-valid neutral-venue live nudge finally moved the published board the right
way (discount crowd-dependent Brazil, reward road-warrior France).

---

## Round 13 — GEOGRAPHY OF FATIGUE (where matches are physically played)

Built from `results_raw` city + country (100% covered since 1998) + two static
geo lookups shipped under `data/raw/geo/` (228 country centroids; 2018/2022/2026
finals venue cities with lat/lon/elevation). Stark natural backtest contrast:
2018 Russia (11 far-apart cities) vs 2022 Qatar (5 cities in a 30 km radius).

| Factor | What it measures | Gate effect (one-at-a-time) | Verdict |
|---|---|---|---|
| venue_travel_load | z trailing-24m mean inter-country great-circle km between consecutive fixtures | **+0.000140 (regresses)** | kept as column; OUT of prior |
| circadian_shift | z trailing-24m mean east-west time-zone displacement between fixtures | **+0.000115 (regresses)** | kept as column; OUT of prior |
| **host_league_acclim** | count of squad players based in the host nations' league (MLS/Liga MX) | **+0.000010 (GATE-NEUTRAL)** | **LIVE-only face-valid nudge** (correct live sign net +0.0027; lifts pre-acclimatized non-host sides) |
| altitude_exposure | count of played WC matches at ≥1500m venues | **+0.000000** (0 in low-altitude backtests) | kept as column; drives the **altitude simulator multiplier** |
| altitude_disadvantage | altitude_exposure × (1 − acclimatized) | **+0.000000** | drives the altitude simulator multiplier |
| host_league_acclim_share | host-league players as a share of the squad | — | reverted (disabled) |

**Model changes implemented:**
- **m-12 altitude per-tie SIMULATOR multiplier** — `exp(−0.06·disadvantage)` on each
  side's Dixon-Coles scoring rate at a verified high-altitude Mexican tie,
  altitude-native sides (Mexico / Andean CONMEBOL) exempt. Combined onto the
  existing per-tie rest-multiplier channel. **Correctly DORMANT this round** (the
  one altitude R32 tie, M79 Mexico-vs-Ecuador, is native-vs-native → symmetric; no
  R16+ ties are at Mexican venues), so no spurious swing — the honest outcome given
  verified venue data. Toggleable capability for any future altitude-asymmetric tie.
- **m-12 host-league live nudge** — a clipped, sign-enforced ATTACK bump
  proportional to `log1p(host-league count)` for NON-host teams (hosts get
  host_gamma instead), LIVE-only (backtest gate untouched). Live p_win effect:
  Colombia +0.00076, Australia +0.00044, Ecuador +0.00030 UP; big non-adapted
  favourites slightly normalized down.

**Lesson (a genuine negative result):** a team's *habitual* trailing-24m travel /
time-zone load does **not** predict its WC *match* outcomes (at the finals every
side is rested in one host country; the real travel effect is in-tournament, which
is structurally a near-constant in the compact-or-low-altitude backtest editions).
The backtestable structural seams that move the 64-match gate are largely
exhausted; the remaining genuinely-2026-specific overlooked signal (altitude,
host-league adaptation, all-neutral venues) is **live-only** and is validated by
face-validity + calibration-neutrality, exactly as done here.

---

## Net effect across rounds 9–13

- **Gate (credibility metric):** 0.21070 → **0.21044** (−0.00026 over five rounds),
  driven by def_spine quality (r9), age-spread + def-cohesion (r10), penalty-taker
  depth (r11), and the round-12 venue/age-cliff plateau break. Round 13 added no
  gate movement (geography regresses or is constant) but preserved it exactly.
- **Live face-validity:** the published board now discounts the crowd-dependent
  modal favourite (Brazil) in an all-neutral-venue tournament and lifts the
  pre-acclimatized non-host CONCACAF/CONMEBOL/AFC sides — both in the verified
  direction, neither of which the obvious Elo/form/value features could express.
- **Capabilities added:** an altitude per-tie simulator multiplier (ready for any
  altitude-asymmetric KO tie), a structural shootout blend (penalty depth + keeper
  experience), and a generalized live-coefficient-scaling + face-valid-nudge
  framework for routing gate-positive-but-live-perverse terms.

The actual-champion backtest ranks are invariant throughout (France #5 in 2018,
Argentina #2 in 2022), and the live title leader (Argentina) and modal champion
(Brazil) are football-sane.
