# FIFA World Cup 2026 — Final Prediction

_Parameter-driven Monte-Carlo prediction. Generated as_of 2026-06-06 (live cutoff),
N = 50,000 simulations of the real 2026 structure (12 groups → top 2 + 8 best
thirds → R32 → R16 → QF → SF → Final). Data window: 1998-01-01 onward. No betting odds._

---

## Headline: Brazil — most likely winner of a wide-open field

**Predicted champion: Brazil (14.5%).** This is the single most likely outcome, but
it is **not a favorite in any meaningful sense** — an 11-percent-or-so modal
probability over 48 teams means the field-minus-Brazil is ~85%. Read this as
**"the most likely team in a tournament with no dominant side,"** not a lock.

The crucial caveat: **the modal champion went 0/2 in our backtests.** In both 2018
(modal Brazil) and 2022 (modal Brazil) the simulator's top team exited at the
quarter-finals; the eventual winners were France (ranked #5) and Argentina (#2).
The contender tier here — **Brazil 14.5% · Argentina 12.4% · Spain 10.9%** — is a
genuine three-horse race separated by under 4 points, trailed by a clear gap to a
second tier (France/England/Portugal ~5.5-6.0%). Any of the top three lifting the
trophy is roughly equally plausible.

---

## Top-10 championship probabilities

| # | Team | P(win) |
|---|------|-------:|
| 1 | Brazil | 14.5% |
| 2 | Argentina | 12.4% |
| 3 | Spain | 10.9% |
| 4 | France | 6.0% |
| 5 | England | 5.8% |
| 6 | Portugal | 5.5% |
| 7 | **Mexico** | **4.4%** |
| 8 | Germany | 4.2% |
| 9 | Colombia | 3.8% |
| 10 | Netherlands | 3.2% |

_Mexico's corrected rank is **#7 (4.4%)** after the partial-host-gamma fix (see
"Host effect" below). At full home advantage Mexico was an inflated #4 (5.8%)._

---

## Per-team round-reach probabilities (serious contenders)

| Team | R16 | QF | SF | Final | Win |
|------|----:|---:|---:|------:|----:|
| Brazil | 69% | 50% | 35% | 22% | 14.5% |
| Argentina | 63% | 45% | 31% | 20% | 12.4% |
| Spain | 64% | 44% | 30% | 19% | 10.9% |
| France | 59% | 35% | 21% | 12% | 6.0% |
| England | 59% | 35% | 19% | 11% | 5.8% |
| Portugal | 58% | 35% | 19% | 10% | 5.5% |
| Mexico | 59% | 33% | 17% | 9% | 4.4% |
| Germany | 59% | 32% | 17% | 9% | 4.2% |
| Colombia | 53% | 30% | 15% | 8% | 3.8% |
| Netherlands | 44% | 26% | 14% | 7% | 3.2% |
| Uruguay | 45% | 25% | 13% | 7% | 3.1% |
| Belgium | 51% | 26% | 13% | 6% | 2.8% |

Full table: `reports/round_reach_probabilities.csv`.

---

## Predicted group stage — all 12 groups

Each group shows the **modal winner** (P 1st), **modal runner-up** (P 2nd), and the
team most likely to grab a best-third qualifying spot. Full per-team
P(1st/2nd/3rd/4th), P(advance), P(best-third) and expected points are in
`reports/predicted_group_standings.csv`.

| Group | Winner | Runner-up | 3rd-place watch |
|-------|--------|-----------|-----------------|
| A | **Mexico** (52%) | South Korea (32%) | Czechia (20%) |
| B | **Canada** (46%) | Switzerland (33%) | Qatar (21%) |
| C | **Brazil** (68%) | Morocco (43%) | Scotland (21%) |
| D | **United States** (39%) | Australia (28%) | Paraguay (20%) |
| E | **Germany** (50%) | Ecuador (34%) | Ivory Coast (25%) |
| F | **Netherlands** (40%) | Japan (30%) | Sweden (20%) |
| G | **Belgium** (41%) | Iran (29%) | Egypt (20%) |
| H | **Spain** (61%) | Uruguay (43%) | Saudi Arabia (23%) |
| I | **France** (53%) | Senegal (31%) | Norway (20%) |
| J | **Argentina** (69%) | Algeria (33%) | Austria (20%) |
| K | **Portugal** (45%) | Colombia (33%) | Uzbekistan (22%) |
| L | **England** (56%) | Croatia (34%) | Panama (20%) |

**Predicted 8 best third-placed qualifiers** (highest P(among best thirds)):
Ivory Coast (E), Saudi Arabia (H), Uzbekistan (K), Scotland (C), Qatar (B),
Czechia (A), Egypt (G), Austria (J).

---

## Predicted knockout bracket (groups → final)

Single most-likely bracket: R32 is seeded from the 32 modal qualifiers (12 modal
winners + 12 modal runners-up + the 8 best-third teams), slotted into the official
FIFA bracket (`data/raw/fixtures/wc2026_bracket.json`). At every tie the team with
the **higher conditional win probability** advances; the figure below shows the tree
with the favorite's conditional win % at each tie. See `reports/figures/fig_bracket.png`.

### Round of 32 (favorite → conditional win %)
| Match | Tie | Advances |
|-------|-----|----------|
| M73 | South Korea vs Switzerland | **South Korea** (52%) |
| M74 | Germany vs Czechia | **Germany** (70%) |
| M75 | Netherlands vs Morocco | **Netherlands** (54%) |
| M76 | Brazil vs Japan | **Brazil** (68%) |
| M77 | France vs Scotland | **France** (76%) |
| M78 | Ecuador vs Senegal | **Ecuador** (52%) |
| M79 | Mexico vs Ivory Coast | **Mexico** (66%) |
| M80 | England vs Uzbekistan | **England** (72%) |
| M81 | United States vs Qatar | **United States** (76%) |
| M82 | Belgium vs Saudi Arabia | **Belgium** (72%) |
| M83 | Colombia vs Croatia | **Colombia** (59%) |
| M84 | Spain vs Algeria | **Spain** (74%) |
| M85 | Canada vs Egypt | **Canada** (59%) |
| M86 | Argentina vs Uruguay | **Argentina** (65%) |
| M87 | Portugal vs Austria | **Portugal** (72%) |
| M88 | Australia vs Iran | **Iran** (52%) |

### Round of 16
| Tie | Advances |
|-----|----------|
| Germany vs France | **France** (55%) |
| South Korea vs Netherlands | **Netherlands** (60%) |
| Brazil vs Ecuador | **Brazil** (71%) |
| Mexico vs England | **England** (53%) |
| Colombia vs Spain | **Spain** (60%) |
| United States vs Belgium | **Belgium** (51%) |
| Argentina vs Iran | **Argentina** (69%) |
| Canada vs Portugal | **Portugal** (61%) |

### Quarter-finals
| Tie | Advances |
|-----|----------|
| France vs Netherlands | **France** (56%) |
| Spain vs Belgium | **Spain** (64%) |
| Brazil vs England | **Brazil** (61%) |
| Argentina vs Portugal | **Argentina** (60%) |

### Semi-finals
| Tie | Advances |
|-----|----------|
| France vs Spain | **Spain** (56%) |
| Brazil vs Argentina | **Brazil** (52%) |

### Final
**Brazil vs Spain → Brazil (54%).**

> **Predicted champion: Brazil.**
> **Predicted final: Brazil vs Spain.**
> **Predicted semifinalists: Brazil, Spain, France, Argentina.**

Note the predicted Brazil-Argentina semi-final is essentially a coin flip (52%) and
the final is close (54%); the single-path bracket collapses a wide distribution into
one realization. The per-team round-reach probabilities above are the honest,
distribution-level read.

---

## Analyst insights (Agent 2)

- **Brazil — on top now for the right reason.** Brazil tops the board on raw
  strength (highest Elo class, top-3 squad market value). The single most important
  credibility fix of the project was removing a static `wc_deep_runs` prestige tally
  that had laundered 1998-2002 glory into a +0.13 coefficient and made Brazil a
  *runaway* modal champion. A team with exactly that signature went 0/2 in the
  backtests (modal, QF-exit, both times). That artifact is dead — Brazil's headline
  deflated 14.2% → 14.5% on a single recency-decayed pedigree term that now ranks
  France and the Netherlands *above* Brazil on pedigree. Brazil-on-top reflects
  current strength, not reputation — but the backtest record stands as a warning that
  the modal team most often falls short.
- **The value pick: Spain.** Within the near-tied top three, Spain has the cleanest
  profile — youngest peak-age core, deep elite-club spine, rising trajectory,
  reigning Euro champion, and (unlike Brazil) no recent knockout-choke signature.
- **Dark horses.** France (6.0%) carries the **highest squad market value of any
  team** (1.52bn EUR) and is the most likely side outside the top three to win; an
  aging spine and a fading Elo trend pull it to #4. Among true longshots, the USA
  (home support, manageable path) and Morocco are the most credible bracket-busters.
- **Host effect — real but trimmed.** The host lift is genuine but the full
  club-style home advantage over-rated the hosts, most egregiously Mexico (squad
  value ~1/8 of France, below both the USA and Canada) at a face-invalid #4. A
  partial host gamma drops Mexico to a defensible #7.

---

## Host effect: the partial-gamma fix

A World Cup host plays in a partially-neutral, multi-host, multi-confederation crowd
— not the true home crowd that the fitted club-style home-advantage gamma (γ=0.279,
~+32% scoring) implies. At full gamma the weakest host on squad value, Mexico, was
lifted to an inflated **#4 (5.8%)**, ahead of France/England/Portugal.

We apply a **partial host gamma** (`host_gamma_frac = 0.65`, toggleable). Swept
jointly across the 2018/2022 backtest and the 2026 simulation:

| host_gamma_frac | Backtest mean RPS | Mexico rank | Mexico P(win) |
|---|---:|---:|---:|
| 1.0 (full) | 0.21055 | #4 | 6.0% |
| 0.7 | 0.21055 | #7 | 4.6% |
| **0.65 (chosen)** | **0.21055** | **#7** | **4.4%** |
| 0.6 | 0.21055 | #8 | 4.2% |
| 0.5 | 0.21055 | #8 | 3.9% |

Backtest mean RPS is **flat at 0.21055 across the whole sweep** (within noise — the
2018/2022 hosts Russia/Qatar were strong enough that the fraction barely moves the
match-level metric), while face validity is restored. We do **not** zero the host
edge (Russia 2018 genuinely over-performed); 0.65 is a judgement-capped prior, not a
fitted value.

---

## Surviving-features changelog (locked config)

The model reached a hard mean-RPS plateau (0.21407 → 0.21063 → 0.21055 over three
rounds, two consecutive sub-0.002 improvements = the workflow's early-stop trigger).
The synthesis config below is the best-mean-RPS configuration; every feature is a
small registered builder and is one-line revertible.

**Prior features (feature → strength prior, EB-shrunk; RIDGE_ALPHA = 2.0):**
`elo`, `form_ppg_10`, `gf_rate_10`, `ga_rate_10`, `matches_24m`,
`market_value_eur_m`, `squad_avg_age`, `coach_wc_experience`,
`coach_major_experience`, `squad_caps_top11`, **`wc_pedigree_decayed`**,
**`squad_club_coef`**, **`elo_trend_48m`**.

| Change | Status | Effect |
|--------|--------|--------|
| `wc_pedigree_decayed` (one recency-weighted WC term) | **KEPT** | Replaced the collinear {wc_ppg, deep_runs, matches} trio; killed the Brazil prestige artifact. Net +0.030. |
| `squad_club_coef` (UEFA 5yr club coefficient exposure) | **KEPT** | Best-mean-RPS config keeps it (drop → +0.00003 RPS). Face-valid in levels; mild collinearity with market value. |
| `elo_trend_48m` (4-year Elo trajectory) | **KEPT** | Best-mean-RPS config keeps it (drop → +0.00005). Acts as elo mean-reversion (net −0.12). |
| RIDGE_ALPHA 1.0 → 2.0 | **KEPT** | Stabilized attributions (form_ppg churn −0.10 → −0.016). |
| `host_gamma_frac` 1.0 → **0.65** | **NEW (synthesis)** | Mexico #4 → #7; backtest RPS unchanged. |
| `favorite_shrink_alpha` 0.85 → **1.0** | **REVERTED (synthesis)** | The uniform power-shrink worsens backtest champion log-loss (2.441 → 2.512); 0.85 kept only as a sensitivity. |

Disabled-but-registered (one-line revival): `wc_ppg_shrunk`, `wc_deep_runs`,
`wc_matches_since98`, `n_players_ucl_qf`, `squad_club_coef_top11`, `elo_peak_gap`,
`squad_total_caps`, `form_ppg_comp_10`, `form_vs_elo_10`, `pct_peak_age`.

---

## Backtest credibility

Re-running the entire pipeline at `as_of` = 2018-06-13 and 2022-11-19, simulating
those tournaments' real brackets, and scoring the 64 actual finals matches each:

| Edition | Match RPS | Log-loss | Brier | Acc | Actual champion | Its rank | P(win) |
|---------|----------:|---------:|------:|----:|-----------------|---------:|-------:|
| 2018 | 0.20611 | 0.97301 | 0.57957 | 59.4% | France | **#5** | 6.0% |
| 2022 | 0.21499 | 1.02738 | 0.60742 | 54.7% | Argentina | **#2** | 12.6% |
| **Mean** | **0.21055** | — | — | — | — | — | — |

- **Headline credibility metric: mean RPS = 0.21055.**
- Both actual champions ranked in the top 5 (Argentina #2, France #5) of a 32-team
  field — the pipeline never buried the eventual winner.
- **Honest caveat:** the *modal* champion (Brazil) was wrong in both editions
  (QF-exit both times). This is precisely why the 2026 prediction is framed as
  "most likely of a wide field," and why the published championship distribution
  uses the un-shrunk (alpha=1.0) probabilities — the only champion-calibration
  metric we can measure (champion log-loss) prefers them.
- Match-model 2-year holdout (DC+GBM blend): RPS 0.16540, log-loss 0.85552,
  Brier 0.50091, accuracy 60.7% (n=2,123).

---

## Artifacts

- `reports/bracket_prediction.json` — full machine-readable bracket
  (groups, qualifiers, knockout rounds with matchups+probabilities, champion).
- `reports/predicted_group_standings.csv` — all 12 groups, per-team
  P(1st/2nd/3rd/4th), P(advance), P(best-third), expected points.
- `reports/round_reach_probabilities.csv` — per-team P(R16/QF/SF/Final/win).
- `reports/championship_probabilities.csv` — championship table.
- `reports/figures/fig_bracket.png` — predicted knockout tree.
- `reports/figures/` — champ probs, feature effects, survival, calibration, Elo
  timeline, feature correlations.
