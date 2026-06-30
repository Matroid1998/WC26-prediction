# WC2026 — KNOCKOUT-STAGE PREDICTION

_Conditioned on the REAL tournament through **as_of 2026-06-29** (73 played WC2026
matches: 72 group + 1 Round-of-32). Group stage COMPLETE; Round of 32 underway
(1 of 16 ties played). N = 50,000 Monte-Carlo simulations of the **actual** FIFA
bracket; ratings shrunk toward a feature prior that now includes in-tournament
form, opponent-adjusted attack/defence, schedule strength, player threat, clean
sheets, late-goal closing strength, per-tie rest, neutral-venue crowd-dependence,
and (round 13) host-league acclimatization + an altitude per-tie simulator
multiplier. Pure parameter-driven — no betting odds anywhere._

---

## Headline

| | |
|---|---|
| **Title leader (all paths)** | **Argentina — 15.5%** |
| **Modal champion (single most-likely bracket)** | **Brazil** (edges the modal Final 53%) |
| **Modal Final** | **Spain vs Brazil** |
| **Modal semi-finalists** | Argentina, **Brazil**, France, **Spain** |
| **Dark horses** | Colombia (5.9%), Belgium (3.1%), Canada (2.9%, host), Morocco (2.2%) |

The title leader (Argentina) and the modal champion (Brazil) differ for a
**structural** reason, not a modelling glitch: **Argentina and Brazil are drawn in
the SAME half** and collide in semifinal **M102**, so they cannot both reach the
Final. Integrated over all paths Argentina wins most often; but in the single
most-likely chain Brazil survives the all-South-American semifinal and beats Spain
in the Final. The other semifinal (**M101**) is **France vs Spain** — the two
best-playing European sides also eliminate each other before the Final.

---

## The real Round of 32 (per-tie win %, favourite in bold)

Read directly from the cross-group WC2026 fixtures in the data — the actual FIFA
slotting, not a synthetic re-derivation.

| Tie | Match-up | Favourite | Win % |
|----|----------|-----------|-------|
| M73 | South Africa vs Canada | **Canada** | **PLAYED 0–1 — Canada through** |
| M74 | **Germany** vs Paraguay | Germany | 68% |
| M75 | **Netherlands** vs Morocco | Netherlands | 53% |
| M76 | **Brazil** vs Japan | Brazil | 68% |
| M77 | **France** vs Sweden | France | 70% |
| M78 | **Ivory Coast** vs Norway | Ivory Coast | 51% |
| M79 | **Mexico** vs Ecuador | Mexico | 62% |
| M80 | **England** vs DR Congo | England | 77% |
| M81 | **United States** vs Bosnia-Herzegovina | United States | 75% |
| M82 | **Belgium** vs Senegal | Belgium | 58% |
| M83 | **Portugal** vs Croatia | Portugal | 61% |
| M84 | **Spain** vs Austria | Spain | 77% |
| M85 | **Switzerland** vs Algeria | Switzerland | 56% |
| M86 | **Argentina** vs Cape Verde | Argentina | 84% |
| M87 | **Colombia** vs Ghana | Colombia | 73% |
| M88 | **Australia** vs Egypt | Australia | 57% |

**Coin-flip ties (the live upset zone):** Ivory Coast–Norway (51%),
Netherlands–Morocco (53%), Switzerland–Algeria (56%), Australia–Egypt (57%),
Belgium–Senegal (58%). These are where the bracket can crack.

> **M79 Mexico vs Ecuador is played at altitude** (Estadio Azteca, 2240m). Both
> sides are altitude-acclimatized (host Mexico + Andean Ecuador), so the round-13
> altitude simulator multiplier is *symmetric* here — it does NOT swing the tie.
> That is the correct, honest outcome: altitude only tilts a tie when one side is
> a sea-level visitor, and no such altitude-asymmetric tie exists in this bracket.

---

## Round-by-round reach probabilities (top 12 live teams)

| Team | R16 | QF | SF | Final | **Champion** |
|------|----:|---:|---:|------:|-------------:|
| Argentina | 0.84 | 0.60 | 0.41 | 0.247 | **0.155** |
| Brazil | 0.68 | 0.51 | 0.32 | 0.196 | **0.124** |
| Spain | 0.77 | 0.48 | 0.32 | 0.204 | **0.117** |
| England | 0.77 | 0.44 | 0.23 | 0.126 | **0.069** |
| France | 0.70 | 0.42 | 0.25 | 0.135 | **0.068** |
| Colombia | 0.73 | 0.47 | 0.23 | 0.113 | **0.059** |
| Portugal | 0.61 | 0.29 | 0.18 | 0.099 | **0.048** |
| Germany | 0.68 | 0.36 | 0.20 | 0.099 | **0.044** |
| Mexico (host) | 0.62 | 0.33 | 0.17 | 0.084 | **0.042** |
| Netherlands | 0.53 | 0.30 | 0.16 | 0.078 | **0.035** |
| Belgium | 0.58 | 0.34 | 0.15 | 0.073 | **0.031** |
| Canada (host) | 1.00 | 0.45 | 0.19 | 0.079 | **0.029** |

Full table for all 32 qualifiers: `reports/round_reach_probabilities.csv`. The 16
group-stage casualties are pinned at **exactly 0** (see below). Probabilities sum
to 1.0 over the 32 live qualifiers.

---

## Strength vs draw — how much of each lead is the BRACKET?

The integrated title odds mix **how good a team is** with **the draw it got**. We
re-price each contender on a *neutral* bracket — a notional opponent of
field-median qualifier strength in all five knockout rounds — to isolate strength
from path. `draw_dividend = actual − neutral`; the more negative, the harder the
actual path relative to raw strength. (`fig_path_vs_strength.png`.)

| Team | Actual title | **Neutral (strength only)** | Draw dividend | Mean path-opponent Elo |
|------|-----------:|------------------:|------------:|----------------------:|
| Brazil | 0.124 | **0.186** | −0.062 | 2056 (hardest) |
| Argentina | 0.155 | **0.186** | −0.030 | 1930 (softest of the giants) |
| Spain | 0.117 | **0.170** | −0.053 | 2006 |
| France | 0.068 | **0.114** | −0.047 | 1982 |
| England | 0.069 | **0.113** | −0.044 | 1961 |
| Portugal | 0.048 | **0.097** | −0.049 | 2048 |
| Germany | 0.044 | **0.082** | −0.037 | 2010 |
| Colombia | 0.059 | **0.083** | −0.025 | 1940 |

**Read this carefully — it is the most important table here:**

- **On strength alone Brazil and Argentina are level (0.186 each).** Argentina
  leads the *actual* odds because it drew the **softest contender path** (mean
  opponent Elo 1930: Cape Verde → Australia/Switzerland → Colombia → only THEN
  Brazil). Its lead over the field is roughly **half draw-dividend, half dominance.**
- **Brazil pays the biggest path tax** (−0.062: Japan → Ivory Coast → England →
  Argentina). It is the modal champion only because its single most-likely chain
  threads that needle; integrated over all paths it sits 2nd.
- **France and Portugal are the most path-buried strong teams** — France's neutral
  strength (0.114) is the 4th-best in the tournament, but its actual odds (0.068)
  are dragged down by a brutal road (Sweden → Germany → Netherlands → Spain). If
  you trust current form over the draw, France is the value pick.

---

## What the GROUP results + STATS actually drove

Every number above is moved by the played matches: Elo, form, and the
in-tournament feature block are all recomputed through the 73 played games, then
the ratings are EB-shrunk toward a feature prior, and the **real** bracket (with
Canada's R32 win locked) is Monte-Carlo'd.

- **Live Elo (recomputed through every played match):** Argentina 2193, Spain
  2164, France 2147, England 2069, Brazil 2061, Colombia 2060. The perfect-record
  sides are correctly elevated; Brazil only gained modestly (held 1–1 by Morocco)
  and its 48-month Elo trend is the steepest decline in the field (−122).
- **Neutral-venue crowd-dependence (round 12):** WC2026 is the most venue-asymmetric
  World Cup ever — 45 of 48 teams play 100% of matches at neutral sites. The
  face-valid neutral-venue nudge discounts the crowd-dependent giant (Brazil) and
  rewards the road warriors (France, Argentina), the right direction for a
  tournament where almost nobody plays at home.
- **Host-league acclimatization (round 13, NEW):** the count of squad players based
  in the host nations' leagues (MLS / Liga MX) is a face-valid read on who is
  *pre-adapted* to the host heat, altitude, domestic travel, balls and refereeing.
  Verified: **Mexico 12/26, USA / Canada 6, European powers 0.** The hosts already
  carry the host-advantage boost, so a small clipped **acclimatization nudge** lifts
  the *non-host* CONCACAF/CONMEBOL/AFC sides whose players ply their trade in those
  leagues: **Colombia, Ecuador, Australia** edge up. (`fig_geography_fatigue.png`.)
- **Opponent-adjusted attack/defence:** Netherlands +1.75, France +1.74 over-scored
  their model expectation against the opponents actually faced (genuine form on top
  of rating); Mexico and Spain conceded **0 all group** (`clean_sheet_rate = 1.0`).
- **Player threat / attack concentration:** Argentina's attack is the most
  concentrated in the field (Messi 6 of 8 goals; `scorer_concentration = 0.75`),
  PENALISED with a negative sign — a one-man attack is more knockout-fragile.
- **Per-tie rest + altitude:** the R32 spans 06-29 → 07-03, so rest is computed at
  each tie's ACTUAL date (Switzerland gets a real +3-day edge over Algeria). The
  new **altitude per-tie simulator multiplier** scales each side's scoring rate at
  a verified high-altitude Mexican tie — but the one such tie (M79) is
  native-vs-native, so it is correctly inert here.
- **KO-specific variance:** single-leg elimination football is higher-variance than
  the qualifier-calibrated scoring implies, so every simulated tie is gently
  compressed toward 0.5 (per-round schedule, tuned on the 2018/2022 KO ties),
  raising realistic upset rates and flattening the over-confident top.

---

## Predicted champion, finalists & dark horses

- **Champion (modal bracket): Brazil.** Level with Argentina on raw strength
  (neutral 0.186) and the survivor of the most-likely chain, despite a depleted
  attack and the hardest contender path. Its title case is **real but fragile** —
  it leans on threading a hard road and a 53% modal Final.
- **Finalists (modal): Spain vs Brazil.** Spain has the best defence in the field
  (0 conceded all group) and the most reliable knockout profile; it reaches the
  Final by beating France in the other semifinal.
- **Integrated title leader: Argentina (15.5%)** — banked a perfect group, sits at
  the tournament's highest Elo, and drew the softest contender half. A **path +
  Messi** bet: its 0.75 attack concentration means a single Messi setback collapses
  both the attack and the title case.
- **Most under-priced contender: France (6.8%, 5th).** Best in-tournament form,
  hardest schedule, +132 Elo trend, road-warrior neutral-venue residual — but
  buried by the draw (Germany / Netherlands / Spain). On strength it is the 4th-best
  side and plausibly better than its odds.
- **Dark horses:** **Colombia (5.9%)** topped a hard group ahead of Portugal, sits
  in Argentina's half, and gets a small acclimatization bump (Liga MX players +
  altitude exposure) — a genuine QF threat to the Albiceleste. **Canada (2.9%,
  host)** is already through to the R16. **Morocco (2.2%)** is the most dangerous
  low seed — the model gives Netherlands only 53%, and a Morocco upset is the single
  most likely 'name' shock of the Round of 32.

---

## Eliminated in the group stage — championship probability EXACTLY 0

The 16 group-stage casualties never enter the bracket; all knockout and title
probabilities are exactly 0. The headline shock: **Uruguay** finished 3rd in
Group H and is OUT (Cape Verde went through as runner-up); **Portugal** only
qualified as Group K runner-up behind Colombia.

> Curaçao, Czechia, Haiti, Iran, Iraq, Jordan, New Zealand, Panama, Qatar,
> Saudi Arabia, Scotland, South Korea, Tunisia, Turkey, **Uruguay**, Uzbekistan

**South Africa** lost the one played R32 tie (0–1 to Canada) and is likewise out
at 0.

---

## The overlooked factors that shaped this prediction (rounds 9–13)

The optimization loop hunted for *overlooked* signal the obvious features miss.
What moved the credibility gate (the 2018/2022 backtest mean RPS) and what only
moved the live board:

- **Round 9–12 (gate-movers):** defensive-spine club quality, squad age-spread,
  defensive-unit cohesion, penalty-taker depth, **neutral-venue crowd-dependence**
  and the **spine age×caps cliff** — together broke the Elo-saturation plateau
  (mean RPS 0.2107 → **0.21044**).
- **Round 13 (geography of fatigue):** travel km, time-zone shift, altitude and
  host-league acclimatization. **Measured result: none break the gate** (a team's
  habitual travel does not predict its WC match outcomes; the altitude editions
  2018-Russia / 2022-Qatar were low-altitude), so they stay OUT of the prior — the
  honest one-at-a-time outcome. Their value is **live + capability**: a face-valid,
  gate-neutral **host-league acclimatization nudge** (lifts pre-acclimatized
  non-host sides) and a new **altitude per-tie simulator multiplier** (dormant on
  this bracket, ready for any altitude-asymmetric tie).

Full audit: `reports/overlooked_factors_ledger.md`.

---

## Reproduce

```
py -m src.run_all --live                       # force-refresh the backbone, re-condition
py -m src.run_all --offline                    # reproduce everything from data/raw cache
py -m src.run_all --offline --from simulate --n-sims 50000   # the published numbers
```

Artifacts: `reports/knockout_prediction.json` (full machine-readable bracket +
per-tie + path-vs-strength), `reports/championship_probabilities.csv`,
`reports/round_reach_probabilities.csv`, `reports/figures/fig_knockout.png` (the
real R32→Final tree with per-tie win %), `reports/figures/fig_path_vs_strength.png`,
`reports/figures/fig_geography_fatigue.png`.

**Validation gate (unchanged by the live conditioning):** 2018/2022 backtest
mean RPS **0.21044**; the actual champions rank well (France #5 in 2018, Argentina
#2 in 2022). The in-tournament features are fully imputed (constant) at the
2018/2022 cutoffs, and the round-13 geography features either regress the gate
(kept out of the prior) or are 0 in the low-altitude backtest editions, so the
gate is preserved exactly and the new signal moves only the live 2026 prediction.
