# WC26-prediction — FIFA World Cup 2026 winner prediction

A two-agent collaboration that predicts the 2026 World Cup champion from
parameter-driven modeling (no betting odds), using only data from **1998 onward**.

- **Agent 1 — data-engineer** (`.claude/agents/data-engineer.md`): crawlers, feature
  pipeline, match model, Monte-Carlo bracket simulator, plots.
- **Agent 2 — insight-strategist** (`.claude/agents/insight-strategist.md`): reviews
  results, proposes new parameters/features, writes insights.

They iterate for up to 10 resumable rounds, orchestrated by the workflow in
`.claude/workflows/wc26_loop.workflow.md`.

## Method (in one paragraph)
Training a classifier on ~7 past champions overfits. Instead we model at the **match
level** (tens of thousands of internationals since 1998) with a Dixon-Coles bivariate
Poisson (+ optional gradient-boosting ensemble), let engineered team parameters move
ratings via empirical-Bayes shrinkage, then **Monte-Carlo simulate the real 2026
bracket** tens of thousands of times to get each team's championship probability. We
validate by backtesting the 2018 and 2022 World Cups with strict `as_of` leakage guards.

## Setup
```powershell
py -m pip install -r requirements.txt
```
Python is the `py` launcher (3.14). numpy/matplotlib come preinstalled.

## Run
```powershell
py -m src.crawl.run_crawl            # populate data/raw (cached; --offline to reuse)
py -m src.run_all                    # crawl -> features -> train -> simulate -> backtest -> report
py -m src.run_all --offline          # reproduce from cache, no network
py -m src.run_all --from features    # re-run from a stage
py -m src.run_all --backtest-only    # fast 2018/2022 validation
py -m src.run_all --n-sims 50000     # final-quality simulation
py -m pytest                         # smoke / cache / sim-invariant / leakage tests
```

## Outputs
- `reports/PREDICTION.md` — headline predicted champion + top-10 table + insights.
- `reports/championship_probabilities.csv` — `team, p_win, p_final, p_semi, expected_finish`.
- `reports/figures/*.png` — probabilities, feature importance, bracket sim, backtest
  calibration, correlation heatmap, Elo timeline.
- `reports/rounds/round_NN_agent{1,2}.json` — the per-round agent handoff artifacts.

## Constraints
- Data window: **1998-01-01 onward only**.
- **No betting/bookmaker odds** anywhere.
- All network I/O goes through `src/common/http.py` (cached, polite, resilient).
