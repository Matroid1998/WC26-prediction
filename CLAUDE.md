# CLAUDE.md — WC26-prediction

Project guide for Claude Code agents working in this repo.

## What this is
Two-agent system predicting the FIFA World Cup 2026 winner from parameter-driven
modeling. Agent 1 (`data-engineer`) builds the pipeline; Agent 2 (`insight-strategist`)
proposes new parameters and insights. They iterate over rounds; artifacts live in
`reports/rounds/`.

## Non-negotiable constraints
- **Python = the `py` launcher.** On this Linux box `py` is a shim (`~/.local/bin/py`) →
  the project venv `.venv` (Python 3.13). Use `py -m src.<module>`, `py -m pip`. NOT bare `python`/`python3`.
- **Data window: 1998-01-01 onward only.** Filter at the crawl/source layer.
- **No betting/bookmaker odds** anywhere (not a feature, not a benchmark).
- **All HTTP through `src/common/http.py`** (cached, polite, resilient). Never raw `requests` in crawlers.
- **No leakage:** every feature builder takes an `as_of` cutoff and is computable strictly before it.
  Assert `max(source_date) < as_of`. Same builders make 2018/2022 (backtest) and 2026 (live) snapshots.
- **Offline reproducibility:** `py -m src.run_all --offline` must work from `data/raw` with no network.
- **Don't train on the ~7 champions.** Model at the match level, then Monte-Carlo simulate the 2026 bracket.

## Layout
- `src/common/` — config (paths, window, hosts, backtest cutoffs), http (cached fetch),
  teamnames (canonical names), io (parquet/json + round artifacts), state (resume).
- `src/crawl/` — one module per source; each exposes `fetch(as_of=None)` + `--offline`. `run_crawl.py` runs all.
- `src/features/` — `elo_engine.py`, `build_match_table.py`, `build_team_features.py`,
  `registry.py` (the feature registry — where Agent 2's accepted proposals become columns).
- `src/model/` — `match_model.py` (Dixon-Coles + optional GBM), `strength.py` (feature->prior shrinkage),
  `simulate.py` (Monte-Carlo bracket), `backtest.py` (2018/2022 gate), `train.py`.
- `src/viz/` — `plots.py`, `report.py`. `src/run_all.py` — single entrypoint.

## Key data
- Match results since 1998: martj42 raw CSVs (see `config.MARTJ42_FILES`). ~49k rows total; filter >=1998.
- WC2026 groups ground truth: `data/raw/fixtures/wc2026_groups.json` (verified). Use as fallback/reconcile target.
- Backtest cutoffs: `config.WC_ASOF` (2018-06-13, 2022-11-19). Live: 2026-06-06.

## Commands
```
py -m src.run_all                 # full pipeline
py -m src.run_all --offline       # from cache
py -m src.run_all --from features  # resume from a stage
py -m src.run_all --backtest-only  # fast validation
py -m pytest                       # tests
```

## Round artifact contract
Agent 1 writes `reports/rounds/round_NN_agent1.json` (changes, metrics, backtest RPS, top-10, figures).
Agent 2 writes `reports/rounds/round_NN_agent2.json` (review, prior verdicts, ranked proposals, insights).
Schemas are defined in `.claude/workflows/wc26_loop.workflow.md`.
