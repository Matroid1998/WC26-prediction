# Workflow spec — WC2026 two-agent loop

Orchestration of `data-engineer` (Agent 1) and `insight-strategist` (Agent 2) to
predict the FIFA World Cup 2026 winner. Executed via the Claude Code `Workflow` tool;
this file is the human/agent-readable reference for the loop and the artifact schemas.

## Phases
- **Phase 1 — Round 1 baseline (Agent 1, 4 sequential steps):** crawlers → features →
  model+sim+backtest → plots+artifact. Produces a working pipeline and `round_01_agent1.json`.
- **Phase 2 — Round 1 review (Agent 2):** consumes Phase-1 artifacts → `round_01_agent2.json`.
- **Phase 3 — Iterate (rounds 2..10):** each round, Agent 1 implements accepted proposals
  → re-runs `run_all.py --from features` → `round_r_agent1.json` (with deltas); Agent 2
  verdicts prior proposals + proposes the next batch → `round_r_agent2.json`.
  Target = 10 rounds. Early-stop if Agent 2 sets `stop_recommendation=true` OR mean
  backtest RPS fails to improve by >= 0.002 for 2 consecutive rounds (logged, not silent).
- **Phase 4 — Synthesis (Agent 1):** select best config by backtest mean-RPS (tie-break
  log-loss), refit on all data, final N=50k simulation, full figure set, write
  `reports/PREDICTION.md` + `championship_probabilities.csv` + survived-features changelog.

## Resume
Every round persists `reports/rounds/round_NN_agent{1,2}.json` and `reports/rounds/state.json`
(`src/common/state.py`). Two layers: (a) the Workflow tool's `resumeFromRunId` replays
cached `agent()` calls; (b) a fresh run reads the round artifacts + state and continues
from the next round, so the loop can extend past 10 or recover from interruption.

## Artifact schema — `round_NN_agent1.json` (Agent 1 / data-engineer)
```json
{
  "round": 1, "agent": "data-engineer", "timestamp": "ISO-8601",
  "changes": [{"type": "feature|model|crawler|fix", "name": "str", "files": ["path"]}],
  "feature_table": {"n_teams": 48, "n_features": 0, "new_columns": ["str"]},
  "model": {"type": "dixon_coles|xgboost|ensemble", "params": {}},
  "metrics": {
    "match_model": {"log_loss": 0.0, "brier": 0.0, "accuracy": 0.0},
    "backtest": {
      "wc2018": {"rps": 0.0, "champion_prob_rank_of_actual": 0, "actual": "France", "top5": ["str"]},
      "wc2022": {"rps": 0.0, "champion_prob_rank_of_actual": 0, "actual": "Argentina", "top5": ["str"]},
      "mean_rps": 0.0
    }
  },
  "current_prediction": {"top10": [{"team": "str", "p_win": 0.0}]},
  "figures": ["reports/figures/xyz.png"],
  "implemented_proposal_ids": ["str"],
  "open_questions": ["str"]
}
```

## Artifact schema — `round_NN_agent2.json` (Agent 2 / insight-strategist)
```json
{
  "round": 1, "agent": "insight-strategist", "timestamp": "ISO-8601",
  "review": {"face_validity_ok": true, "leakage_flags": ["str"], "calibration_note": "str", "notes": "str"},
  "prior_proposal_verdicts": [{"id": "str", "verdict": "kept|reverted|inconclusive", "metric_delta": 0.0}],
  "proposals": [{
    "id": "p-2-01", "name": "str", "rationale": "str",
    "source": "url-or-dataset", "fetch_hint": "requests|bs4|wikipedia_api|derive",
    "feature_spec": "exact column(s) + formula", "expected_effect": "sign + magnitude",
    "leakage_check": "computable strictly before as_of? yes/how",
    "priority": "high|medium|low", "status": "proposed"
  }],
  "model_change_proposals": [{"name": "str", "rationale": "str", "priority": "high|medium|low"}],
  "insights_markdown": "str",
  "predicted_winner": "str",
  "stop_recommendation": false
}
```

## Invariants the agents must uphold
- Data window >= 1998; no betting odds; all HTTP via `src/common/http.py`.
- Every feature builder takes `as_of` and asserts no leakage.
- `py -m src.run_all --offline` reproduces from cache.
- Backtest (2018/2022) is the credibility gate; a change that worsens mean RPS is suspect.
