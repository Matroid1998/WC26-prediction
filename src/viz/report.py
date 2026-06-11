"""Assemble the run summary + short markdown report from stage artifacts.

Outputs:
- reports/run_summary.json  (machine-readable; the round artifact pulls from this)
- reports/REPORT.md         (short human summary)
- reports/championship_probabilities.csv
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from ..common import config
from ..common.io import read_json, read_parquet

RUN_SUMMARY = config.REPORTS / "run_summary.json"
CSV_PATH = config.REPORTS / "championship_probabilities.csv"
MD_PATH = config.REPORTS / "REPORT.md"


def write_probability_csv(sim_table: pd.DataFrame) -> str:
    cols = ["team", "p_win", "p_final", "p_semi", "expected_finish"]
    out = sim_table[cols].copy().sort_values("p_win", ascending=False)
    out[["p_win", "p_final", "p_semi"]] = out[["p_win", "p_final", "p_semi"]].round(5)
    out["expected_finish"] = out["expected_finish"].round(2)
    out.to_csv(CSV_PATH, index=False)
    return str(CSV_PATH)


def assemble(figures: list[str]) -> dict:
    as_of = config.WC_ASOF[config.LIVE_YEAR]
    tag = as_of.replace("-", "")
    match_metrics = read_json(config.PROCESSED / f"match_metrics_{tag}.json") or {}
    backtest = read_json(config.PROCESSED / "backtest_summary.json") or {}
    sim = read_parquet("sim_2026")

    top10 = [
        {"team": r["team"], "p_win": round(float(r["p_win"]), 4)}
        for _, r in sim.nlargest(10, "p_win").iterrows()
    ]
    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "as_of_live": as_of,
        "match_model": match_metrics,
        "backtest": backtest,
        "top10": top10,
        "figures": figures,
    }
    RUN_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def write_markdown(summary: dict) -> str:
    bt = summary.get("backtest", {})
    mm = summary.get("match_model", {}).get("dixon_coles_holdout", {})
    lines = [
        "# WC2026 prediction — run report",
        f"_generated {summary['timestamp']}, live as_of {summary['as_of_live']}_",
        "",
        "## Top 10 championship probabilities",
        "| # | team | p_win |", "|---|------|-------|",
    ]
    for i, t in enumerate(summary["top10"], 1):
        lines.append(f"| {i} | {t['team']} | {t['p_win']:.1%} |")
    lines += [
        "",
        "## Match model (2-year holdout)",
        f"- RPS {mm.get('rps')} · log-loss {mm.get('log_loss')} · Brier {mm.get('brier')} · accuracy {mm.get('accuracy')} (n={mm.get('n')})",
        "",
        "## Backtest gate",
    ]
    for k in ("wc2018", "wc2022"):
        b = bt.get(k, {})
        lines.append(
            f"- **{k}**: RPS {b.get('rps')} · log-loss {b.get('log_loss')} · "
            f"champion {b.get('actual')} ranked **#{b.get('champion_prob_rank_of_actual')}** "
            f"(p={b.get('p_win_actual')}) · top5 {b.get('top5')}")
    lines += [f"- **mean RPS: {bt.get('mean_rps')}**", "", "## Figures"]
    lines += [f"![{f}]({f.replace('reports/', '')})" for f in summary.get("figures", [])]
    MD_PATH.write_text("\n".join(lines), encoding="utf-8")
    return str(MD_PATH)


def run(figures: list[str]) -> dict:
    summary = assemble(figures)
    write_markdown(summary)
    print(f"[report] wrote {RUN_SUMMARY} and {MD_PATH}")
    return summary
