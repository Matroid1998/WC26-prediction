"""Single pipeline entrypoint.

Stages: crawl -> features -> train -> simulate -> backtest -> report

    py -m src.run_all                  # full pipeline (network on first run)
    py -m src.run_all --offline        # reproduce everything from data/raw cache
    py -m src.run_all --from features  # resume from a stage
    py -m src.run_all --backtest-only  # fast validation gate
    py -m src.run_all --n-sims 50000
"""
from __future__ import annotations

import argparse
import sys
import time

from .common import config

STAGES = ["crawl", "features", "train", "simulate", "backtest", "report"]


def stage_crawl(args) -> None:
    from .crawl import run_crawl
    run_crawl.run(offline=args.offline)


def stage_features(args) -> None:
    from .features import build_match_table, build_team_features, elo_engine
    elo_engine.load_or_compute(force=True)
    for year in (*config.BACKTEST_YEARS, config.LIVE_YEAR):
        as_of = config.WC_ASOF[year]
        build_match_table.build(as_of)
        build_team_features.build(as_of, year=year, offline=args.offline)


def stage_train(args) -> None:
    from .model import train
    train.train_for(config.WC_ASOF[config.LIVE_YEAR], year=config.LIVE_YEAR)


def stage_simulate(args) -> None:
    import pandas as pd
    from .common.io import read_json, write_parquet
    from .features import build_team_features
    from .features.build_team_features import tournament_fixture
    from .model import bracket, train
    from .model.simulate import simulate_wc48, shootout_rates_from_features
    from .viz.report import write_probability_csv

    as_of = config.WC_ASOF[config.LIVE_YEAR]
    model = train.load_model(as_of)
    structure = read_json(config.INTERIM / "wc2026_structure.json")
    if structure:
        groups, hosts = structure["groups"], tuple(structure["hosts"])
    else:  # fall back to the verified fixture directly
        fx = tournament_fixture(2026)
        groups, hosts = fx["groups"], tuple(fx["_meta"]["hosts"])

    try:
        shoot = shootout_rates_from_features(build_team_features.load(as_of))
    except FileNotFoundError:
        shoot = None

    t0 = time.time()
    # one diag-bearing simulation feeds BOTH the championship table and the
    # full-bracket prediction (Part B) so they are mutually consistent.
    table, diag = simulate_wc48(model, groups, hosts,
                                n_sims=args.n_sims, seed=config.RANDOM_SEED,
                                shootout_rates=shoot, return_diag=True)
    write_parquet(table, "sim_2026")
    write_probability_csv(table)
    bracket.predict(table, diag)
    top = table.head(5)
    print(f"[simulate] {args.n_sims:,} sims in {time.time() - t0:.1f}s; top5: "
          + ", ".join(f"{r.team} {r.p_win:.1%}" for r in top.itertuples()))


def stage_backtest(args) -> None:
    from .model import backtest
    backtest.run(n_sims=args.n_sims)


def stage_report(args) -> None:
    from .common.io import read_parquet
    from .viz import plots, report
    sim = read_parquet("sim_2026")
    figures = plots.make_all(sim, config.WC_ASOF[config.LIVE_YEAR])
    report.run(figures)


RUNNERS = {
    "crawl": stage_crawl,
    "features": stage_features,
    "train": stage_train,
    "simulate": stage_simulate,
    "backtest": stage_backtest,
    "report": stage_report,
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="WC26 prediction pipeline")
    ap.add_argument("--offline", action="store_true", help="no network; serve from data/raw cache")
    ap.add_argument("--from", dest="from_stage", choices=STAGES, default="crawl",
                    help="resume from this stage")
    ap.add_argument("--backtest-only", action="store_true", help="run only the backtest gate")
    ap.add_argument("--n-sims", type=int, default=config.N_SIMS_DEFAULT)
    args = ap.parse_args(argv)

    if args.backtest_only:
        stages = ["backtest"]
    else:
        stages = STAGES[STAGES.index(args.from_stage):]

    t0 = time.time()
    for s in stages:
        print(f"\n=== stage: {s} ===")
        RUNNERS[s](args)
    print(f"\n[run_all] done ({', '.join(stages)}) in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
