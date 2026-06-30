"""Single pipeline entrypoint.

Stages: crawl -> features -> train -> simulate -> backtest -> report

    py -m src.run_all                  # full pipeline (network on first run)
    py -m src.run_all --offline        # reproduce everything from data/raw cache
    py -m src.run_all --from features  # resume from a stage
    py -m src.run_all --backtest-only  # fast validation gate
    py -m src.run_all --n-sims 50000
    py -m src.run_all --live           # LIVE update: force-refresh results, use
                                       #   the dynamic post-matchday cutoff, and
                                       #   CONDITION the sim on played matches
"""
from __future__ import annotations

import argparse
import sys
import time

from .common import config

STAGES = ["crawl", "features", "train", "simulate", "backtest", "report"]


def live_asof() -> str:
    """The 2026 snapshot cutoff: the dynamic day-after-last-played-match once the
    tournament is underway, else the pre-tournament cutoff. Every live stage
    resolves it from the same results table so the snapshot names agree."""
    return config.live_as_of()


def stage_crawl(args) -> None:
    from .crawl import run_crawl
    # --live forces a network refresh of the martj42 backbone so freshly-played
    # WC matches are ingested; --offline still reproduces from the refreshed cache.
    run_crawl.run(offline=args.offline, force_results=getattr(args, "live", False))


def stage_features(args) -> None:
    from .features import build_match_table, build_team_features, elo_engine
    elo_engine.load_or_compute(force=True)
    live_2026 = live_asof()
    for year in (*config.BACKTEST_YEARS, config.LIVE_YEAR):
        as_of = live_2026 if year == config.LIVE_YEAR else config.WC_ASOF[year]
        build_match_table.build(as_of)
        build_team_features.build(as_of, year=year, offline=args.offline)


def stage_train(args) -> None:
    from .model import train
    train.train_for(live_asof(), year=config.LIVE_YEAR)


def stage_simulate(args) -> None:
    from .common.io import read_json, read_parquet, write_parquet
    from .features import build_team_features
    from .features.build_team_features import tournament_fixture
    from .model import bracket, train
    from .model.live_state import build_live_state, group_stage_complete
    from .model.simulate import simulate_wc48, shootout_rates_from_features
    from .viz.report import write_probability_csv

    as_of = live_asof()
    model = train.load_model(as_of)
    structure = read_json(config.INTERIM / "wc2026_structure.json")
    if structure:
        groups, hosts = structure["groups"], tuple(structure["hosts"])
    else:  # fall back to the verified fixture directly
        fx = tournament_fixture(2026)
        groups, hosts = fx["groups"], tuple(fx["_meta"]["hosts"])

    try:
        _tf = build_team_features.load(as_of)
        shoot = shootout_rates_from_features(_tf)
        import pandas as _pd
        live_elo = {r["team"]: float(r["elo"]) for _, r in _tf.iterrows()
                    if _pd.notna(r.get("elo"))}
    except FileNotFoundError:
        _tf, shoot, live_elo = None, None, {}

    results = read_parquet("results_raw", interim=True)
    t0 = time.time()

    # KNOCKOUT PHASE: once the group stage is complete the bracket is FIXED.
    # Read the REAL R32 ties from the data, lock already-played knockout games,
    # and Monte-Carlo only the remaining knockout tree.
    if group_stage_complete(results, groups):
        from .model import knockout
        fixtures = read_parquet(knockout.WC2026_FIXTURES, interim=True)
        kb = knockout.build_real_bracket(results=results, fixtures=fixtures, groups=groups)
        n_ko = kb.n_ko_played()
        rest_mult = (knockout._r32_rest_multipliers(kb, fixtures, results, groups)
                     if knockout.REST_ADJUST_ENABLED else None)
        n_rest = (sum(1 for v in rest_mult.values() if v != (1.0, 1.0))
                  if rest_mult else 0)
        # m-12 (round 13): altitude per-tie multiplier for R32 ties at verified
        # high-altitude Mexican venues, combined onto the same rate-multiplier channel.
        alt_mult = (knockout._r32_altitude_multipliers(kb, results, groups)
                    if knockout.ALTITUDE_ADJUST_ENABLED else None)
        n_alt = (sum(1 for v in alt_mult.values() if v != (1.0, 1.0))
                 if alt_mult else 0)
        rest_mult = knockout._combine_mults(rest_mult, alt_mult)
        print(f"[simulate] KNOCKOUT phase (group stage complete): real bracket "
              f"parsed ({len(kb.qualifiers)} qualifiers, {len(kb.eliminated_groupstage)} "
              f"eliminated); {n_ko} KO game(s) LOCKED; r-7-rest adjusts {n_rest} R32 "
              f"tie(s); m-12-altitude adjusts {n_alt} R32 tie(s); simulating the "
              f"remaining {16 - n_ko} R32 ties + R16/QF/SF/Final (as_of={as_of})")
        table, diag = knockout.simulate_knockout(
            model, kb, hosts, n_sims=args.n_sims, seed=config.RANDOM_SEED,
            shootout_rates=shoot, rest_mult=rest_mult, elo=live_elo, return_diag=True)
        write_parquet(table, "sim_2026")
        write_probability_csv(table)
        knockout.predict_knockout(table, diag, as_of=as_of, team_features=_tf)
        top = table[~table["eliminated"]].head(5)
        print(f"[simulate] {args.n_sims:,} knockout sims in {time.time() - t0:.1f}s; "
              "top5: " + ", ".join(f"{r.team} {r.p_win:.1%}" for r in top.itertuples()))
        return

    # GROUP PHASE (pre-knockout): condition on played group results, simulate the
    # remaining group fixtures + the (synthetic-slotted) knockouts.
    live = build_live_state(groups, as_of=as_of)
    if live.any_played():
        print(f"[simulate] LIVE conditioning on {live.n_played_total} played "
              f"matches (as_of={as_of}); simulating {live.n_remaining_total} "
              f"remaining group fixtures + all knockouts")
    # one diag-bearing simulation feeds BOTH the championship table and the
    # full-bracket prediction (Part B) so they are mutually consistent.
    table, diag = simulate_wc48(model, groups, hosts,
                                n_sims=args.n_sims, seed=config.RANDOM_SEED,
                                shootout_rates=shoot, return_diag=True, live=live)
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
    figures = plots.make_all(sim, live_asof())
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
    ap.add_argument("--live", action="store_true",
                    help="LIVE update: force-refresh the results backbone and "
                         "condition the prediction on played WC2026 matches")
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
