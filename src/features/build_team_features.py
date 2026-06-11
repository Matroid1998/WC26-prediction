"""Per-team feature snapshot at a given ``as_of`` — the input to the strength
prior. Same builder produces 2018-pre / 2022-pre (backtest) and 2026-pre (live)
snapshots by only changing ``as_of`` (+ the tournament fixture providing teams
and hosts).

All features are produced by the registry (src/features/registry.py); fragile
enrichment degrades to NaN + ``*_was_imputed`` flags.
"""
from __future__ import annotations

import pandas as pd

from ..common import config
from ..common.io import read_json, read_parquet, write_parquet
from . import elo_engine
from .registry import Context, build_all

FIXTURES = {
    2018: config.RAW / "fixtures" / "wc2018_groups.json",
    2022: config.RAW / "fixtures" / "wc2022_groups.json",
    2026: config.RAW / "fixtures" / "wc2026_groups.json",
}


def tournament_fixture(year: int) -> dict:
    data = read_json(FIXTURES[year])
    if data is None:
        raise FileNotFoundError(f"missing groups fixture for {year}: {FIXTURES[year]}")
    return data


def _snap_name(as_of: str) -> str:
    return f"team_features_{as_of.replace('-', '')}"


def build(as_of: str, teams: list[str] | None = None, hosts: tuple[str, ...] | None = None,
          results: pd.DataFrame | None = None, *, year: int | None = None,
          offline: bool = False, write: bool = True) -> pd.DataFrame:
    """Build the per-team snapshot. Either pass ``year`` (teams/hosts from the
    tournament fixture) or explicit ``teams`` + ``hosts``."""
    if year is not None:
        fx = tournament_fixture(year)
        teams = sorted({t for g in fx["groups"].values() for t in g})
        hosts = tuple(fx["_meta"]["hosts"])
    assert teams is not None and hosts is not None, "need year= or teams=+hosts="

    if results is None:
        results = read_parquet("results_raw", interim=True)
    cutoff = pd.Timestamp(as_of)
    prior = results[results["date"] < cutoff].copy()
    assert len(prior) > 0 and prior["date"].max() < cutoff, \
        f"leakage guard failed for as_of={as_of}"

    elo_matches = elo_engine.compute_elo(prior)
    elo_snap = elo_engine.ratings_at(as_of, elo_matches)
    ctx = Context(as_of=as_of, teams=list(teams), hosts=tuple(hosts),
                  results=prior, elo=elo_snap, offline=offline,
                  elo_matches=elo_matches)
    feats = build_all(ctx)
    feats.insert(1, "as_of", as_of)

    if write:
        path = write_parquet(feats, _snap_name(as_of))
        n_num = sum(1 for c in feats.columns if not c.endswith("_was_imputed")
                    and c not in ("team", "as_of"))
        print(f"[build_team_features] as_of={as_of}: {len(feats)} teams x {n_num} features -> {path}")
    return feats


def load(as_of: str) -> pd.DataFrame:
    return read_parquet(_snap_name(as_of))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True, choices=(2018, 2022, 2026))
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    build(config.WC_ASOF[args.year], year=args.year, offline=args.offline)
