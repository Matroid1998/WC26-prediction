"""LIVE tournament state: parse the PLAYED 2026 World Cup matches so the
Monte-Carlo simulator can CONDITION on real results.

Once the tournament is underway, results_raw.parquet contains WC2026 group
matches with actual scores. This module:

1. isolates the played WC2026 group matches (tournament == "FIFA World Cup",
   date >= the tournament opener, both scores present),
2. maps each played match onto its group + the two teams' positions within the
   group's drawn list (so the simulator can lock the right cell of its 4x4
   round-robin),
3. exposes per-group locked results { (i, j) -> (score_i, score_j) } and the
   set of remaining (unplayed) group pairings,
4. computes already-earned points / goals-for / goals-against per team for
   reporting and qualification logic.

Leakage is a non-issue here by design: these are REAL results that have already
happened, and the live ``as_of`` is the day AFTER the most recent of them, so
they are strictly < as_of (the same guard every builder uses). The point of
conditioning is precisely to fold these realized matches into the prediction.

Knockout matches are intentionally NOT locked (the preflight confirms all
knockouts are unplayed); if/when knockout results appear they are ignored by the
group conditioner and would be handled by a future bracket-conditioning pass.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from ..common import config
from ..common.io import read_parquet


@dataclass
class GroupLiveState:
    group: str
    teams: list[str]                                   # drawn order (index 0..3)
    # locked played pairings: (i, j) with i<j -> (goals_i, goals_j)
    played: dict[tuple[int, int], tuple[int, int]] = field(default_factory=dict)
    remaining: list[tuple[int, int]] = field(default_factory=list)

    def n_played(self) -> int:
        return len(self.played)

    def n_remaining(self) -> int:
        return len(self.remaining)


@dataclass
class LiveState:
    as_of: str
    groups: dict[str, GroupLiveState]
    n_played_total: int
    n_remaining_total: int
    last_played_date: str | None

    def any_played(self) -> bool:
        return self.n_played_total > 0


# all 6 unordered pairings of a 4-team group (canonical i<j order)
_GROUP_PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def _played_wc2026_matches(results: pd.DataFrame) -> pd.DataFrame:
    """The played WC2026 group/finals matches (real scores present), 1 row each."""
    start = pd.Timestamp(config.WC2026_TOURNAMENT_START)
    df = results[(results["is_world_cup"]) & (results["date"] >= start)].copy()
    # both scores present == the match was actually played (fetch_results already
    # drops null-score rows, but be defensive in case that policy changes)
    df = df.dropna(subset=["home_score", "away_score"])
    return df


def build_live_state(groups: dict[str, list[str]],
                     results: pd.DataFrame | None = None,
                     as_of: str | None = None) -> LiveState:
    """Parse played WC2026 matches into per-group locked results.

    ``groups`` is the verified WC2026 draw (group -> drawn-order team list).
    Only matches between two teams of the SAME group are locked (the group stage
    is a within-group round robin); any stray cross-group WC row is ignored.
    """
    if results is None:
        results = read_parquet("results_raw", interim=True)
    played = _played_wc2026_matches(results)

    # team -> (group, position-in-group)
    pos: dict[str, tuple[str, int]] = {}
    for g, ts in groups.items():
        for i, t in enumerate(ts):
            pos[t] = (g, i)

    gstates: dict[str, GroupLiveState] = {
        g: GroupLiveState(group=g, teams=list(ts)) for g, ts in groups.items()
    }

    n_played = 0
    last_date = None
    for _, r in played.sort_values("date").iterrows():
        h, a = r["home_team"], r["away_team"]
        if h not in pos or a not in pos:
            continue                              # team not in the 2026 draw
        gh, ih = pos[h]
        ga, ia = pos[a]
        if gh != ga:
            continue                              # not a within-group match
        gs = gstates[gh]
        # canonicalize to (i<j) with the matching score orientation
        if ih < ia:
            key = (ih, ia)
            si, sj = int(r["home_score"]), int(r["away_score"])
        else:
            key = (ia, ih)
            si, sj = int(r["away_score"]), int(r["home_score"])
        if key in gs.played:
            continue                              # already locked (dedupe)
        gs.played[key] = (si, sj)
        n_played += 1
        last_date = r["date"]

    n_remaining = 0
    for gs in gstates.values():
        gs.remaining = [p for p in _GROUP_PAIRS if p not in gs.played]
        n_remaining += len(gs.remaining)

    return LiveState(
        as_of=as_of or config.live_as_of(results),
        groups=gstates,
        n_played_total=n_played,
        n_remaining_total=n_remaining,
        last_played_date=(last_date.strftime("%Y-%m-%d") if last_date is not None else None),
    )


def group_stage_complete(results: pd.DataFrame,
                         groups: dict[str, list[str]]) -> bool:
    """True once every within-group WC2026 fixture has been played.

    A 12x4 tournament has 6 group matches per group = 72 group matches. We count
    PLAYED within-group WC2026 matches (cross-group = knockout, excluded) and
    require all of them to be present. When complete the bracket is fixed and the
    knockout engine takes over from the group-stage simulator."""
    tg = {t: g for g, ts in groups.items() for t in ts}
    expected = sum(len(ts) * (len(ts) - 1) // 2 for ts in groups.values())
    played = _played_wc2026_matches(results)
    n_group = 0
    for _, r in played.iterrows():
        gh, ga = tg.get(r["home_team"]), tg.get(r["away_team"])
        if gh is not None and gh == ga:
            n_group += 1
    return n_group >= expected


def realized_group_points(ls: LiveState) -> pd.DataFrame:
    """Points / GF / GA / GD already EARNED per team from locked games (for
    reporting and qualification status)."""
    rows = []
    for g, gs in ls.groups.items():
        pts = {i: 0 for i in range(4)}
        gf = {i: 0 for i in range(4)}
        ga = {i: 0 for i in range(4)}
        mp = {i: 0 for i in range(4)}
        for (i, j), (si, sj) in gs.played.items():
            gf[i] += si; ga[i] += sj
            gf[j] += sj; ga[j] += si
            mp[i] += 1; mp[j] += 1
            if si > sj:
                pts[i] += 3
            elif si < sj:
                pts[j] += 3
            else:
                pts[i] += 1; pts[j] += 1
        for i, t in enumerate(gs.teams):
            rows.append({
                "group": g, "team": t, "played": mp[i],
                "points": pts[i], "gf": gf[i], "ga": ga[i],
                "gd": gf[i] - ga[i],
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from ..features.build_team_features import tournament_fixture
    fx = tournament_fixture(2026)
    ls = build_live_state(fx["groups"])
    print(f"[live_state] as_of={ls.as_of} last_played={ls.last_played_date}")
    print(f"[live_state] played={ls.n_played_total} remaining={ls.n_remaining_total}")
    for g, gs in ls.groups.items():
        print(f"  group {g}: {gs.n_played()} played, {gs.n_remaining()} remaining")
    print(realized_group_points(ls).to_string(index=False))
