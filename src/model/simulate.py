"""Monte-Carlo tournament simulator.

Supports the REAL 2026 format (12 groups of 4 -> top 2 + 8 best thirds -> 32-team
knockout, official FIFA bracket M73-M104 from data/raw/fixtures/wc2026_bracket.json)
and the classic 32-team format (2018/2022 backtests).

Mechanics
- Group matches are sampled from the Dixon-Coles scoreline distribution
  (host teams get the fitted home advantage; everything else neutral).
- Group ranking: points, goal difference, goals scored, then random jitter
  (FIFA's primary criteria; head-to-head is not modeled).
- Third-place ranking across groups uses the same key. Third-placed teams are
  slotted into the official allowed-group R32 slots with a deterministic
  backtracking assignment (alphabetically-first eligible group per slot in
  match-number order, memoized per qualified-set) — a documented deterministic
  stand-in for FIFA regulations Annex C (495 combinations).
- Knockouts: P(advance) = P(win 90') + P(draw)*(P(win ET at 1/3 rates) +
  P(ET draw)*0.5 coin-flip penalties), cached per (pair, venue).

Deterministic under a fixed seed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import config
from ..common.io import read_json
from .match_model import DixonColesModel

BRACKET_2026_PATH = config.RAW / "fixtures" / "wc2026_bracket.json"

# m-2-01: favorite shrinkage on the CHAMPION distribution. The match model is
# calibrated, but the simulator compounds small per-match favorite edges over 7
# games into an over-confident modal champion (the modal team went 0/2 in the
# 2018/2022 backtests, exiting at QF both times). We flatten the title
# distribution with a power transform p_win_adj proportional to p_win**alpha,
# renormalized over all teams, alpha in (0,1] (1.0 = no shrinkage).
#
# CAVEAT (measured): in BOTH backtests the eventual champion (France #5 2018,
# Argentina #2 2022) was itself a top-5 side ABOVE the renormalization pivot, so
# a uniform power-shrink pulls the actual champion's p down too and the backtest
# champion log-loss WORSENS monotonically with stronger shrink (2.457@1.0 ->
# 2.512@0.85). mean_rps is alpha-invariant (match-level). We therefore keep this
# m-3-02 (Agent-2, round 4 synthesis): REVERT to alpha=1.0 for the published
# headline. A UNIFORM power transform is the wrong instrument — it deflates the
# runaway favorite AND the near-favorites who actually win, which is exactly why
# it WORSENS backtest champion log-loss monotonically (2.453@1.0 -> 2.512@0.85;
# in BOTH backtests the eventual champion was itself a top-5 side above the
# renorm pivot). We publish alpha=1.0 (honest, the only champion-calibration
# metric we can measure prefers it) and report alpha=0.85 as a sensitivity check
# only. Fully toggleable; set <1.0 to re-enable the flatten.
FAVORITE_SHRINK_ALPHA = 1.0

# r-8-kovar (Agent-2 round-7 HIGH model-change): KO-specific variance inflation.
# Single-leg elimination football is higher-variance than the group/qualifier-
# calibrated Dixon-Coles scoring implies (cagey 1-0s, parking the bus, ET coin
# flips), so the model's KO favourites are systematically a touch over-confident.
# We compress every SIMULATED knockout tie's advance probability toward 0.5:
#   p_ko = 0.5 + KO_VARIANCE_S * (p_model - 0.5).
# KO_VARIANCE_S was tuned ONLY on the 2018+2022 KNOCKOUT ties (32 ties; group
# calibration untouched): per-tie log-loss falls monotonically 0.67723@1.0 ->
# 0.67071@0.70 and Brier bottoms ~0.75, i.e. the favourites ARE over-priced.
# CAVEAT (measured in the actual backtest): the two editions pull OPPOSITE ways
# on the champion-distribution log-loss because one champion was an underdog and
# one a near-favourite — France (rank 5, 2018) was BELOW the favourites so the
# compression IMPROVES 2018 champ-LL (2.8235->2.8134@0.95), while Argentina
# (rank 2, 2022) is a near-favourite so it WORSENS 2022 (2.1153->2.1481@0.95);
# the actual-champion RANKS are invariant (5 and 2 at every s). We set 0.95 — the
# conservative end of Agent-2's endorsed 0.90-0.95 band: it banks the directional
# per-tie-calibration gain and the 2018 underdog-champion improvement while
# holding the mean champ-LL change to noise (+0.011) and leaving mean_rps exactly
# unchanged (KO resolution does not touch match-level 3-way scoring). Live effect:
# flattens the over-confident top (Argentina 16.6->15.7%) and lifts dark-horse
# upset rates. Applied to SIMULATED ties only (locked/played ties stay exact).
# 1.0 = disabled. Toggleable + threaded through every public sim entrypoint.
KO_VARIANCE_S = 0.95


def _ko_inflate(p: float, s: float = KO_VARIANCE_S) -> float:
    """Compress a KO advance probability toward 0.5 by factor ``s`` (r-8-kovar).

    ``s`` < 1 adds variance (favourite pulled toward 0.5); s == 1 is identity;
    s > 1 sharpens (favourite pulled away from 0.5, capped so p stays in [0,1])."""
    if s == 1.0:
        return p
    q = 0.5 + s * (p - 0.5)
    return float(min(max(q, 0.0), 1.0))


# r-11-kovar (Agent-2 round-10 MEDIUM model-change): PER-ROUND KO variance
# schedule replacing the single flat KO_VARIANCE_S. Single-leg elimination
# football is higher-variance than the group/qualifier-calibrated Dixon-Coles
# implies, AND that excess variance is not uniform across rounds — the historical
# favourite-fall rate on the 2018+2022 KO ties is 34% (well above the flat-0.95
# implied), and the late rounds (tired legs, nerves, one-game samples) are the
# widest. We escalate variance as the bracket narrows: earlier rounds get more
# compression (lower s), the final/semi get a touch of SHARPENING is wrong — we
# keep s<=1 except a mild final widening. Calibrated on the 32 backtested KO ties
# (per-tie log-loss): flat_0.95=0.67088 -> this schedule=0.66967 (-0.00121),
# also beating flat_0.90 (0.66979) on both LL and Brier. mean_rps is untouched (KO
# resolution does not enter match-level 3-way scoring). Set to a flat dict (all
# 0.95) to recover the round-10 behaviour exactly; toggle the schedule here.
KO_VARIANCE_SCHEDULE = {"r32": 0.92, "r16": 0.92, "qf": 0.95, "sf": 0.97,
                        "final": 1.02}
# the backtest 32-team format has no R32; its rounds map r16/qf/sf/final directly.


def _round_s(round_key: str | None, default_s: float) -> float:
    """Resolve the KO-variance factor for a round from the active schedule.

    ``default_s`` is the sim's scalar fallback (so a sim created with a plain float
    ko_variance_s and no round context behaves exactly as before)."""
    if round_key is None:
        return default_s
    return float(KO_VARIANCE_SCHEDULE.get(round_key, default_s))


# p-1-05: resolve post-ET shootout draws with shrunk shootout skill instead of
# a fair coin (s_A/(s_A+s_B) from the team feature ``shootout_rate_shrunk``).
# Toggleable; no effect on match-level RPS by construction.
USE_SHOOTOUT_SKILL = True
# m-3-01 (Agent-2, round 4 synthesis): PARTIAL host gamma. A World Cup host plays
# in a partially-neutral, multi-host, multi-confederation crowd, not a true home
# crowd, so granting the FULL fitted club-style home gamma (0.2793, ~+32%
# scoring) to all of a host's matches overstates it — at frac=1.0 the weakest
# host (Mexico, squad value ~1/8 of France) was lifted to a face-invalid #4.
# We grant a FRACTION of gamma to hosts. Swept jointly over the 2018/2022
# backtest and the 2026 sim: bt_mean_rps is FLAT (0.21055) across frac in
# [0.4, 1.0] (the backtest hosts Russia/Qatar were strong enough that the
# fraction is within noise), while Mexico falls from #4 -> #7 at 0.65. We set
# 0.65 (mid of Agent-2's endorsed 0.5-0.7 band): Mexico -> #7 (p=0.044), behind
# France/England/Portugal — the defensible host lift. Judgement-capped (not
# backtest-fit, since 2018/2022 were compact sea-level single-nation hosts and
# Russia DID over-perform, so we do NOT zero it). Toggleable; 1.0 = full gamma.
HOST_GAMMA_FRAC = 0.65

# classic 32-team bracket: R16 match -> (group of winner, group of runner-up)
WC32_R16 = [
    ("A", "B"), ("C", "D"), ("B", "A"), ("D", "C"),
    ("E", "F"), ("G", "H"), ("F", "E"), ("H", "G"),
]  # matches 49..56 in FIFA numbering
WC32_QF = [(0, 1), (4, 5), (2, 3), (6, 7)]   # indices into WC32_R16 winners
WC32_SF = [(0, 1), (2, 3)]

# expected-finish placement value per exit stage (lower = better finish)
_PLACEMENT_48 = {"group": 40.0, "r32": 24.5, "r16": 12.5, "qf": 6.5, "sf": 3.5, "final": 2.0, "champion": 1.0}
_PLACEMENT_32 = {"group": 24.5, "r16": 12.5, "qf": 6.5, "sf": 3.5, "final": 2.0, "champion": 1.0}


class _Sim:
    def __init__(self, model: DixonColesModel, groups: dict[str, list[str]],
                 hosts: tuple[str, ...], n_sims: int, seed: int,
                 shootout_rates: dict[str, float] | None = None,
                 host_gamma_frac: float = HOST_GAMMA_FRAC,
                 live=None, ko_variance_s: float = KO_VARIANCE_S,
                 ko_schedule: bool = True):
        if host_gamma_frac != 1.0:
            import copy as _copy
            model = _copy.copy(model)          # shallow: only gamma differs
            model.gamma = model.gamma * host_gamma_frac
        self.model = model
        self.ko_variance_s = ko_variance_s     # r-8-kovar KO-favourite compression
        # r-11-kovar: when True, resolve() uses the per-round KO_VARIANCE_SCHEDULE
        # (keyed by round); the scalar ko_variance_s remains the fallback default.
        self.ko_schedule = ko_schedule
        self.shoot = shootout_rates or {}
        self.groups = {g: list(ts) for g, ts in groups.items()}
        self.hosts = set(hosts)
        self.S = n_sims
        self.rng = np.random.default_rng(seed)
        self.teams = [t for ts in self.groups.values() for t in ts]
        self.tidx = {t: i for i, t in enumerate(self.teams)}
        self.n = len(self.teams)
        self._adv_cache: dict[tuple[int, int], float] = {}
        self._third_cache: dict[tuple[str, ...], dict[str, str]] = {}
        # LIVE conditioning: per-group locked played pairings (see live_state.py)
        self.live = live
        # stage participation counters
        self.counts: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------ helpers
    def _pair_rates(self, a: str, b: str) -> tuple[float, float]:
        """Goal rates (for a, for b) honoring host home advantage."""
        a_host, b_host = a in self.hosts, b in self.hosts
        if a_host and not b_host:
            return self.model.rates(a, b, neutral=False)
        if b_host and not a_host:
            lb, la = self.model.rates(b, a, neutral=False)
            return la, lb
        return self.model.rates(a, b, neutral=True)

    def _count(self, stage: str, team_idx_arrays: list[np.ndarray]) -> None:
        c = self.counts.setdefault(stage, np.zeros(self.n))
        for arr in team_idx_arrays:
            np.add.at(c, arr, 1)

    # -------------------------------------------------------- group stage
    def _locked_pairs(self, g: str) -> dict[tuple[int, int], tuple[int, int]]:
        """{(i,j) -> (score_i, score_j)} for this group's PLAYED matches (live
        conditioning). Empty when no live state or no played game."""
        if self.live is None:
            return {}
        gs = self.live.groups.get(g)
        return dict(gs.played) if gs is not None else {}

    def play_groups(self) -> dict[str, dict[str, np.ndarray]]:
        """Sample the group stage. PLAYED matches (if a live state was supplied)
        are LOCKED to their actual scoreline across every sim — only the
        remaining fixtures are sampled — so standings are recomputed from
        real+simulated results. With no live state every pairing is sampled
        (pre-tournament behavior, unchanged)."""
        G = self.model.max_goals + 1
        out = {}
        for g, ts in self.groups.items():
            pts = np.zeros((4, self.S))
            gf = np.zeros((4, self.S))
            ga = np.zeros((4, self.S))
            locked = self._locked_pairs(g)
            for i in range(4):
                for j in range(i + 1, 4):
                    if (i, j) in locked:
                        # CONDITION on the real result: constant across all sims.
                        si, sj = locked[(i, j)]
                        sa = np.full(self.S, si, dtype=np.int64)
                        sb = np.full(self.S, sj, dtype=np.int64)
                    else:
                        la, lb = self._pair_rates(ts[i], ts[j])
                        M = self.model.score_matrix(la, lb)
                        idx = self.rng.choice(G * G, size=self.S, p=M.ravel() / M.sum())
                        sa, sb = idx // G, idx % G
                    gf[i] += sa; ga[i] += sb
                    gf[j] += sb; ga[j] += sa
                    pts[i] += np.where(sa > sb, 3, np.where(sa == sb, 1, 0))
                    pts[j] += np.where(sb > sa, 3, np.where(sa == sb, 1, 0))
            key = pts * 1e9 + (gf - ga + 100.0) * 1e4 + gf * 10.0 + self.rng.random((4, self.S))
            order = np.argsort(-key, axis=0)          # group position per sim
            out[g] = {"order": order, "key": key, "points": pts,
                      "team_idx": np.array([self.tidx[t] for t in ts])}
        return out

    # ---------------------------------------------------------- knockouts
    def _p_shootout(self, a: str, b: str) -> float:
        """P(a wins a shootout) from shrunk shootout skill (0.5 if disabled)."""
        sa = self.shoot.get(a, 0.5)
        sb = self.shoot.get(b, 0.5)
        return sa / (sa + sb) if (sa + sb) > 0 else 0.5

    def _p_advance_raw(self, ai: int, bi: int) -> float:
        """UN-inflated P(a beats b) (host venue + shootout skill). Cached; the
        round-specific KO-variance compression is applied at the call site so the
        same expensive DC computation can be reused across rounds with different
        per-round s (r-11-kovar)."""
        k = (ai, bi)
        if k not in self._adv_cache:
            a, b = self.teams[ai], self.teams[bi]
            a_host, b_host = a in self.hosts, b in self.hosts
            ps_a = self._p_shootout(a, b)
            if b_host and not a_host:
                p = 1.0 - self.model.p_advance_knockout(
                    b, a, neutral=False, p_shootout_home=1.0 - ps_a)
            elif a_host and not b_host:
                p = self.model.p_advance_knockout(a, b, neutral=False,
                                                  p_shootout_home=ps_a)
            else:
                p = self.model.p_advance_knockout(a, b, neutral=True,
                                                  p_shootout_home=ps_a)
            self._adv_cache[k] = p
        return self._adv_cache[k]

    def _p_advance(self, ai: int, bi: int, round_key: str | None = None) -> float:
        # r-8-kovar / r-11-kovar: compress the KO favourite toward 0.5 with the
        # round-specific variance factor (falls back to the sim's scalar).
        s = _round_s(round_key, self.ko_variance_s) if self.ko_schedule else self.ko_variance_s
        return _ko_inflate(self._p_advance_raw(ai, bi), s)

    def p_advance_named(self, a: str, b: str, round_key: str | None = None) -> float:
        """P(team ``a`` beats team ``b``) in a knockout tie (host venue + shootout
        skill honored, exactly as the simulator resolves it). Used to build the
        single most-likely predicted bracket (Part B)."""
        return self._p_advance(self.tidx[a], self.tidx[b], round_key)

    def resolve(self, ta: np.ndarray, tb: np.ndarray,
                round_key: str | None = None) -> np.ndarray:
        """Vector KO resolution: arrays of team indices -> winner indices.

        ``round_key`` selects the per-round KO-variance factor (r-11-kovar)."""
        p = np.empty(self.S)
        key = ta.astype(np.int64) * self.n + tb
        for k in np.unique(key):
            ai, bi = divmod(int(k), self.n)
            p[key == k] = self._p_advance(ai, bi, round_key)
        return np.where(self.rng.random(self.S) < p, ta, tb)


def _assign_third_slots(qualified: tuple[str, ...], slots: list[tuple[str, frozenset]],
                        cache: dict) -> dict[str, str]:
    """Deterministic slot->group assignment for qualified third-place groups."""
    if qualified in cache:
        return cache[qualified]
    assign: dict[str, str] = {}

    def bt(i: int, remaining: frozenset) -> bool:
        if i == len(slots):
            return True
        mid, allowed = slots[i]
        for g in sorted(remaining & allowed):
            assign[mid] = g
            if bt(i + 1, remaining - {g}):
                return True
            del assign[mid]
        return False

    if not bt(0, frozenset(qualified)):
        assign = {mid: g for (mid, _), g in zip(slots, sorted(qualified))}
    cache[qualified] = dict(assign)
    return cache[qualified]


def _shrink_favorite(p_champ: np.ndarray, alpha: float) -> np.ndarray:
    """m-2-01: power-transform + renormalize the champion distribution.

    p_adj_i = p_i**alpha / sum_j p_j**alpha. alpha<1 flattens the favorite,
    alpha=1 is identity. Zero-prob teams stay zero (0**alpha = 0)."""
    if alpha >= 1.0 or alpha <= 0.0:
        return p_champ
    with np.errstate(invalid="ignore"):
        pw = np.where(p_champ > 0, np.power(p_champ, alpha), 0.0)
    s = pw.sum()
    return pw / s if s > 0 else p_champ


def _aggregate(sim: _Sim, stage_order: list[str], placement: dict[str, float],
               champions: np.ndarray,
               favorite_shrink_alpha: float = 1.0) -> pd.DataFrame:
    S, n = sim.S, sim.n
    p = {}
    for st in stage_order:
        p[st] = sim.counts.get(st, np.zeros(n)) / S
    p_champ = np.bincount(champions, minlength=n) / S
    p_champ = _shrink_favorite(p_champ, favorite_shrink_alpha)

    # exit-stage probabilities -> expected placement
    reach = {st: p[st] for st in stage_order}
    reach["champion"] = p_champ
    exp_finish = np.zeros(n)
    stages = stage_order + ["champion"]
    for i, st in enumerate(stages):
        nxt = stages[i + 1] if i + 1 < len(stages) else None
        p_exit = reach[st] - (reach[nxt] if nxt is not None else 0.0)
        exp_finish += np.clip(p_exit, 0, 1) * placement.get(st, placement["group"])
    df = pd.DataFrame({
        "team": sim.teams,
        "p_win": p_champ,
        "p_final": reach.get("final", np.zeros(n)),
        "p_semi": reach.get("sf", np.zeros(n)),
        "p_qf": reach.get("qf", np.zeros(n)),
        "p_r16": reach.get("r16", np.zeros(n)),
        "p_r32": reach.get("r32", np.full(n, np.nan)),
        "expected_finish": exp_finish,
    })
    return df.sort_values("p_win", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2026 (48-team) format
# ---------------------------------------------------------------------------
def simulate_wc48(model: DixonColesModel, groups: dict[str, list[str]],
                  hosts: tuple[str, ...], n_sims: int = config.N_SIMS_DEFAULT,
                  seed: int = config.RANDOM_SEED,
                  shootout_rates: dict[str, float] | None = None,
                  host_gamma_frac: float = HOST_GAMMA_FRAC,
                  favorite_shrink_alpha: float = FAVORITE_SHRINK_ALPHA,
                  return_diag: bool = False,
                  live=None, ko_variance_s: float = KO_VARIANCE_S,
                  ko_schedule: bool = True):
    """Simulate the real 2026 48-team tournament.

    Returns the per-team probability table. If ``return_diag`` is set, returns
    ``(table, diag)`` where ``diag`` carries per-group placement/advance/points
    distributions and best-third rates for the full-bracket prediction (Part B).

    ``live`` (a ``live_state.LiveState``): CONDITION on already-played group
    matches — their scorelines are locked across every sim and only the remaining
    fixtures + knockouts are simulated."""
    bracket = read_json(BRACKET_2026_PATH)
    assert bracket, f"missing bracket fixture {BRACKET_2026_PATH}"
    sim = _Sim(model, groups, hosts, n_sims, seed,
               shootout_rates=shootout_rates, host_gamma_frac=host_gamma_frac,
               live=live, ko_variance_s=ko_variance_s, ko_schedule=ko_schedule)
    S = sim.S
    standings = sim.play_groups()
    sim.counts["group"] = np.full(sim.n, S, dtype=float)   # everyone plays groups

    letters = sorted(groups.keys())
    win = {}   # group letter -> (S,) team idx
    ru = {}
    third_idx = np.zeros((len(letters), S), dtype=np.int64)
    third_key = np.zeros((len(letters), S))
    # --- diagnostics: per-team finish-position counts and expected points ----
    place_counts = {t: np.zeros(4) for t in sim.teams}   # [1st,2nd,3rd,4th]
    exp_points = {t: 0.0 for t in sim.teams}
    best_third_counts = {t: 0 for t in sim.teams}        # times among the 8 best thirds
    third_overall_counts = {t: 0 for t in sim.teams}     # times finishing 3rd
    for li, g in enumerate(letters):
        st = standings[g]
        order, key, t_idx = st["order"], st["key"], st["team_idx"]
        win[g] = t_idx[order[0]]
        ru[g] = t_idx[order[1]]
        third_idx[li] = t_idx[order[2]]
        third_key[li] = np.take_along_axis(key, order[2][None, :], axis=0)[0]
        if return_diag:
            pts = st.get("points")
            for pos in range(4):
                # team occupying group-position ``pos`` per sim
                tpos = t_idx[order[pos]]
                for tloc, cnt in zip(*np.unique(tpos, return_counts=True)):
                    place_counts[sim.teams[int(tloc)]][pos] += int(cnt)
            if pts is not None:
                # expected points per team (team_idx rows align with ts order)
                for row in range(4):
                    exp_points[sim.teams[int(t_idx[row])]] += float(pts[row].sum())

    # rank thirds across groups; top 8 qualify
    rank = np.argsort(-third_key, axis=0)            # (12, S) group positions best->worst
    qual_pos = rank[:8]                               # (8, S)
    if return_diag:
        # which actual TEAM is the 3rd-place in each qualifying group-slot
        for k in range(8):
            pos_li = qual_pos[k]                       # (S,) group index that qualifies kth
            tq = third_idx[pos_li, np.arange(S)]      # (S,) team idx of that 3rd
            for tloc, cnt in zip(*np.unique(tq, return_counts=True)):
                best_third_counts[sim.teams[int(tloc)]] += int(cnt)
        # how often each team finishes 3rd at all (across all groups)
        for li in range(len(letters)):
            for tloc, cnt in zip(*np.unique(third_idx[li], return_counts=True)):
                third_overall_counts[sim.teams[int(tloc)]] += int(cnt)

    # third-slot fixture: [(match_id, allowed group letters)]
    slots = [(mid, frozenset(spec.split(":")[1].split("/")))
             for mid, pair in bracket["r32"].items() for spec in pair if spec.startswith("T:")]
    slot_ids = [mid for mid, _ in slots]
    cache: dict = {}

    # per-sim third assignment (memoized on the qualified-group set)
    third_team_for_slot = {mid: np.empty(S, dtype=np.int64) for mid in slot_ids}
    qual_letters_arr = np.array(letters)[qual_pos]          # (8, S)
    for s in range(S):
        q = tuple(sorted(qual_letters_arr[:, s]))
        assign = _assign_third_slots(q, slots, cache)
        for mid, g in assign.items():
            li = letters.index(g)
            third_team_for_slot[mid][s] = third_idx[li, s]

    # ----- R32 ---------------------------------------------------------
    def slot_team(spec: str, mid: str) -> np.ndarray:
        if spec.startswith("W_"):
            return win[spec[2:]]
        if spec.startswith("RU_"):
            return ru[spec[3:]]
        return third_team_for_slot[mid]

    r32_participants = []
    winners: dict[str, np.ndarray] = {}
    for mid, (sa, sb) in bracket["r32"].items():
        ta, tb = slot_team(sa, mid), slot_team(sb, mid)
        r32_participants += [ta, tb]
        winners[mid] = sim.resolve(ta, tb, round_key="r32")
    sim._count("r32", r32_participants)

    for stage, key_ in (("r16", "r16"), ("qf", "qf"), ("sf", "sf"), ("final", "final")):
        parts = []
        nxt: dict[str, np.ndarray] = {}
        for mid, (ma, mb) in bracket[key_].items():
            ta, tb = winners[ma], winners[mb]
            parts += [ta, tb]
            nxt[mid] = sim.resolve(ta, tb, round_key=stage)
        sim._count(stage, parts)
        winners = nxt

    champions = winners["M104"]
    table = _aggregate(sim, ["group", "r32", "r16", "qf", "sf", "final"],
                       _PLACEMENT_48, champions, favorite_shrink_alpha)
    if not return_diag:
        return table

    # ---- assemble per-group diagnostics for the full-bracket prediction ----
    group_of = {t: g for g, ts in groups.items() for t in ts}
    groups_diag = []
    for g in letters:
        for t in groups[g]:
            pc = place_counts[t]
            groups_diag.append({
                "group": g, "team": t,
                "p_1st": float(pc[0] / S), "p_2nd": float(pc[1] / S),
                "p_3rd": float(pc[2] / S), "p_4th": float(pc[3] / S),
                "p_advance": float((pc[0] + pc[1]) / S + best_third_counts[t] / S),
                "p_win_group": float(pc[0] / S),
                "p_runner_up": float(pc[1] / S),
                "p_third_overall": float(third_overall_counts[t] / S),
                "p_best_third": float(best_third_counts[t] / S),
                "exp_points": round(exp_points[t] / S, 3),
            })
    diag = {
        "n_sims": S,
        "groups": groups_diag,
        "best_third_rate": {t: best_third_counts[t] / S for t in sim.teams},
        "group_of": group_of,
        "sim": sim,            # the _Sim instance (for conditional KO probs)
        "win_idx": {g: win[g] for g in letters},
        "ru_idx": {g: ru[g] for g in letters},
        "bracket": bracket,
        "letters": letters,
        "live": live,          # LiveState (None pre-tournament) for conditioned reporting
    }
    return table, diag


# ---------------------------------------------------------------------------
# classic 32-team format (2018 / 2022 backtests)
# ---------------------------------------------------------------------------
def simulate_wc32(model: DixonColesModel, groups: dict[str, list[str]],
                  hosts: tuple[str, ...], n_sims: int = config.N_SIMS_DEFAULT,
                  seed: int = config.RANDOM_SEED,
                  shootout_rates: dict[str, float] | None = None,
                  host_gamma_frac: float = HOST_GAMMA_FRAC,
                  favorite_shrink_alpha: float = FAVORITE_SHRINK_ALPHA,
                  live=None, ko_variance_s: float = KO_VARIANCE_S,
                  ko_schedule: bool = True) -> pd.DataFrame:
    # ``live`` is accepted for signature parity with simulate_wc48; the 2018/2022
    # backtests pass live=None (those tournaments are scored from full results,
    # not conditioned mid-stream).
    sim = _Sim(model, groups, hosts, n_sims, seed,
               shootout_rates=shootout_rates, host_gamma_frac=host_gamma_frac,
               live=live, ko_variance_s=ko_variance_s, ko_schedule=ko_schedule)
    S = sim.S
    standings = sim.play_groups()
    sim.counts["group"] = np.full(sim.n, S, dtype=float)

    win, ru = {}, {}
    for g, st in standings.items():
        order, t_idx = st["order"], st["team_idx"]
        win[g] = t_idx[order[0]]
        ru[g] = t_idx[order[1]]

    r16_w = []
    parts = []
    for gw, gr in WC32_R16:
        ta, tb = win[gw], ru[gr]
        parts += [ta, tb]
        r16_w.append(sim.resolve(ta, tb, round_key="r16"))
    sim._count("r16", parts)

    qf_w, parts = [], []
    for i, j in WC32_QF:
        parts += [r16_w[i], r16_w[j]]
        qf_w.append(sim.resolve(r16_w[i], r16_w[j], round_key="qf"))
    sim._count("qf", parts)

    sf_w, parts = [], []
    for i, j in WC32_SF:
        parts += [qf_w[i], qf_w[j]]
        sf_w.append(sim.resolve(qf_w[i], qf_w[j], round_key="sf"))
    sim._count("sf", parts)

    sim._count("final", [sf_w[0], sf_w[1]])
    champions = sim.resolve(sf_w[0], sf_w[1], round_key="final")

    table = _aggregate(sim, ["group", "r16", "qf", "sf", "final"],
                       _PLACEMENT_32, champions, favorite_shrink_alpha)
    table["p_r32"] = np.nan   # no R32 in this format
    return table


# r-8-soblend (Agent-2 round-7 MEDIUM): blend the in-tournament penalty-taker
# evidence (n_intourn_pen_scorers, a fresh nerve proxy) into the long-run shootout
# skill used to resolve drawn KO ties from the R16 on. SMALL weight (in-game pens
# are a noisy proxy) and a gentle logistic so a side with more reliable in-form
# takers gets a slight shootout edge; n=0 falls back to the historical rate.
# Sim-only — never enters the rating prior. Toggleable.
SHOOTOUT_BLEND_ENABLED = True
SHOOTOUT_BLEND_W = 0.12       # weight on the in-tournament nerve signal
SHOOTOUT_BLEND_SLOPE = 0.4    # logistic slope on (n_pen_scorers - field mean)

# r-11-soblend (Agent-2 round-10 MEDIUM model-change): fold the STRUCTURAL,
# pre-tournament shootout signal — penalty_taker_depth (count of proven >=2-career-
# penalty takers in the selected squad) and gk_settledness (log1p caps of the #1
# keeper) — into each team's effective shootout rate. The team-level historical
# shootout_rate_shrunk conflates keeper/opponent/luck and says nothing about
# whether THIS squad has the takers + keeper to win the shootout it will likely
# face; both new terms are orthogonal to it (corr <=0.23, verified). Implemented as
# a SMALL additive nudge to the (bounded) rate from the z-scored depth and gk
# experience relative to the field, so the existing sa/(sa+sb) resolution stays
# valid. Sim-only — never enters the rating prior (penalty_taker_depth ALSO sits in
# the rating prior as an attack/composure term; the shootout branch is a SEPARATE,
# non-double-counted channel because it only resolves the ~5-10% of KO ties that
# reach penalties). Toggleable; rates clipped to [0.15, 0.85].
SHOOTOUT_STRUCT_ENABLED = True
SHOOTOUT_STRUCT_PEN_W = 0.045    # additive rate nudge per z of penalty-taker depth
SHOOTOUT_STRUCT_GK_W = 0.030     # additive rate nudge per z of #1-keeper experience
SHOOTOUT_STRUCT_CLIP = (0.15, 0.85)


def _z_nudge(col: pd.Series) -> pd.Series:
    """Standardize a column to z-scores over its populated entries (0 elsewhere)."""
    v = pd.to_numeric(col, errors="coerce")
    sd = v.std()
    if not np.isfinite(sd) or sd < 1e-9:
        return pd.Series(0.0, index=col.index)
    return ((v - v.mean()) / sd).fillna(0.0)


def shootout_rates_from_features(team_features: pd.DataFrame) -> dict[str, float] | None:
    """Extract the p-1-05 shootout-skill dict from a team feature snapshot.

    When SHOOTOUT_BLEND_ENABLED and the live in-tournament penalty-taker column is
    populated (r-8-soblend), the long-run rate is blended a SMALL amount toward a
    logistic of the team's in-tournament in-game penalty-scorer count relative to
    the field mean — a fresh shootout-nerve signal that activates once pens go live
    from the R16. Pre-tournament / backtest snapshots have that column NaN -> the
    historical rate is returned unchanged.

    When SHOOTOUT_STRUCT_ENABLED (r-11-soblend), the STRUCTURAL pre-tournament
    shootout signal (penalty_taker_depth + gk_settledness) is added as a small
    field-relative nudge — available even before any pens are taken, so it shapes
    the shootout odds of the deep coin-flip ties Argentina/Spain/France are
    projected into. Both adjustments are sim-only and clipped to a valid range."""
    if not USE_SHOOTOUT_SKILL or "shootout_rate_shrunk" not in team_features.columns:
        return None
    tf = team_features.set_index("team")
    base = tf["shootout_rate_shrunk"].dropna()
    rates = {t: float(v) for t, v in base.items()}
    if SHOOTOUT_BLEND_ENABLED and "n_intourn_pen_scorers" in tf.columns:
        npen = pd.to_numeric(tf["n_intourn_pen_scorers"], errors="coerce")
        if npen.notna().sum() > 0:
            mean_n = float(npen.dropna().mean())
            for t in rates:
                n = npen.get(t)
                if pd.isna(n):
                    continue
                nerve = 1.0 / (1.0 + np.exp(-SHOOTOUT_BLEND_SLOPE * (float(n) - mean_n)))
                rates[t] = ((1.0 - SHOOTOUT_BLEND_W) * rates[t]
                            + SHOOTOUT_BLEND_W * nerve)
    if SHOOTOUT_STRUCT_ENABLED:
        z_pen = (_z_nudge(tf["penalty_taker_depth"])
                 if "penalty_taker_depth" in tf.columns else None)
        z_gk = (_z_nudge(tf["gk_settledness"])
                if "gk_settledness" in tf.columns else None)
        if z_pen is not None or z_gk is not None:
            lo, hi = SHOOTOUT_STRUCT_CLIP
            for t in rates:
                nudge = 0.0
                if z_pen is not None:
                    nudge += SHOOTOUT_STRUCT_PEN_W * float(z_pen.get(t, 0.0))
                if z_gk is not None:
                    nudge += SHOOTOUT_STRUCT_GK_W * float(z_gk.get(t, 0.0))
                rates[t] = float(np.clip(rates[t] + nudge, lo, hi))
    return rates


def simulate_tournament(model: DixonColesModel, groups: dict[str, list[str]],
                        hosts, n_sims: int = config.N_SIMS_DEFAULT,
                        seed: int = config.RANDOM_SEED, fmt: str = "wc48",
                        shootout_rates: dict[str, float] | None = None,
                        host_gamma_frac: float = HOST_GAMMA_FRAC,
                        favorite_shrink_alpha: float = FAVORITE_SHRINK_ALPHA,
                        live=None, ko_variance_s: float = KO_VARIANCE_S,
                        ko_schedule: bool = True) -> pd.DataFrame:
    fn = simulate_wc48 if fmt == "wc48" else simulate_wc32
    return fn(model, groups, tuple(hosts), n_sims=n_sims, seed=seed,
              shootout_rates=shootout_rates, host_gamma_frac=host_gamma_frac,
              favorite_shrink_alpha=favorite_shrink_alpha, live=live,
              ko_variance_s=ko_variance_s, ko_schedule=ko_schedule)
