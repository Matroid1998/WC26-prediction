"""All figures -> reports/figures/. Every plot degrades gracefully (skips with
a warning if its input artifact is missing) so the report stage never hard-fails.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..common import config
from ..common.io import read_parquet

FIG = config.FIGURES


def _save(fig, name: str) -> str | None:
    path = FIG / name
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return str(path.relative_to(config.ROOT))


def fig_champ_probs(sim_table: pd.DataFrame, top: int = 15) -> str | None:
    df = sim_table.nlargest(top, "p_win").iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.barh(df["team"], df["p_win"] * 100, color="#1f6f8b")
    for b, v in zip(bars, df["p_win"] * 100):
        ax.text(b.get_width() + 0.15, b.get_y() + b.get_height() / 2, f"{v:.1f}%",
                va="center", fontsize=8)
    ax.set_xlabel("championship probability (%)")
    ax.set_title("WC2026 championship probabilities (Monte-Carlo)")
    return _save(fig, "fig_champ_probs.png")


def fig_feature_effects(as_of: str) -> str | None:
    try:
        coefs = read_parquet(f"prior_coefs_{as_of.replace('-', '')}")
    except FileNotFoundError:
        return None
    df = coefs.sort_values("net_strength_effect")
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#b23a48" if v < 0 else "#2e6e4e" for v in df["net_strength_effect"]]
    ax.barh(df["feature"], df["net_strength_effect"], color=colors)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("net strength effect (attack coef − def-weakness coef, per SD)")
    ax.set_title(f"Feature → strength-prior effects (as_of {as_of})")
    return _save(fig, "fig_feature_effects.png")


def fig_survival(sim_table: pd.DataFrame, top: int = 12) -> str | None:
    df = sim_table.nlargest(top, "p_win")
    stages = ["p_r32", "p_r16", "p_qf", "p_semi", "p_final", "p_win"]
    labels = ["R32", "R16", "QF", "SF", "Final", "Champion"]
    fig, ax = plt.subplots(figsize=(9, 6))
    M = df[stages].to_numpy() * 100
    im = ax.imshow(M, aspect="auto", cmap="YlGnBu", vmin=0, vmax=100)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(df)), df["team"])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if M[i, j] > 55 else "black")
    fig.colorbar(im, label="P(reach stage) %")
    ax.set_title("Bracket-round survival probabilities (top teams)")
    return _save(fig, "fig_survival.png")


def fig_calibration() -> str | None:
    frames = []
    for year in config.BACKTEST_YEARS:
        try:
            frames.append(read_parquet(f"backtest_match_scores_{year}"))
        except FileNotFoundError:
            pass
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    # pool the three outcome probabilities into (p, hit) pairs
    p = np.concatenate([df["p_home"], df["p_draw"], df["p_away"]])
    hit = np.concatenate([(df["result"] == "H"), (df["result"] == "D"), (df["result"] == "A")]).astype(float)
    bins = np.quantile(p, np.linspace(0, 1, 9))
    bins[0], bins[-1] = 0, 1
    idx = np.clip(np.digitize(p, bins) - 1, 0, len(bins) - 2)
    xs, ys, ns = [], [], []
    for b in range(len(bins) - 1):
        m = idx == b
        if m.sum() >= 5:
            xs.append(p[m].mean()); ys.append(hit[m].mean()); ns.append(m.sum())
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    ax.scatter(xs, ys, s=np.array(ns) * 1.2, color="#1f6f8b", zorder=3, label="binned (2018+2022 finals)")
    ax.plot(xs, ys, color="#1f6f8b", lw=1)
    ax.set_xlabel("predicted probability"); ax.set_ylabel("empirical frequency")
    ax.set_title("Backtest calibration (match 3-way outcomes)")
    ax.legend()
    return _save(fig, "fig_calibration.png")


def fig_elo_timeline(teams: list[str] | None = None) -> str | None:
    try:
        elo = read_parquet("elo_matches", interim=True)
    except FileNotFoundError:
        return None
    if teams is None:
        teams = ["France", "Brazil", "Argentina", "Spain", "England",
                 "Germany", "Portugal", "Netherlands"]
    fig, ax = plt.subplots(figsize=(10, 6))
    for t in teams:
        h = elo[elo["home_team"] == t][["date", "elo_home_post"]].rename(columns={"elo_home_post": "elo"})
        a = elo[elo["away_team"] == t][["date", "elo_away_post"]].rename(columns={"elo_away_post": "elo"})
        ts = pd.concat([h, a]).sort_values("date")
        ts["elo_smooth"] = ts["elo"].rolling(10, min_periods=1).mean()
        ax.plot(ts["date"], ts["elo_smooth"], label=t, lw=1.2)
    ax.legend(ncols=4, fontsize=8)
    ax.set_ylabel("Elo (10-match rolling mean)")
    ax.set_title("Elo timeline 1998-2026 (top teams)")
    return _save(fig, "fig_elo_timeline.png")


def fig_feature_corr(as_of: str) -> str | None:
    try:
        tf = read_parquet(f"team_features_{as_of.replace('-', '')}")
    except FileNotFoundError:
        return None
    num = tf[[c for c in tf.columns
              if not c.endswith("_was_imputed") and c not in ("team", "as_of", "confed")]]
    num = num.apply(pd.to_numeric, errors="coerce")
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iloc[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im)
    ax.set_title(f"Team-feature correlations (as_of {as_of})")
    return _save(fig, "fig_feature_corr.png")


def fig_bracket() -> str | None:
    """Predicted knockout tree R16 -> Final from reports/bracket_prediction.json.

    A readable single-elimination tree: each box is a tie with both teams and the
    favorite's conditional win probability; the favorite is bold/highlighted.
    R32 (32 teams) is too wide to label legibly, so the tree starts at the R16."""
    import json
    path = config.REPORTS / "bracket_prediction.json"
    if not path.exists():
        return None
    bp = json.loads(path.read_text(encoding="utf-8"))
    rounds = {r["round"]: r["matchups"] for r in bp["knockout"]}
    order = [("r16", "Round of 16", 8), ("qf", "Quarter-finals", 4),
             ("sf", "Semi-finals", 2), ("final", "Final", 1)]

    fig, ax = plt.subplots(figsize=(13, 9))
    ax.axis("off")
    col_w = 3.0
    box_h = 0.62
    champ_color, fav_color, und_color = "#b8860b", "#2e6e4e", "#888888"

    # precompute the vertical centre of every match in every column
    centers: dict[int, list[float]] = {}
    for ci, (key_, label, nm) in enumerate(order):
        centers[ci] = list(np.linspace(0, 16, nm * 2 + 1)[1::2][::-1]) if nm > 1 else [8.0]

    for ci, (key_, label, nm) in enumerate(order):
        ms = rounds.get(key_, [])
        x = ci * col_w
        ys = centers[ci]
        ax.text(x + 1.35, 16.8, label, ha="center", va="bottom",
                fontsize=11, fontweight="bold")
        for mi, m in enumerate(ms):
            y = ys[mi]
            fav, p = m["favorite"], m["p_favorite"]
            a, b = m["team_a"], m["team_b"]
            for k, team in enumerate((a, b)):
                ty = y + (0.16 if k == 0 else -0.16)
                is_fav = team == fav
                ax.text(x, ty, team, ha="left", va="center",
                        fontsize=9 if is_fav else 8,
                        fontweight="bold" if is_fav else "normal",
                        color=fav_color if is_fav else und_color)
            ax.text(x + 2.7, y, f"{p:.0%}", ha="right", va="center",
                    fontsize=8, color=fav_color, style="italic")
            ax.plot([x - 0.05, x + 2.7], [y - box_h / 2, y - box_h / 2],
                    color="#cccccc", lw=0.6)
            # connector to the corresponding match in the next round
            if ci + 1 < len(order):
                nx = (ci + 1) * col_w
                ny = centers[ci + 1][mi // 2]
                ax.plot([x + 2.7, nx], [y, ny], color="#dddddd", lw=0.8, zorder=0)

    # champion banner
    champ = bp["predicted_champion"]
    cx = len(order) * col_w
    ax.text(cx, 8.0, f"CHAMPION\n{champ}", ha="center", va="center",
            fontsize=13, fontweight="bold", color=champ_color,
            bbox=dict(boxstyle="round,pad=0.5", fc="#fff8e1", ec=champ_color, lw=2))
    fin = bp["predicted_final"]
    ax.set_title(
        f"WC2026 predicted bracket — champion {champ} "
        f"(final {fin['team_a']} vs {fin['team_b']}, "
        f"fav {fin['favorite']} {fin['p_favorite']:.0%})",
        fontsize=12)
    ax.set_xlim(-0.5, cx + 2.2)
    ax.set_ylim(-0.5, 17.5)
    return _save(fig, "fig_bracket.png")


def fig_knockout() -> str | None:
    """The REAL 2026 knockout tree R32 -> Final from knockout_prediction.json.

    Laid out from the OFFICIAL FIFA match chaining in
    ``data/raw/fixtures/wc2026_bracket.json`` (M73-M104). The 2026 bracket has
    *non-adjacent* feeders (e.g. M90 = winner M73 vs winner M75, skipping M74),
    so every match is positioned at the vertical midpoint of its two ACTUAL
    feeder matches and connectors are drawn to those real feeders — no crossed
    lines, no mislabelled ties. Two-sided: the M101 half-bracket on the left and
    the M102 half-bracket on the right converge on the centred Final. Each tie
    shows both teams (favourite bold) and the favourite's win %; the played
    (LOCKED) tie is marked."""
    import json
    kp_path = config.REPORTS / "knockout_prediction.json"
    br_path = config.RAW / "fixtures" / "wc2026_bracket.json"
    if not kp_path.exists() or not br_path.exists():
        return None
    kp = json.loads(kp_path.read_text(encoding="utf-8"))
    br = json.loads(br_path.read_text(encoding="utf-8"))

    # match-id -> {team_a, team_b, favorite, p_favorite, locked}
    minfo: dict[str, dict] = {}
    for r in kp.get("knockout_tree", []):
        for m in r["matchups"]:
            minfo[m["match"]] = m
    if not minfo:
        return None
    # match-id -> [feeder match ids] (r32 are leaves, absent here)
    children: dict[str, list[str]] = {}
    for key in ("r16", "qf", "sf", "final"):
        for mid, feed in br.get(key, {}).items():
            children[mid] = list(feed)
    rkeys = ("r32", "r16", "qf", "sf", "final")
    round_of = {mid: i for i, key in enumerate(rkeys) for mid in br.get(key, {})}
    root = next(iter(br["final"]))                       # 'M104'
    lc, rc = children[root]                              # M101 (left), M102 (right)

    fav_color, und_color, champ_color, lock_color = "#2e6e4e", "#999999", "#b8860b", "#b23a48"
    # column x by round; left side grows R32->SF, right side mirrors
    L_X = {0: 0.0, 1: 2.6, 2: 5.2, 3: 7.8}
    R_X = {0: 21.0, 1: 18.4, 2: 15.8, 3: 13.2}
    CX = 10.5
    half_w = 2.4                                         # label half-reach for connectors

    ypos: dict[str, float] = {}

    def assign(mid: str, counter: list[int]) -> float:
        """In-order traversal: each R32 leaf gets the next y; parent = mean(children)."""
        ch = children.get(mid)
        if not ch:                                       # R32 leaf
            y = counter[0] + 0.5
            counter[0] += 1
            ypos[mid] = y
            return y
        ys = [assign(c, counter) for c in ch]
        y = sum(ys) / len(ys)
        ypos[mid] = y
        return y

    assign(lc, [0])                                      # left half leaves 0..7
    assign(rc, [0])                                      # right half leaves 0..7
    ypos[root] = (ypos[lc] + ypos[rc]) / 2               # Final centred between the two SFs

    fig, ax = plt.subplots(figsize=(22, 12))
    ax.axis("off")

    def draw(mid: str, side: str) -> None:
        ri = round_of[mid]
        x = (L_X if side == "L" else R_X)[ri]
        y = ypos[mid]
        m = minfo.get(mid, {})
        a, b = m.get("team_a", "?"), m.get("team_b", "?")
        fav, p, locked = m.get("favorite"), m.get("p_favorite", 0.0), m.get("locked", False)
        ha = "left" if side == "L" else "right"
        for k, team in enumerate((a, b)):
            ty = y + (0.22 if k == 0 else -0.22)
            is_fav = team == fav
            ax.text(x, ty, team, ha=ha, va="center",
                    fontsize=9 if is_fav else 8,
                    fontweight="bold" if is_fav else "normal",
                    color=(lock_color if locked and is_fav else
                           (fav_color if is_fav else und_color)))
        lbl = "LOCK" if locked else f"{p:.0%}"
        dx = half_w if side == "L" else -half_w
        ax.text(x + dx, y, lbl, ha=("right" if side == "L" else "left"),
                va="center", fontsize=7.5, style="italic",
                color=lock_color if locked else fav_color)
        # elbow connectors to the ACTUAL feeder matches
        for c in children.get(mid, []):
            cx = (L_X if side == "L" else R_X)[round_of[c]]
            cy = ypos[c]
            c_edge = cx + (half_w if side == "L" else -half_w)
            xm = (c_edge + x) / 2
            ax.plot([c_edge, xm, xm, x], [cy, cy, y, y],
                    color="#cfcfcf", lw=0.8, zorder=0)
            draw(c, side)

    draw(lc, "L")
    draw(rc, "R")

    # round headers
    for ri, name in [(0, "R32"), (1, "R16"), (2, "QF"), (3, "SF")]:
        ax.text(L_X[ri], 8.8, name, ha="left", va="bottom", fontsize=11,
                fontweight="bold", color="#444")
        ax.text(R_X[ri], 8.8, name, ha="right", va="bottom", fontsize=11,
                fontweight="bold", color="#444")
    ax.text(CX, 8.8, "FINAL", ha="center", va="bottom", fontsize=11,
            fontweight="bold", color="#444")

    # centre: Final + champion (connect the two SF nodes to the final)
    fin = minfo.get(root, kp.get("predicted_final", {}))
    champ = kp.get("predicted_champion", fin.get("favorite", "?"))
    yf = ypos[root]
    for sf_mid, side in ((lc, "L"), (rc, "R")):
        edge = (L_X if side == "L" else R_X)[3] + (half_w if side == "L" else -half_w)
        xm = (edge + CX) / 2
        ax.plot([edge, xm, xm, CX], [ypos[sf_mid], ypos[sf_mid], yf, yf],
                color="#cfcfcf", lw=0.8, zorder=0)
    fa, fb, ffav = fin.get("team_a"), fin.get("team_b"), fin.get("favorite")
    ax.text(CX, yf + 0.30, fa, ha="center", va="center", fontsize=10,
            fontweight="bold" if ffav == fa else "normal",
            color=fav_color if ffav == fa else und_color)
    ax.text(CX, yf, "vs", ha="center", va="center", fontsize=8, color="#777")
    ax.text(CX, yf - 0.30, fb, ha="center", va="center", fontsize=10,
            fontweight="bold" if ffav == fb else "normal",
            color=fav_color if ffav == fb else und_color)
    cpw = kp.get("champion_p_win", fin.get("p_favorite", 0.0))
    ax.text(CX, yf - 1.7, f"CHAMPION\n{champ}\n{cpw:.1%}", ha="center", va="center",
            fontsize=13, fontweight="bold", color=champ_color,
            bbox=dict(boxstyle="round,pad=0.5", fc="#fff8e1", ec=champ_color, lw=2))

    sfs = ", ".join(kp.get("predicted_semifinalists", []))
    locked_ties = [m["match"] + " " + m["team_a"] + "-" + m["team_b"]
                   for m in minfo.values() if m.get("locked")]
    lock_note = ("; ".join(locked_ties) + " LOCKED (played)") if locked_ties else "no ties played yet"
    ffav_p = fin.get("p_favorite", 0.0)
    ax.set_title(
        f"WC2026 knockout bracket (conditioned, as_of {kp.get('as_of')}) — "
        f"champion {champ}; final {fa} vs {fb} (fav {ffav} {ffav_p:.0%})\n"
        f"modal semi-finalists: {sfs}   ·   per-tie = favourite's win %   ·   {lock_note}",
        fontsize=12)
    ax.set_xlim(-1.0, 22.5)
    ax.set_ylim(-1.2, 9.6)
    return _save(fig, "fig_knockout.png")


def fig_path_vs_strength() -> str | None:
    """r-8-pathdecomp: actual title prob vs neutral-path (strength-only) title
    prob for the top contenders — exposes how much of each lead is the DRAW."""
    import json
    path = config.REPORTS / "knockout_prediction.json"
    if not path.exists():
        return None
    kp = json.loads(path.read_text(encoding="utf-8"))
    pvs = kp.get("path_vs_strength")
    if not pvs:
        return None
    df = pd.DataFrame(pvs).iloc[::-1]
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(y - 0.2, df["neutral_title_prob"] * 100, height=0.38,
            color="#9ecae1", label="neutral path (strength only)")
    ax.barh(y + 0.2, df["actual_title_prob"] * 100, height=0.38,
            color="#1f6f8b", label="actual (real bracket)")
    for i, r in enumerate(df.itertuples()):
        ax.text(max(r.actual_title_prob, r.neutral_title_prob) * 100 + 0.2, i,
                f"{'+' if r.draw_dividend >= 0 else ''}{r.draw_dividend*100:.1f} pt",
                va="center", fontsize=7.5,
                color="#2e6e4e" if r.draw_dividend >= 0 else "#b23a48")
    ax.set_yticks(y, df["team"])
    ax.set_xlabel("championship probability (%)")
    ax.set_title("Strength vs draw: actual title odds vs a neutral (field-median) path\n"
                 "label = draw dividend (actual − neutral); negative = harder-than-average path")
    ax.legend(loc="lower right", fontsize=9)
    return _save(fig, "fig_path_vs_strength.png")


def fig_geography_fatigue(as_of: str) -> str | None:
    """Round 13: the OVERLOOKED geography-of-fatigue block for the live qualifiers —
    host-league acclimatization (squad players in MLS/Liga MX, the live-prior nudge
    signal) + high-altitude WC2026 match exposure (Mexico City 2240m / Guadalajara
    1566m, the simulator-multiplier signal). Two physiology dimensions the model
    ignored until round 13."""
    import json
    from ..features import build_team_features
    try:
        tf = build_team_features.load(as_of).set_index("team")
    except FileNotFoundError:
        return None
    path = config.REPORTS / "knockout_prediction.json"
    if not path.exists():
        return None
    kp = json.loads(path.read_text(encoding="utf-8"))
    live = [r["team"] for r in kp["advancement"] if not r["eliminated"]]
    hl = pd.to_numeric(tf.get("host_league_acclim"), errors="coerce")
    al = pd.to_numeric(tf.get("altitude_exposure"), errors="coerce")
    if hl is None or al is None:
        return None
    df = pd.DataFrame({"team": live,
                       "host_league": [float(hl.get(t, 0) or 0) for t in live],
                       "altitude": [float(al.get(t, 0) or 0) for t in live]})
    # show the teams that carry ANY geography signal, sorted by host-league count
    df = df[(df["host_league"] > 0) | (df["altitude"] > 0)].sort_values(
        "host_league").reset_index(drop=True)
    if not len(df):
        return None
    hosts = set(config.HOST_NATIONS_2026)
    y = np.arange(len(df))
    fig, axes = plt.subplots(1, 2, figsize=(12, max(4, 0.42 * len(df))))
    colors = ["#b23a48" if t in hosts else "#1f6f8b" for t in df["team"]]
    axes[0].barh(y, df["host_league"], color=colors)
    axes[0].set_yticks(y, df["team"], fontsize=8)
    axes[0].set_xlabel("squad players in host league (MLS / Liga MX)")
    axes[0].set_title("Host-league acclimatization\n(red = host: gets host_gamma, "
                      "excluded from the live nudge)", fontsize=9)
    axes[1].barh(y, df["altitude"], color="#7a5195")
    axes[1].set_yticks(y, df["team"], fontsize=8)
    axes[1].set_xlabel("WC2026 matches played at >=1500m")
    axes[1].set_title("High-altitude exposure\n(Mexico City 2240m / Guadalajara 1566m)",
                      fontsize=9)
    fig.suptitle("Round 13 overlooked factor: geography of fatigue (live qualifiers)",
                 fontsize=11)
    return _save(fig, "fig_geography_fatigue.png")


def make_all(sim_table: pd.DataFrame, as_of: str) -> list[str]:
    import json as _json
    # in the knockout phase the real bracket figure replaces the (group-phase)
    # fig_bracket; otherwise fall back to the pre-knockout predicted bracket.
    ko_path = config.REPORTS / "knockout_prediction.json"
    is_knockout = ko_path.exists() and _json.loads(
        ko_path.read_text(encoding="utf-8")).get("phase") == "knockout"
    figs = [
        fig_champ_probs(sim_table),
        fig_feature_effects(as_of),
        fig_survival(sim_table),
        fig_calibration(),
        fig_elo_timeline(),
        fig_feature_corr(as_of),
        fig_knockout() if is_knockout else fig_bracket(),
        fig_path_vs_strength() if is_knockout else None,
        fig_geography_fatigue(as_of) if is_knockout else None,
    ]
    done = [f for f in figs if f]
    print(f"[plots] wrote {len(done)} figures to {FIG}")
    return done
