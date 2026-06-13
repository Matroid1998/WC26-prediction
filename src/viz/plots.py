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


def make_all(sim_table: pd.DataFrame, as_of: str) -> list[str]:
    figs = [
        fig_champ_probs(sim_table),
        fig_feature_effects(as_of),
        fig_survival(sim_table),
        fig_calibration(),
        fig_elo_timeline(),
        fig_feature_corr(as_of),
        fig_bracket(),
    ]
    done = [f for f in figs if f]
    print(f"[plots] wrote {len(done)} figures to {FIG}")
    return done
