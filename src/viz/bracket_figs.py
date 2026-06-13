"""Render two presentation figures from the saved 2026 prediction artifacts:

1. ``reports/figures/fig_group_stage.png`` — all 12 groups, per-team stacked
   advance probabilities (P win-group / P runner-up / P qualify-as-3rd / eliminated),
   teams ordered by expected points (the predicted final table).
2. ``reports/figures/fig_bracket.png`` — the predicted knockout bracket as a classic
   two-sided tree (R32 → R16 → QF → SF → Final → Champion), each tie showing the
   favorite (bold) and its conditional win %.

Reads only the committed artifacts (`reports/predicted_group_standings.csv`,
`reports/bracket_prediction.json`). Run: ``py -m src.viz.bracket_figs``.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd

from ..common import config

GROUPS_CSV = config.REPORTS / "predicted_group_standings.csv"
BRACKET_JSON = config.REPORTS / "bracket_prediction.json"
FIG_GROUPS = config.FIGURES / "fig_group_stage.png"
FIG_BRACKET = config.FIGURES / "fig_bracket.png"

# colour palette
C_FIRST = "#1b7837"   # win group
C_SECOND = "#7fbf7b"  # runner-up
C_THIRD = "#f6c244"   # qualify as best-3rd
C_OUT = "#e6e6e6"     # eliminated
C_FAV = "#1b5e9e"     # favourite / advancing team
C_Other = "#555555"


# --------------------------------------------------------------------------- #
# Figure 1 — group stage
# --------------------------------------------------------------------------- #
def plot_group_stage() -> None:
    df = pd.read_csv(GROUPS_CSV)
    groups = sorted(df["group"].unique())
    fig, axes = plt.subplots(3, 4, figsize=(20, 12))
    axes = axes.ravel()

    for ax, g in zip(axes, groups):
        sub = df[df["group"] == g].sort_values("exp_points", ascending=True)  # bottom→top
        teams = sub["team"].tolist()
        y = range(len(teams))
        p1 = sub["p_1st"].to_numpy()
        p2 = sub["p_2nd"].to_numpy()
        p3 = sub["p_best_third"].to_numpy()
        adv = sub["p_advance"].to_numpy()
        out = 1.0 - (p1 + p2 + p3)

        ax.barh(y, p1, color=C_FIRST, label="Win group")
        ax.barh(y, p2, left=p1, color=C_SECOND, label="Runner-up")
        ax.barh(y, p3, left=p1 + p2, color=C_THIRD, label="Qualify (3rd)")
        ax.barh(y, out, left=p1 + p2 + p3, color=C_OUT, label="Eliminated")

        for i, (t, a) in enumerate(zip(teams, adv)):
            ax.text(0.012, i, t, va="center", ha="left", fontsize=9.5,
                    fontweight="bold", color="white" if (p1 + p2)[i] > 0.18 else "black")
            ax.text(0.985, i, f"{a*100:.0f}%", va="center", ha="right", fontsize=9,
                    fontweight="bold", color="#222")

        ax.set_xlim(0, 1)
        ax.set_ylim(-0.6, len(teams) - 0.4)
        ax.set_title(f"Group {g}", fontsize=13, fontweight="bold", loc="left")
        ax.set_yticks([])
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0", "25", "50", "75", "100%"], fontsize=8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(left=False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               fontsize=12, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("FIFA World Cup 2026 — Predicted Group Stage  (P advance to knockouts; bar = how)",
                 fontsize=18, fontweight="bold", y=0.99)
    fig.text(0.5, 0.945,
             "Teams ordered top→bottom by expected points. Right-hand % = total chance to reach the Round of 32. "
             "Monte-Carlo, N=50,000.",
             ha="center", fontsize=11, color="#444")
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    fig.savefig(FIG_GROUPS, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[bracket_figs] wrote {FIG_GROUPS}")


# --------------------------------------------------------------------------- #
# Figure 2 — knockout bracket (two-sided tree, team-matched feeders)
# --------------------------------------------------------------------------- #
def _load_bracket():
    b = json.loads(BRACKET_JSON.read_text())
    ko = {r["round"]: r["matchups"] for r in b["knockout"]}
    return b, ko


def _find_match(matchups, winner):
    for m in matchups:
        if m["favorite"] == winner:
            return m
    # fallback: team present
    for m in matchups:
        if winner in (m["team_a"], m["team_b"]):
            return m
    return None


def _build_subtree(team, round_seq, idx, ko):
    """Recursively build the win-tree for `team` from round_seq[idx] down to r32."""
    rnd = round_seq[idx]
    m = _find_match(ko[rnd], team)
    node = {"round": rnd, "match": m}
    if rnd == "r32" or m is None:
        node["children"] = []
        return node
    nxt = round_seq[idx + 1]
    # team_a and team_b each won a match in the next round down
    node["children"] = [
        _build_subtree(m["team_a"], round_seq, idx + 1, ko),
        _build_subtree(m["team_b"], round_seq, idx + 1, ko),
    ]
    return node


def _assign_leaf_y(node, counter):
    """In-order traversal: give each r32 leaf an increasing y; internal = mean(children)."""
    if not node["children"]:
        node["y"] = counter[0]
        counter[0] += 1
        return node["y"]
    ys = [_assign_leaf_y(c, counter) for c in node["children"]]
    node["y"] = sum(ys) / len(ys)
    return node["y"]


def _draw_match_box(ax, x, y, m, side, leaf=False):
    """Draw a matchup as a two-line box; favourite bold/blue with win %."""
    w, h = 1.92, 0.74
    x0 = x - w / 2
    ax.add_patch(FancyBboxPatch((x0, y - h / 2), w, h,
                                boxstyle="round,pad=0.015,rounding_size=0.06",
                                linewidth=0.8, edgecolor="#b8b8b8", facecolor="white",
                                mutation_aspect=1.0, zorder=3))
    fav, p = m["favorite"], m["p_favorite"]
    ta, tb = m["team_a"], m["team_b"]
    for k, t in enumerate((ta, tb)):
        yy = y + (0.17 if k == 0 else -0.17)
        is_fav = (t == fav)
        ax.text(x0 + 0.07, yy, t, va="center", ha="left", fontsize=8.2,
                fontweight="bold" if is_fav else "normal",
                color=C_FAV if is_fav else C_Other, zorder=4)
        if is_fav:
            ax.text(x + w / 2 - 0.07, yy, f"{p*100:.0f}%", va="center", ha="right",
                    fontsize=7.6, fontweight="bold", color=C_FAV, zorder=4)


def _connect(ax, x_child, y_child, x_parent, y_parent):
    xm = (x_child + x_parent) / 2
    ax.plot([x_child, xm, xm, x_parent], [y_child, y_child, y_parent, y_parent],
            color="#c2c2c2", lw=0.9, zorder=1)


def _draw_side(ax, node, side, col_x):
    """side: 'L' (root at right) or 'R' (mirrored, root at left). col_x maps round->x."""
    rnd = node["round"]
    x = col_x[rnd]
    leaf = not node["children"]
    _draw_match_box(ax, x, node["y"], node["match"], side, leaf=leaf)
    for c in node["children"]:
        _draw_side(ax, c, side, col_x)
        _connect(ax, col_x[c["round"]], c["y"], x, node["y"])


def plot_bracket() -> None:
    b, ko = _load_bracket()
    champ = b["predicted_champion"]
    final = ko["final"][0]
    round_seq = ["final", "sf", "qf", "r16", "r32"]

    # split the field into the two finalists' subtrees (top / bottom half)
    top = _build_subtree(final["team_a"], round_seq, 1, ko)   # team_a's path (from SF down)
    bot = _build_subtree(final["team_b"], round_seq, 1, ko)
    _assign_leaf_y(top, [0])
    _assign_leaf_y(bot, [0])

    # x columns: left side grows R32(0)->SF; centre final; right side SF->R32 mirrored
    left_x = {"r32": 0.0, "r16": 2.2, "qf": 4.4, "sf": 6.6}
    right_x = {"r32": 17.6, "r16": 15.4, "qf": 13.2, "sf": 11.0}
    centre_x = 8.8

    fig, ax = plt.subplots(figsize=(24, 11))
    _draw_side(ax, top, "L", left_x)
    _draw_side(ax, bot, "R", right_x)

    # final box in the centre + champion
    yc = 3.5
    _draw_match_box(ax, centre_x, yc + 0.0, final, "C")
    _connect(ax, left_x["sf"], top["y"], centre_x, yc)
    _connect(ax, right_x["sf"], bot["y"], centre_x, yc)
    # champion banner
    ax.add_patch(FancyBboxPatch((centre_x - 1.35, yc + 1.2), 2.7, 0.72,
                                boxstyle="round,pad=0.02,rounding_size=0.08",
                                linewidth=1.4, edgecolor="#d4af37", facecolor="#fff7df", zorder=5))
    ax.text(centre_x, yc + 1.56, f"★ CHAMPION: {champ} ★", ha="center", va="center",
            fontsize=14, fontweight="bold", color="#9a7b1a", zorder=6)

    # round headers
    headers = [("Round of 32", left_x["r32"]), ("R16", left_x["r16"]), ("QF", left_x["qf"]),
               ("SF", left_x["sf"]), ("FINAL", centre_x), ("SF", right_x["sf"]),
               ("QF", right_x["qf"]), ("R16", right_x["r16"]), ("Round of 32", right_x["r32"])]
    ytop = 8.4
    for label, x in headers:
        ax.text(x, ytop, label, ha="center", va="center", fontsize=11,
                fontweight="bold", color="#333")

    ax.set_xlim(-1.2, 18.8)
    ax.set_ylim(-0.8, 9.2)
    ax.axis("off")
    fig.suptitle("FIFA World Cup 2026 — Predicted Knockout Bracket", fontsize=19,
                 fontweight="bold", y=0.98)
    fig.text(0.5, 0.925,
             "Single most-likely bracket: R32 seeded from the 32 modal qualifiers and slotted into the official FIFA "
             "draw; each tie advances the higher conditional-win team. Bold + % = favourite's conditional win probability.",
             ha="center", fontsize=10.5, color="#444")
    fig.savefig(FIG_BRACKET, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[bracket_figs] wrote {FIG_BRACKET}")


if __name__ == "__main__":
    plot_group_stage()
    plot_bracket()
