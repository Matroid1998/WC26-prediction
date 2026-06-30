"""Dixon-Coles bivariate-Poisson match model + optional GBM ensemble.

Fit strategy (robust + fast):
1. Weighted Poisson GLM for goal rates: each match contributes two
   observations — log E[home goals] = mu + att_home + defw_away + gamma*home,
   log E[away goals] = mu + att_away + defw_home — on a sparse one-hot design
   via sklearn PoissonRegressor (L2 keeps rarely-seen teams near 0 and fixes
   the identifiability of att/defw shifts). ``defw`` = defensive WEAKNESS
   (higher = concedes more).
2. The Dixon-Coles low-score correlation rho is then profiled by 1-D MLE with
   the rates held fixed (standard two-stage DC estimation).

Weights: exponential time decay exp(-xi * years_before_as_of), friendlies
down-weighted. Empirical-Bayes shrinkage toward a feature-driven prior is
applied post-fit via :meth:`DixonColesModel.apply_shrinkage` (see strength.py),
which is how engineered team features move match predictions.

The optional GBM (HistGradientBoosting on pre-match feature differentials)
predicts W/D/L directly and can be blended with the DC probabilities; it is
toggleable and OFF by default.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize_scalar
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor

# defaults (tunable per round; record in the round artifact)
# round 2: xi 0.30 -> 0.10 from the joint xi x n0 backtest grid (src/model/tune.py;
# mean_rps 0.21407 -> 0.2126 pre-GBM). Lower xi kept improving the 128-match
# backtest monotonically but degrades the 2026 holdout below 0.10, so we stop
# at the pre-registered grid optimum rather than the degenerate no-decay edge.
XI_PER_YEAR = 0.10        # time-decay rate; half-life ~ 6.9 years
FRIENDLY_WEIGHT = 0.60    # friendlies carry less signal
ALPHA_L2 = 5e-4           # GLM ridge
MAX_GOALS = 10
ET_MAX_GOALS = 5

GBM_FEATURES = [
    "elo_diff", "form_ppg_diff", "form_gf_diff", "form_ga_diff",
    "rest_diff", "home_adv_active", "is_competitive",
]


def _dc_tau(x: np.ndarray, y: np.ndarray, lam: np.ndarray, mu: np.ndarray, rho: float) -> np.ndarray:
    """Dixon-Coles low-score adjustment factor tau(x, y)."""
    tau = np.ones_like(lam, dtype=float)
    m00 = (x == 0) & (y == 0)
    m01 = (x == 0) & (y == 1)
    m10 = (x == 1) & (y == 0)
    m11 = (x == 1) & (y == 1)
    tau[m00] = 1.0 - lam[m00] * mu[m00] * rho
    tau[m01] = 1.0 + lam[m01] * rho
    tau[m10] = 1.0 + mu[m10] * rho
    tau[m11] = 1.0 - rho
    return np.clip(tau, 1e-10, None)


@dataclass
class DixonColesModel:
    xi: float = XI_PER_YEAR
    friendly_weight: float = FRIENDLY_WEIGHT
    alpha: float = ALPHA_L2
    max_goals: int = MAX_GOALS

    mu: float = 0.0
    gamma: float = 0.0            # home advantage (log-rate)
    rho: float = 0.0
    att: dict = field(default_factory=dict)
    defw: dict = field(default_factory=dict)
    n_eff: dict = field(default_factory=dict)
    shrunk: bool = False
    shrink_n0: float | None = None

    # ----------------------------------------------------------------- fit
    def weights(self, matches: pd.DataFrame) -> np.ndarray:
        w = np.exp(-self.xi * matches["days_to_asof"].to_numpy() / 365.25)
        w = w * np.where(matches["is_friendly"].to_numpy(), self.friendly_weight, 1.0)
        return w

    def fit(self, matches: pd.DataFrame) -> "DixonColesModel":
        """``matches``: match table rows strictly before as_of (build_match_table)."""
        teams = sorted(set(matches["home_team"]) | set(matches["away_team"]))
        tidx = {t: i for i, t in enumerate(teams)}
        T = len(teams)
        n = len(matches)

        hi = matches["home_team"].map(tidx).to_numpy()
        ai = matches["away_team"].map(tidx).to_numpy()
        home_flag = matches["home_adv_active"].to_numpy(dtype=float)
        w = self.weights(matches)

        # two rows per match: [home goals row; away goals row]
        rows = np.repeat(np.arange(2 * n), 2)
        rows = np.concatenate([rows, np.arange(n)])  # + home-flag entries (home rows only)
        cols = np.concatenate([
            np.stack([hi, T + ai], axis=1).ravel(),          # home rows: att_home, defw_away
            np.stack([ai, T + hi], axis=1).ravel(),          # away rows: att_away, defw_home
            np.full(n, 2 * T),                                # home-advantage column
        ])
        # careful: home rows are 0..n-1, away rows n..2n-1
        rows = np.concatenate([
            np.repeat(np.arange(n), 2),
            np.repeat(np.arange(n, 2 * n), 2),
            np.arange(n),
        ])
        vals = np.concatenate([
            np.ones(2 * n), np.ones(2 * n), home_flag,
        ])
        X = sparse.csr_matrix((vals, (rows, cols)), shape=(2 * n, 2 * T + 1))
        y = np.concatenate([matches["home_score"].to_numpy(), matches["away_score"].to_numpy()]).astype(float)
        sw = np.concatenate([w, w])

        glm = PoissonRegressor(alpha=self.alpha, fit_intercept=True, max_iter=500, tol=1e-7)
        glm.fit(X, y, sample_weight=sw)

        coef = glm.coef_
        self.mu = float(glm.intercept_)
        self.gamma = float(coef[2 * T])
        self.att = {t: float(coef[tidx[t]]) for t in teams}
        self.defw = {t: float(coef[T + tidx[t]]) for t in teams}

        # effective (decayed) match count per team
        ne: dict[str, float] = {}
        for t in teams:
            mask = (hi == tidx[t]) | (ai == tidx[t])
            ne[t] = float(w[mask].sum())
        self.n_eff = ne

        # --- stage 2: profile rho with rates fixed -------------------------
        lam, mua = self._rates_arrays(matches)
        hs = matches["home_score"].to_numpy()
        as_ = matches["away_score"].to_numpy()

        def neg_ll(rho: float) -> float:
            tau = _dc_tau(hs, as_, lam, mua, rho)
            return -float(np.sum(w * np.log(tau)))

        res = minimize_scalar(neg_ll, bounds=(-0.2, 0.2), method="bounded")
        self.rho = float(res.x)
        return self

    # ------------------------------------------------------------- predict
    def _team_params(self, team: str) -> tuple[float, float]:
        # unseen team -> weak default (5th percentile of fitted params)
        if team in self.att:
            return self.att[team], self.defw[team]
        atts = np.array(list(self.att.values()))
        defs = np.array(list(self.defw.values()))
        return float(np.percentile(atts, 5)), float(np.percentile(defs, 95))

    def _rates_arrays(self, matches: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        # unseen teams (absent from the fit) get the weak-team fallback
        atts = np.array(list(self.att.values()))
        defs = np.array(list(self.defw.values()))
        att_fb, def_fb = float(np.percentile(atts, 5)), float(np.percentile(defs, 95))
        att_h = matches["home_team"].map(self.att).fillna(att_fb).to_numpy()
        att_a = matches["away_team"].map(self.att).fillna(att_fb).to_numpy()
        def_h = matches["home_team"].map(self.defw).fillna(def_fb).to_numpy()
        def_a = matches["away_team"].map(self.defw).fillna(def_fb).to_numpy()
        home_flag = matches["home_adv_active"].to_numpy(dtype=float)
        lam = np.exp(self.mu + att_h + def_a + self.gamma * home_flag)
        mua = np.exp(self.mu + att_a + def_h)
        return lam, mua

    def rates(self, home: str, away: str, *, neutral: bool = True) -> tuple[float, float]:
        ah, dh = self._team_params(home)
        aa, da = self._team_params(away)
        lam = float(np.exp(self.mu + ah + da + (0.0 if neutral else self.gamma)))
        mu_ = float(np.exp(self.mu + aa + dh))
        return lam, mu_

    def score_matrix(self, lam: float, mu_: float, max_goals: int | None = None,
                     *, dc_correct: bool = True) -> np.ndarray:
        G = (max_goals or self.max_goals) + 1
        ph = poisson.pmf(np.arange(G), lam)
        pa = poisson.pmf(np.arange(G), mu_)
        M = np.outer(ph, pa)
        if dc_correct and abs(self.rho) > 1e-12:
            xs, ys = np.meshgrid(np.arange(2), np.arange(2), indexing="ij")
            lam_g = np.full((2, 2), lam)
            mu_g = np.full((2, 2), mu_)
            M[:2, :2] = M[:2, :2] * _dc_tau(xs, ys, lam_g, mu_g, self.rho)
        s = M.sum()
        return M / s if s > 0 else M

    def outcome_probs(self, home: str, away: str, *, neutral: bool = True) -> tuple[float, float, float]:
        lam, mu_ = self.rates(home, away, neutral=neutral)
        M = self.score_matrix(lam, mu_)
        ph = float(np.tril(M, -1).sum())   # home rows > away cols
        pd_ = float(np.trace(M))
        pa = float(np.triu(M, 1).sum())
        return ph, pd_, pa

    def outcome_probs_df(self, matches: pd.DataFrame) -> np.ndarray:
        """Vectorized (H, D, A) probabilities for a match-table frame."""
        lam, mua = self._rates_arrays(matches)
        G = self.max_goals + 1
        gh = np.arange(G)
        PH = poisson.pmf(gh[None, :], lam[:, None])   # (n, G)
        PA = poisson.pmf(gh[None, :], mua[:, None])
        out = np.zeros((len(matches), 3))
        tri_l = np.tril(np.ones((G, G)), -1)
        eye = np.eye(G)
        tri_u = np.triu(np.ones((G, G)), 1)
        for i in range(len(matches)):
            M = np.outer(PH[i], PA[i])
            if abs(self.rho) > 1e-12:
                xs, ys = np.meshgrid(np.arange(2), np.arange(2), indexing="ij")
                M[:2, :2] *= _dc_tau(xs, ys, np.full((2, 2), lam[i]), np.full((2, 2), mua[i]), self.rho)
            M /= M.sum()
            out[i] = [(M * tri_l).sum(), (M * eye).sum(), (M * tri_u).sum()]
        return out

    def p_advance_from_rates(self, lam: float, mu_: float, *,
                             p_shootout_home: float = 0.5) -> float:
        """P(home advances) given EXPLICIT scoring rates (lam for home, mu_ for
        away), used when a caller has already adjusted the rates (e.g. the r-7-rest
        per-tie fatigue multiplier). Same 90' + ET + shootout resolution as
        :meth:`p_advance_knockout`, which is just this with model-derived rates."""
        M = self.score_matrix(lam, mu_)
        ph = float(np.tril(M, -1).sum())
        pd_ = float(np.trace(M))
        Met = self.score_matrix(lam / 3.0, mu_ / 3.0, max_goals=ET_MAX_GOALS, dc_correct=False)
        ph_et = float(np.tril(Met, -1).sum())
        pd_et = float(np.trace(Met))
        return ph + pd_ * (ph_et + pd_et * p_shootout_home)

    def p_advance_knockout(self, home: str, away: str, *, neutral: bool = True,
                           p_shootout_home: float = 0.5) -> float:
        """P(home advances) = P(win 90') + P(draw)*[P(win ET) + P(ET draw)*p_pen].

        ``p_shootout_home`` is the penalty-shootout win probability for the home
        side (0.5 = fair coin; p-1-05 feeds shrunk shootout skill here)."""
        lam, mu_ = self.rates(home, away, neutral=neutral)
        return self.p_advance_from_rates(lam, mu_, p_shootout_home=p_shootout_home)

    # ----------------------------------------------------------- shrinkage
    def apply_shrinkage(self, prior_att: dict, prior_defw: dict, n0: float) -> "DixonColesModel":
        """Empirical-Bayes: pull each team's att/defw toward the feature prior;
        teams with little (decayed) data move most. Teams absent from the match
        data adopt the prior outright."""
        for t in set(prior_att) | set(self.att):
            pa = prior_att.get(t)
            pdw = prior_defw.get(t)
            if pa is None or pdw is None:
                continue
            ne = self.n_eff.get(t, 0.0)
            a = self.att.get(t, pa)
            d = self.defw.get(t, pdw)
            self.att[t] = (ne * a + n0 * pa) / (ne + n0)
            self.defw[t] = (ne * d + n0 * pdw) / (ne + n0)
        self.shrunk = True
        self.shrink_n0 = n0
        return self

    # ------------------------------------------------------------- persist
    def to_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({
            "xi": self.xi, "friendly_weight": self.friendly_weight, "alpha": self.alpha,
            "max_goals": self.max_goals, "mu": self.mu, "gamma": self.gamma, "rho": self.rho,
            "att": self.att, "defw": self.defw, "n_eff": self.n_eff,
            "shrunk": self.shrunk, "shrink_n0": self.shrink_n0,
        }), encoding="utf-8")
        return p

    @classmethod
    def from_json(cls, path: str | Path) -> "DixonColesModel":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        m = cls(xi=d["xi"], friendly_weight=d["friendly_weight"], alpha=d["alpha"],
                max_goals=d["max_goals"])
        m.mu, m.gamma, m.rho = d["mu"], d["gamma"], d["rho"]
        m.att, m.defw, m.n_eff = d["att"], d["defw"], d["n_eff"]
        m.shrunk, m.shrink_n0 = d.get("shrunk", False), d.get("shrink_n0")
        return m


# ---------------------------------------------------------------------------
# Optional GBM ensemble (toggleable; OFF by default in the pipeline)
# ---------------------------------------------------------------------------
class GBMModel:
    """HistGradientBoosting W/D/L classifier on pre-match differentials."""

    def __init__(self, **kw):
        from sklearn.ensemble import HistGradientBoostingClassifier
        self.clf = HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.06, max_iter=300,
            l2_regularization=1.0, random_state=1998, **kw)

    @staticmethod
    def _X(matches: pd.DataFrame) -> np.ndarray:
        X = matches[GBM_FEATURES].astype(float).copy()
        return X.to_numpy()

    def fit(self, matches: pd.DataFrame, weights: np.ndarray | None = None) -> "GBMModel":
        y = matches["result"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
        self.clf.fit(self._X(matches), y, sample_weight=weights)
        return self

    def outcome_probs_df(self, matches: pd.DataFrame) -> np.ndarray:
        P = self.clf.predict_proba(self._X(matches))
        # ensure column order (H, D, A)
        order = np.argsort(self.clf.classes_)
        return P[:, order]


def blend(p_dc: np.ndarray, p_gbm: np.ndarray, w: float) -> np.ndarray:
    p = (1.0 - w) * p_dc + w * p_gbm
    return p / p.sum(axis=1, keepdims=True)
