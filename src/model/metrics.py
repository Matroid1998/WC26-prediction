"""3-way outcome scoring: RPS (headline), log-loss, Brier, accuracy.

Probabilities are ordered (H, D, A); outcomes are 'H'/'D'/'A'.
"""
from __future__ import annotations

import numpy as np

_IDX = {"H": 0, "D": 1, "A": 2}


def _onehot(outcomes) -> np.ndarray:
    y = np.zeros((len(outcomes), 3))
    for i, o in enumerate(outcomes):
        y[i, _IDX[o]] = 1.0
    return y


def rps(probs: np.ndarray, outcomes) -> float:
    """Ranked probability score for ordered 3-way outcomes (lower = better)."""
    p = np.asarray(probs, dtype=float)
    y = _onehot(outcomes)
    cp = np.cumsum(p, axis=1)[:, :2]
    cy = np.cumsum(y, axis=1)[:, :2]
    return float(np.mean(np.sum((cp - cy) ** 2, axis=1) / 2.0))


def log_loss3(probs: np.ndarray, outcomes) -> float:
    p = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
    y = _onehot(outcomes)
    return float(-np.mean(np.sum(y * np.log(p), axis=1)))


def brier3(probs: np.ndarray, outcomes) -> float:
    p = np.asarray(probs, dtype=float)
    y = _onehot(outcomes)
    return float(np.mean(np.sum((p - y) ** 2, axis=1)))


def accuracy3(probs: np.ndarray, outcomes) -> float:
    p = np.asarray(probs, dtype=float)
    pred = p.argmax(axis=1)
    actual = np.array([_IDX[o] for o in outcomes])
    return float(np.mean(pred == actual))


def score_all(probs: np.ndarray, outcomes) -> dict:
    return {
        "rps": round(rps(probs, outcomes), 5),
        "log_loss": round(log_loss3(probs, outcomes), 5),
        "brier": round(brier3(probs, outcomes), 5),
        "accuracy": round(accuracy3(probs, outcomes), 5),
        "n": len(outcomes),
    }
