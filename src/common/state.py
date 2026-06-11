"""Loop state for the 10-round A<->B workflow, enabling resume past round 10 or
after an interruption. Persisted to reports/rounds/state.json.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

from .io import read_json, write_json
from .config import ROUNDS

STATE_PATH = ROUNDS / "state.json"


@dataclass
class LoopState:
    last_completed_round: int = 0
    rounds_done: list[int] = field(default_factory=list)
    best_round: int | None = None
    best_mean_rps: float | None = None
    best_config: dict = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)  # [{round, mean_rps, log_loss, top1}]

    def record_round(self, round_no: int, mean_rps: float | None, log_loss: float | None,
                     top1: str | None, config: dict | None = None) -> None:
        if round_no not in self.rounds_done:
            self.rounds_done.append(round_no)
        self.last_completed_round = max(self.last_completed_round, round_no)
        self.history.append({
            "round": round_no, "mean_rps": mean_rps,
            "log_loss": log_loss, "top1": top1,
        })
        if mean_rps is not None and (self.best_mean_rps is None or mean_rps < self.best_mean_rps):
            self.best_mean_rps = mean_rps
            self.best_round = round_no
            self.best_config = config or {}

    def plateaued(self, min_delta: float = 0.002, patience: int = 2) -> bool:
        """True if mean_rps hasn't improved by >= min_delta for `patience` rounds."""
        rps = [h["mean_rps"] for h in self.history if h.get("mean_rps") is not None]
        if len(rps) < patience + 1:
            return False
        recent = rps[-(patience + 1):]
        best_before = min(recent[:-patience])
        best_after = min(recent[-patience:])
        return (best_before - best_after) < min_delta


def load_state() -> LoopState:
    data = read_json(STATE_PATH)
    if not data:
        return LoopState()
    return LoopState(**{k: data.get(k) for k in LoopState().__dataclass_fields__ if data.get(k) is not None})


def save_state(state: LoopState) -> None:
    write_json(asdict(state), STATE_PATH)
