"""Small IO helpers: parquet/json read+write with directory creation, and the
round-artifact readers/writers used to pass structured data between the two agents.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .config import PROCESSED, INTERIM, ROUNDS


def write_parquet(df: pd.DataFrame, name: str, *, interim: bool = False) -> Path:
    base = INTERIM if interim else PROCESSED
    base.mkdir(parents=True, exist_ok=True)
    path = base / (name if name.endswith(".parquet") else f"{name}.parquet")
    df.to_parquet(path, index=False)
    return path


def read_parquet(name: str, *, interim: bool = False) -> pd.DataFrame:
    base = INTERIM if interim else PROCESSED
    path = base / (name if name.endswith(".parquet") else f"{name}.parquet")
    return pd.read_parquet(path)


def exists_parquet(name: str, *, interim: bool = False) -> bool:
    base = INTERIM if interim else PROCESSED
    path = base / (name if name.endswith(".parquet") else f"{name}.parquet")
    return path.exists()


def write_json(obj: Any, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    return p


def read_json(path: str | Path) -> Any:
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def round_path(round_no: int, agent: str) -> Path:
    """agent in {'agent1','agent2'}."""
    return ROUNDS / f"round_{round_no:02d}_{agent}.json"


def write_round(round_no: int, agent: str, payload: dict) -> Path:
    return write_json(payload, round_path(round_no, agent))


def read_round(round_no: int, agent: str) -> Any:
    return read_json(round_path(round_no, agent))
