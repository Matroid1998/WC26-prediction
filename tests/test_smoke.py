"""Smoke tests for the foundation. Run: py -m pytest tests/test_smoke.py"""
from __future__ import annotations

import json
from pathlib import Path


def test_imports():
    import pandas, numpy, sklearn, scipy, xgboost, requests, bs4, lxml  # noqa: F401
    from src.common import config, http, teamnames, io, state  # noqa: F401


def test_config_constants():
    from src.common import config
    assert config.WINDOW_START == "1998-01-01"
    assert config.WC_ASOF[2018] == "2018-06-13"
    assert config.WC_ASOF[2022] == "2022-11-19"
    assert set(config.HOST_NATIONS_2026) == {"United States", "Canada", "Mexico"}
    assert config.BACKTEST_YEARS == (2018, 2022)


def test_teamnames_canonical():
    from src.common import teamnames
    assert teamnames.canonical("USA") == "United States"
    assert teamnames.canonical("Korea Republic") == "South Korea"
    assert teamnames.canonical("Czech Republic") == "Czechia"
    assert teamnames.canonical("Türkiye") == "Turkey"


def test_wc2026_groups_fixture():
    from src.common import config
    p = config.RAW / "fixtures" / "wc2026_groups.json"
    assert p.exists(), "verified WC2026 groups fixture must be present"
    data = json.loads(p.read_text(encoding="utf-8"))
    groups = data["groups"]
    assert len(groups) == 12
    teams = [t for g in groups.values() for t in g]
    assert len(teams) == 48
    assert len(set(teams)) == 48, "no duplicate teams across groups"
    for host in config.HOST_NATIONS_2026:
        assert host in teams, f"host {host} must be in the draw"


def test_state_plateau_logic():
    from src.common.state import LoopState
    st = LoopState()
    for r, rps in [(1, 0.21), (2, 0.20), (3, 0.205), (4, 0.204)]:
        st.record_round(r, rps, 0.98, "France")
    assert st.best_round == 2
    assert st.plateaued(min_delta=0.002, patience=2) is True
