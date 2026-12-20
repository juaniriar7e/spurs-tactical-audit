"""Shared pytest fixtures: every test runs against an isolated copy of the data/report layout."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config_loader import ProjectConfig, load_config


def make_isolated_cfg(tmp_path: Path) -> ProjectConfig:
    """Return a ProjectConfig whose data/ and reports/ paths all live under `tmp_path`.

    `root_dir` stays at the repo root so `sql/` and `config/` are still read from the project,
    while every writable path is absolute inside `tmp_path` (pathlib drops the root on `/ abs`).
    """
    base = load_config()
    leagues = {
        **base.leagues,
        "project": {
            **base.leagues["project"],
            "bronze_dir": str(tmp_path / "data" / "bronze"),
            "silver_dir": str(tmp_path / "data" / "silver"),
            "gold_dir": str(tmp_path / "data" / "gold"),
            "duckdb_path": str(tmp_path / "data" / "gold" / "test.duckdb"),
            "reports_dir": str(tmp_path / "reports"),
            "figures_dir": str(tmp_path / "reports" / "figures"),
        },
        # Synthetic seed publishes every contract metric in every season -> evaluate all as full_contract
        "analysis_scope": {
            "full_contract": sorted(
                {*base.leagues["analysis_scope"]["full_contract"], *base.leagues["analysis_scope"]["evolution"]}
            ),
            "evolution": [],  # a season belongs to exactly one scope
        },
    }
    return ProjectConfig(root_dir=base.root_dir, leagues=leagues, weights=base.weights)


@pytest.fixture
def isolated_cfg(tmp_path: Path) -> ProjectConfig:
    cfg = make_isolated_cfg(tmp_path)
    for d in (cfg.bronze_dir, cfg.silver_dir, cfg.gold_dir, cfg.reports_dir, cfg.figures_dir):
        d.mkdir(parents=True, exist_ok=True)
    real_root = load_config().root_dir.resolve()
    for d in (cfg.bronze_dir, cfg.silver_dir, cfg.gold_dir, cfg.duckdb_path.parent, cfg.reports_dir):
        assert real_root not in d.resolve().parents, f"Test path leaked into repo: {d}"
    return cfg
