"""Centralized YAML configuration loader (zero hardcoded parameters)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEAGUES_CONFIG = REPO_ROOT / "config" / "leagues_seasons.yaml"
DEFAULT_WEIGHTS_CONFIG = REPO_ROOT / "config" / "metrics_weights.yaml"


@dataclass(frozen=True)
class ProjectConfig:
    """Loaded configuration bundle from config/*.yaml."""

    root_dir: Path
    leagues: dict[str, Any]
    weights: dict[str, Any]

    @property
    def bronze_dir(self) -> Path:
        return self.root_dir / self.leagues["project"]["bronze_dir"]

    @property
    def silver_dir(self) -> Path:
        return self.root_dir / self.leagues["project"]["silver_dir"]

    @property
    def gold_dir(self) -> Path:
        return self.root_dir / self.leagues["project"]["gold_dir"]

    @property
    def duckdb_path(self) -> Path:
        return self.root_dir / self.leagues["project"]["duckdb_path"]

    @property
    def reports_dir(self) -> Path:
        return self.root_dir / self.leagues["project"]["reports_dir"]

    @property
    def figures_dir(self) -> Path:
        return self.root_dir / self.leagues["project"]["figures_dir"]

    @property
    def sql_dir(self) -> Path:
        return self.root_dir / "sql"

    @property
    def random_seed(self) -> int:
        return int(self.leagues["project"]["random_seed"])

    @property
    def thresholds(self) -> dict[str, float]:
        return dict(self.weights["global_thresholds"])

    @property
    def talent_weights(self) -> dict[str, dict[str, float]]:
        return self.weights["talent_score_metrics"]

    @property
    def tactical_profiles(self) -> dict[str, dict[str, dict[str, float]]]:
        return self.weights["tactical_profiles"]

    @property
    def dealbreakers(self) -> dict[str, dict[str, list[dict[str, Any]]]]:
        return self.weights["dealbreakers"]


def load_config(
    leagues_path: Path | None = None,
    weights_path: Path | None = None,
) -> ProjectConfig:
    """Load both YAML configuration files and validate required sections."""
    l_path = leagues_path or DEFAULT_LEAGUES_CONFIG
    w_path = weights_path or DEFAULT_WEIGHTS_CONFIG

    with l_path.open("r", encoding="utf-8") as fh:
        leagues_cfg = yaml.safe_load(fh)
    with w_path.open("r", encoding="utf-8") as fh:
        weights_cfg = yaml.safe_load(fh)

    required_weights_keys = {
        "global_thresholds",
        "talent_score_metrics",
        "tactical_profiles",
        "dealbreakers",
    }
    missing = required_weights_keys - set(weights_cfg.keys())
    if missing:
        raise ValueError(f"metrics_weights.yaml missing required keys: {sorted(missing)}")

    return ProjectConfig(
        root_dir=REPO_ROOT,
        leagues=leagues_cfg,
        weights=weights_cfg,
    )
