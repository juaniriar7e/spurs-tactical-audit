"""Lightweight Python orchestrator: loads YAML config tables via Polars and executes DuckDB SQL Medallion scripts."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from src.config_loader import ProjectConfig, load_config

logger = logging.getLogger(__name__)


def _build_config_frames(cfg: ProjectConfig) -> dict[str, pl.DataFrame]:
    """Convert YAML configs into Polars DataFrames so SQL scripts have zero hardcoded constants."""
    th = cfg.thresholds
    rolling_w = int(cfg.leagues["analytics"]["rolling_window_matches"])
    pos_ref = cfg.leagues.get("position_refinement", {})
    cfg_thresholds = pl.DataFrame(
        [
            {
                "min_minutes_season": float(th["min_minutes_season"]),
                "min_minutes_match_log": float(th["min_minutes_match_log"]),
                "quality_floor_percentile": float(th["quality_floor_percentile"]),
                "fit_quadrant_cutoff": float(th["fit_quadrant_cutoff"]),
                "rolling_window_matches": rolling_w,
                "df_fb_width_pct": float(pos_ref.get("df_fb_width_pct", 0.55)),
                "fw_wam_width_pct": float(pos_ref.get("fw_wam_width_pct", 0.35)),
            }
        ]
    )

    talent_rows: list[dict[str, Any]] = []
    for pos_group, metrics in cfg.talent_weights.items():
        for metric_name, weight in metrics.items():
            talent_rows.append(
                {"pos_group": pos_group, "metric_name": metric_name, "weight": float(weight)}
            )
    cfg_talent_weights = pl.DataFrame(talent_rows)

    tactical_rows: list[dict[str, Any]] = []
    for manager, pos_dict in cfg.tactical_profiles.items():
        for pos_group, metrics in pos_dict.items():
            for metric_name, weight in metrics.items():
                tactical_rows.append(
                    {
                        "manager": manager,
                        "pos_group": pos_group,
                        "metric_name": metric_name,
                        "weight": float(weight),
                    }
                )
    cfg_tactical_weights = pl.DataFrame(tactical_rows)

    dealbreaker_rows: list[dict[str, Any]] = []
    for manager, pos_dict in cfg.dealbreakers.items():
        for pos_group, rules in pos_dict.items():
            for rule in rules:
                dealbreaker_rows.append(
                    {
                        "manager": manager,
                        "pos_group": pos_group,
                        "metric_name": str(rule["metric"]),
                        "operator": str(rule["operator"]),
                        "percentile_threshold": float(rule["percentile_threshold"]),
                        "reason": str(rule["reason"]),
                    }
                )
    cfg_dealbreakers = pl.DataFrame(dealbreaker_rows)

    pos_rows: list[dict[str, str]] = []
    for pos_group, raw_list in cfg.leagues["position_mapping"].items():
        for raw_pos in raw_list:
            pos_rows.append({"raw_pos": str(raw_pos).upper(), "pos_group": str(pos_group)})
    cfg_position_map = pl.DataFrame(pos_rows)

    alias_rows = [
        {"raw_name": str(k).lower().strip(), "canonical_name": str(v).lower().strip()}
        for k, v in cfg.leagues.get("entity_aliases", {}).items()
    ]
    cfg_entity_aliases = (
        pl.DataFrame(alias_rows)
        if alias_rows
        else pl.DataFrame(schema={"raw_name": pl.Utf8, "canonical_name": pl.Utf8})
    )

    cfg_manager_eras = pl.DataFrame(cfg.leagues["manager_eras"])

    scope_rows = [
        {"season": s, "scope": scope}
        for scope, seasons in cfg.leagues.get("analysis_scope", {}).items()
        for s in seasons
    ]
    cfg_analysis_scope = pl.DataFrame(scope_rows, schema={"season": pl.Utf8, "scope": pl.Utf8})
    dup = cfg_analysis_scope.filter(pl.col("season").is_duplicated())["season"].unique().to_list()
    if dup:
        raise ValueError(f"analysis_scope: seasons assigned to more than one scope: {sorted(dup)}")

    team_alias_rows = [
        {"raw_team": str(k).lower().strip(), "canonical_team": str(v).strip()}
        for k, v in cfg.leagues.get("team_aliases", {}).items()
    ]
    cfg_team_aliases = (
        pl.DataFrame(team_alias_rows)
        if team_alias_rows
        else pl.DataFrame(schema={"raw_team": pl.Utf8, "canonical_team": pl.Utf8})
    )

    override_rows = [
        {"override_name": str(k), "pos_group": str(v)}
        for k, v in cfg.leagues.get("position_overrides", {}).items()
    ]
    cfg_position_overrides = (
        pl.DataFrame(override_rows)
        if override_rows
        else pl.DataFrame(schema={"override_name": pl.Utf8, "pos_group": pl.Utf8})
    )

    excluded = [str(p).upper() for p in pos_ref.get("exclude_positions", ["GK"])]
    cfg_excluded_positions = pl.DataFrame({"pos": excluded}, schema={"pos": pl.Utf8})

    return {
        "cfg_thresholds": cfg_thresholds,
        "cfg_talent_weights": cfg_talent_weights,
        "cfg_tactical_weights": cfg_tactical_weights,
        "cfg_dealbreakers": cfg_dealbreakers,
        "cfg_position_map": cfg_position_map,
        "cfg_entity_aliases": cfg_entity_aliases,
        "cfg_manager_eras": cfg_manager_eras,
        "cfg_analysis_scope": cfg_analysis_scope,
        "cfg_team_aliases": cfg_team_aliases,
        "cfg_position_overrides": cfg_position_overrides,
        "cfg_excluded_positions": cfg_excluded_positions,
    }


def _load_bronze_tables(con: duckdb.DuckDBPyConnection, cfg: ProjectConfig) -> None:
    """Load Bronze Parquet files into DuckDB views/tables."""
    bronze_files = {
        "bronze_fbref_season_totals": cfg.bronze_dir / "season_totals" / "fbref_season_totals.parquet",
        "bronze_understat_season_totals": cfg.bronze_dir / "season_totals" / "understat_season_totals.parquet",
        "bronze_fbref_match_logs": cfg.bronze_dir / "match_logs" / "fbref_match_logs.parquet",
        "bronze_understat_match_logs": cfg.bronze_dir / "match_logs" / "understat_match_logs.parquet",
    }
    for table_name, parquet_path in bronze_files.items():
        if not parquet_path.exists():
            raise FileNotFoundError(
                f"Missing Bronze Parquet file: {parquet_path}. Run `spurs-audit ingest` first."
            )
        con.execute(
            f"CREATE OR REPLACE VIEW {table_name} AS SELECT * FROM read_parquet('{parquet_path.as_posix()}')"
        )


def _execute_sql_file(con: duckdb.DuckDBPyConnection, sql_path: Path) -> None:
    """Execute a DuckDB SQL script file."""
    logger.info("Executing SQL script: %s", sql_path.name)
    sql_text = sql_path.read_text(encoding="utf-8")
    con.execute(sql_text)


def build_medallion_pipeline(cfg: ProjectConfig | None = None) -> dict[str, Any]:
    """Run Bronze -> Silver (Parquet + DuckDB) -> Gold (DuckDB) pipeline."""
    cfg = cfg or load_config()
    cfg.silver_dir.mkdir(parents=True, exist_ok=True)
    cfg.gold_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(cfg.duckdb_path))
    try:
        # 1. Materialize YAML config tables inside DuckDB
        for tbl_name, df in _build_config_frames(cfg).items():
            con.register(f"_tmp_{tbl_name}", df.to_arrow())
            con.execute(f"CREATE OR REPLACE TABLE {tbl_name} AS SELECT * FROM _tmp_{tbl_name}")
            con.unregister(f"_tmp_{tbl_name}")

        # 2. Register Bronze Parquet views
        _load_bronze_tables(con, cfg)

        # 3. Execute SQL Silver transformation & persist Silver Parquet
        _execute_sql_file(con, cfg.sql_dir / "silver_clean.sql")
        silver_st_path = cfg.silver_dir / "silver_season_totals.parquet"
        silver_ml_path = cfg.silver_dir / "silver_match_logs.parquet"
        con.execute(
            f"COPY silver_season_totals TO '{silver_st_path.as_posix()}' (FORMAT PARQUET)"
        )
        con.execute(
            f"COPY silver_match_logs TO '{silver_ml_path.as_posix()}' (FORMAT PARQUET)"
        )

        # 4. Execute SQL Gold metrics, Z-scores, percentiles, rolling 5-match, Dealbreakers
        _execute_sql_file(con, cfg.sql_dir / "gold_metrics.sql")

        # 4b. Contrato de Validación y Evolución (FPL match logs), si existe el Parquet
        fpl_path = cfg.bronze_dir / "match_logs" / "fpl_match_logs.parquet"
        evolution_tables: list[str] = []
        if fpl_path.exists():
            con.execute(
                f"CREATE OR REPLACE VIEW bronze_fpl_match_logs AS SELECT * FROM read_parquet('{fpl_path.as_posix()}')"
            )
            _execute_sql_file(con, cfg.sql_dir / "gold_fpl_evolution.sql")
            con.execute(
                f"COPY silver_fpl_match_logs TO '{(cfg.silver_dir / 'silver_fpl_match_logs.parquet').as_posix()}' (FORMAT PARQUET)"
            )
            evolution_tables = [
                "silver_fpl_match_logs",
                "gold_fpl_match_rolling",
                "gold_fpl_player_season",
                "gold_fpl_team_season",
                "gold_evolution_kaggle_basic",
            ]
        else:
            logger.warning("No FPL match logs at %s: evolution tables skipped (run `spurs-audit ingest-fpl`).", fpl_path)

        # 5. Collect summary diagnostics
        summary_tables = [
            "silver_season_totals",
            "silver_match_logs",
            "gold_season_eligible",
            "gold_player_fit_scores",
            "gold_dealbreakers",
            "gold_match_scores",
            "gold_match_rolling",
            "gold_team_match_rolling",
            *evolution_tables,
        ]
        counts = {
            tbl: int(con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            for tbl in summary_tables
        }
        us_season_match_rate = float(
            con.execute(
                "SELECT AVG(CAST(understat_matched AS DOUBLE)) FROM silver_season_totals"
            ).fetchone()[0]
            or 0.0
        )
        us_match_match_rate = float(
            con.execute(
                "SELECT AVG(CAST(understat_matched AS DOUBLE)) FROM silver_match_logs"
            ).fetchone()[0]
            or 0.0
        )
        return {
            "duckdb_path": str(cfg.duckdb_path),
            "silver_season_parquet": str(silver_st_path),
            "silver_match_parquet": str(silver_ml_path),
            "table_counts": counts,
            "understat_season_match_rate": round(us_season_match_rate, 4),
            "understat_match_match_rate": round(us_match_match_rate, 4),
        }
    finally:
        con.close()
