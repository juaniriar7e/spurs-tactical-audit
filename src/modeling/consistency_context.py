"""Player match-to-match consistency and contextual splits (Home/Away, Big 6) for Spurs 25/26 vs 26/27.

Reads `silver_fpl_match_logs` from DuckDB and produces:
  1. `gold_fpl_player_consistency`: robust match-level dispersion (median, IQR, mean, std, CV)
     for BPS, BPS/90, xGI, xGI/90, and defensive actions, plus 4 Spanish consistency tiers.
  2. `gold_fpl_context_splits`: match-level team performance (Pts/PJ, GF, GA, xG, xA) segmented
     by venue ('Home' vs 'Away') and opponent tier ('Big 6' vs 'Resto de la Liga').

All thresholds and team lists are read from `config/leagues_seasons.yaml -> analytics.evolution_suite`.
"""

from __future__ import annotations

from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src.config_loader import ProjectConfig, load_config

TARGET_TEAM = "Tottenham Hotspur"
BASELINE_SEASON = "2025-2026"


def _iqr(series: pd.Series) -> float:
    """Interquartile range (Q75 - Q25), returning NaN if no finite values."""
    vals = series.dropna()
    if vals.empty:
        return float("nan")
    return float(vals.quantile(0.75) - vals.quantile(0.25))


def _classify_consistency_tier(
    median_bps: float,
    iqr_bps: float,
    season_med_bps: float,
    season_med_iqr: float,
) -> str:
    """Assign an honest Spanish consistency tier via season-specific median split."""
    if pd.isna(median_bps) or pd.isna(iqr_bps):
        return "Sin Datos"
    high_level = median_bps >= season_med_bps
    low_variance = iqr_bps <= season_med_iqr
    if high_level and low_variance:
        return "Consistente Élite"
    if high_level and not low_variance:
        return "Volátil / Boom-or-Bust"
    if not high_level and low_variance:
        return "Estable de Rol"
    return "Irregular Bajo"


def _build_player_consistency(
    matches_df: pd.DataFrame,
    min_minutes_match: float,
    min_matches_2526: int,
    min_matches_2627: int,
    live_season: str,
) -> pd.DataFrame:
    """Compute `gold_fpl_player_consistency` from Spurs silver match logs."""
    eligible = matches_df[matches_df["minutes"] >= min_minutes_match].copy()
    if eligible.empty:
        return pd.DataFrame()

    # Def actions per match = tackles + CBI + recoveries (stay NaN if all 3 are NaN)
    def_cols = ["tackles", "clearances_blocks_interceptions", "recoveries"]
    eligible["def_actions"] = eligible[def_cols].sum(axis=1, min_count=1)

    rows: list[dict[str, Any]] = []
    for (season, player_name, pos_group), grp in eligible.groupby(
        ["season", "player_name", "fpl_pos_group"], dropna=False
    ):
        n_matches = int(len(grp))
        min_req = min_matches_2627 if str(season) == live_season else min_matches_2526
        if n_matches < min_req:
            continue

        mean_bps = float(grp["bps"].mean()) if grp["bps"].notna().any() else float("nan")
        std_bps = float(grp["bps"].std(ddof=1)) if grp["bps"].notna().sum() > 1 else 0.0
        cv_bps = float(std_bps / mean_bps) if (np.isfinite(mean_bps) and mean_bps > 0) else float("nan")

        era_mgr = str(grp["era_manager"].dropna().mode().iloc[0]) if grp["era_manager"].notna().any() else ""

        rows.append(
            {
                "season": str(season),
                "era_manager": era_mgr,
                "player_name": str(player_name),
                "fpl_pos_group": str(pos_group),
                "matches_45plus": n_matches,
                "total_minutes": round(float(grp["minutes"].sum()), 1),
                "median_bps": round(float(grp["bps"].median()), 4) if grp["bps"].notna().any() else np.nan,
                "iqr_bps": round(_iqr(grp["bps"]), 4),
                "mean_bps": round(mean_bps, 4) if np.isfinite(mean_bps) else np.nan,
                "std_bps": round(std_bps, 4) if np.isfinite(std_bps) else np.nan,
                "cv_bps": round(cv_bps, 4) if np.isfinite(cv_bps) else np.nan,
                "median_bps_per_90": (
                    round(float(grp["bps_per_90"].median()), 4) if grp["bps_per_90"].notna().any() else np.nan
                ),
                "iqr_bps_per_90": round(_iqr(grp["bps_per_90"]), 4),
                "median_xgi": (
                    round(float(grp["expected_goal_involvements"].median()), 4)
                    if grp["expected_goal_involvements"].notna().any()
                    else np.nan
                ),
                "iqr_xgi": round(_iqr(grp["expected_goal_involvements"]), 4),
                "median_xgi_per_90": (
                    round(float(grp["xgi_per_90"].median()), 4) if grp["xgi_per_90"].notna().any() else np.nan
                ),
                "median_def_actions": (
                    round(float(grp["def_actions"].median()), 4) if grp["def_actions"].notna().any() else np.nan
                ),
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    # Season-specific median split for honest within-era tiering
    med_bps_by_season = out.groupby("season")["median_bps"].median().to_dict()
    med_iqr_by_season = out.groupby("season")["iqr_bps"].median().to_dict()

    out["consistency_tier"] = [
        _classify_consistency_tier(
            r["median_bps"],
            r["iqr_bps"],
            float(med_bps_by_season[r["season"]]),
            float(med_iqr_by_season[r["season"]]),
        )
        for _, r in out.iterrows()
    ]

    return out.sort_values(
        ["season", "median_bps", "iqr_bps"], ascending=[True, False, True]
    ).reset_index(drop=True)


def _build_context_splits(
    matches_df: pd.DataFrame,
    big_six_teams: list[str],
) -> pd.DataFrame:
    """Compute `gold_fpl_context_splits` at match level, matching `gold_fpl_team_season`."""
    if matches_df.empty:
        return pd.DataFrame()

    per_fixture = (
        matches_df.groupby(
            ["season", "era_manager", "fixture", "match_date", "opponent", "venue"],
            dropna=False,
        )
        .agg(
            team_goals=("team_goals", "max"),
            opp_goals=("opp_goals", "max"),
            result=("result", "max"),
            match_xg=("expected_goals", "sum"),
            match_xa=("expected_assists", "sum"),
        )
        .reset_index()
    )

    per_fixture["match_pts"] = per_fixture["result"].map({"W": 3.0, "D": 1.0}).fillna(0.0)
    big_six_set = {t.strip().lower() for t in big_six_teams}
    per_fixture["opponent_tier"] = np.where(
        per_fixture["opponent"].astype(str).str.strip().str.lower().isin(big_six_set),
        "Big 6",
        "Resto de la Liga",
    )

    split_frames: list[pd.DataFrame] = []
    for split_type, col in (("venue", "venue"), ("opponent_tier", "opponent_tier")):
        grp = (
            per_fixture.groupby(["season", "era_manager", col], dropna=False)
            .agg(
                n_matches=("fixture", "count"),
                pts_per_match=("match_pts", "mean"),
                gf_per_match=("team_goals", "mean"),
                ga_per_match=("opp_goals", "mean"),
                xg_per_match=("match_xg", "mean"),
                xa_per_match=("match_xa", "mean"),
            )
            .reset_index()
            .rename(columns={col: "split_value"})
        )
        grp["split_type"] = split_type
        grp["xg_diff_hint"] = grp["gf_per_match"] - grp["ga_per_match"]
        split_frames.append(grp)

    out = pd.concat(split_frames, ignore_index=True)
    col_order = [
        "season",
        "era_manager",
        "split_type",
        "split_value",
        "n_matches",
        "pts_per_match",
        "gf_per_match",
        "ga_per_match",
        "xg_per_match",
        "xa_per_match",
        "xg_diff_hint",
    ]
    out = out[col_order].sort_values(["season", "split_type", "split_value"]).reset_index(drop=True)
    for c in ("pts_per_match", "gf_per_match", "ga_per_match", "xg_per_match", "xa_per_match", "xg_diff_hint"):
        out[c] = out[c].round(4)
    return out


def run_consistency_and_context(
    cfg: ProjectConfig | None = None,
    write_to_db: bool = True,
) -> dict[str, pd.DataFrame]:
    """Build player consistency and contextual split Gold tables for Spurs 25/26 vs 26/27.

    Parameters
    ----------
    cfg:
        Loaded project configuration. Defaults to `load_config()`.
    write_to_db:
        When True, writes `gold_fpl_player_consistency` and `gold_fpl_context_splits` to DuckDB.
        When False, opens DuckDB with `read_only=True` and returns the DataFrames only.
    """
    cfg = cfg or load_config()
    evo_cfg = cfg.leagues["analytics"]["evolution_suite"]
    big_six_teams = list(evo_cfg["big_six_teams"])
    min_minutes_match = float(evo_cfg["min_minutes_match"])
    min_matches_2526 = int(evo_cfg["min_matches_2526"])
    min_matches_2627 = int(evo_cfg["min_matches_2627"])
    live_season = str(evo_cfg["dezerbi_live_season_canonical"])

    con = duckdb.connect(str(cfg.duckdb_path), read_only=not write_to_db)
    try:
        matches_df = con.execute(
            """
            SELECT
                season,
                era_manager,
                fpl_element,
                player_name,
                fpl_pos_group,
                fixture,
                match_date,
                opponent,
                venue,
                team_goals,
                opp_goals,
                result,
                minutes,
                bps,
                bps_per_90,
                expected_goals,
                expected_assists,
                expected_goal_involvements,
                xgi_per_90,
                tackles,
                clearances_blocks_interceptions,
                recoveries
            FROM silver_fpl_match_logs
            WHERE team = ?
              AND season IN (?, ?)
            """,
            [TARGET_TEAM, BASELINE_SEASON, live_season],
        ).df()

        consistency_df = _build_player_consistency(
            matches_df=matches_df,
            min_minutes_match=min_minutes_match,
            min_matches_2526=min_matches_2526,
            min_matches_2627=min_matches_2627,
            live_season=live_season,
        )
        context_df = _build_context_splits(
            matches_df=matches_df,
            big_six_teams=big_six_teams,
        )

        if write_to_db:
            if not consistency_df.empty:
                con.register("_tmp_player_consistency", consistency_df)
                con.execute(
                    "CREATE OR REPLACE TABLE gold_fpl_player_consistency AS SELECT * FROM _tmp_player_consistency"
                )
                con.unregister("_tmp_player_consistency")
            if not context_df.empty:
                con.register("_tmp_context_splits", context_df)
                con.execute(
                    "CREATE OR REPLACE TABLE gold_fpl_context_splits AS SELECT * FROM _tmp_context_splits"
                )
                con.unregister("_tmp_context_splits")

        return {
            "player_consistency": consistency_df,
            "context_splits": context_df,
        }
    finally:
        con.close()
