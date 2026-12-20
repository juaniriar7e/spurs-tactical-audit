"""European Big-5 Basic Radar (2025/26 & 2026/27) + k-NN Cross-Validation.

Reads the 102-column Kaggle Big-5 player CSVs directly for `2025-2026` and `2026-2027`
(where FBref stopped publishing advanced Passing/GCA/Defense/Possession tables),
filters out goalkeepers and players below YAML-configured minimum minutes
(`min_minutes_european_radar_2526`, `min_minutes_european_radar_2627`), and computes
comparable basic efficacy & intensity metrics plus positional/season percentiles.

Cross-validates all 2024/25 k-NN scouting recommendations (`gold_scouting_recommendations`)
against their real 2025/26 and 2026/27 club/minutes/efficacy/intensity evolution.
"""

from __future__ import annotations

import re
import unicodedata

import duckdb
import numpy as np
import pandas as pd

from src.config_loader import ProjectConfig, load_config

RADAR_SOURCES = [
    ("2025-2026", "players_data-2025_2026.csv", "min_minutes_european_radar_2526"),
    ("2026-2027", "players_data-2026_2027.csv", "min_minutes_european_radar_2627"),
]

REQUIRED_COLS = [
    "Player",
    "Squad",
    "Comp",
    "Pos",
    "Age",
    "Min",
    "90s",
    "Gls",
    "Ast",
    "Sh",
    "SoT",
    "TklW",
    "Int",
    "Crs",
    "Fls",
    "Fld",
]


def _normalize_name(name: str | None) -> str:
    """Lowercase, strip accents, and collapse punctuation/hyphens to single spaces."""
    if not name or not isinstance(name, str):
        return ""
    decomposed = unicodedata.normalize("NFKD", name)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", ascii_only.lower()).strip()


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    """Elementwise division returning NaN where denominator is 0 or null."""
    den_num = pd.to_numeric(den, errors="coerce")
    num_num = pd.to_numeric(num, errors="coerce")
    return np.where((den_num > 0) & pd.notna(den_num), num_num / den_num, np.nan)


def _primary_pos_group(pos: str | None) -> str:
    """Map raw FBref/Kaggle position string (e.g. 'DF,MF') to coarse group."""
    if not isinstance(pos, str) or not pos.strip():
        return "UNK"
    primary = pos.split(",")[0].strip().upper()
    if primary.startswith("GK"):
        return "GK"
    if primary.startswith("DF"):
        return "DF"
    if primary.startswith("MF"):
        return "MF"
    if primary.startswith("FW"):
        return "FW"
    return primary


def _load_radar_season(
    cfg: ProjectConfig,
    season: str,
    filename: str,
    min_minutes: float,
) -> pd.DataFrame:
    """Load and compute basic efficacy/intensity radar metrics for one Kaggle season CSV."""
    path = cfg.bronze_dir / "kaggle" / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing Kaggle Big-5 CSV: {path}")

    df = pd.read_csv(path, usecols=REQUIRED_COLS)

    # Normalize numeric columns safely.
    for col in ["Age", "Min", "90s", "Gls", "Ast", "Sh", "SoT", "TklW", "Int", "Crs", "Fls", "Fld"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Exclude goalkeepers and enforce minimum minutes threshold from YAML.
    df = df[~df["Pos"].fillna("").str.strip().str.upper().str.startswith("GK")].copy()
    df = df[df["Min"].fillna(0.0) >= min_minutes].copy()

    # Standardize club aliases (e.g., Tottenham -> Tottenham Hotspur).
    team_aliases = cfg.leagues.get("team_aliases", {})
    df["Squad"] = df["Squad"].astype(str).str.strip().replace(team_aliases)
    df["season"] = season
    df["pos_coarse"] = df["Pos"].apply(_primary_pos_group)
    df["norm_name"] = df["Player"].apply(_normalize_name)

    # Aggregate defensively if duplicate (season, Player, Squad) rows appear.
    agg_cols = {
        "Comp": "first",
        "Pos": "first",
        "pos_coarse": "first",
        "Age": "max",
        "Min": "sum",
        "90s": "sum",
        "Gls": "sum",
        "Ast": "sum",
        "Sh": "sum",
        "SoT": "sum",
        "TklW": "sum",
        "Int": "sum",
        "Crs": "sum",
        "Fls": "sum",
        "Fld": "sum",
        "norm_name": "first",
    }
    df = (
        df.groupby(["season", "Player", "Squad"], as_index=False)
        .agg(agg_cols)
        .rename(
            columns={
                "Player": "player_name",
                "Squad": "squad",
                "Comp": "league",
                "Pos": "pos_raw",
                "Age": "age",
                "Min": "minutes",
                "90s": "nineties",
            }
        )
    )

    # Derived efficacy & intensity metrics.
    df["gls_per_sot"] = _safe_div(df["Gls"], df["SoT"])
    df["sot_pct"] = 100.0 * _safe_div(df["SoT"], df["Sh"])
    df["def_intensity_per_90"] = _safe_div(df["TklW"].fillna(0.0) + df["Int"].fillna(0.0), df["nineties"])
    df["crs_per_90"] = _safe_div(df["Crs"], df["nineties"])
    df["fouls_won_ratio"] = _safe_div(df["Fld"], df["Fls"])
    df["gls_per_90"] = _safe_div(df["Gls"], df["nineties"])
    df["ast_per_90"] = _safe_div(df["Ast"], df["nineties"])
    df["sh_per_90"] = _safe_div(df["Sh"], df["nineties"])

    # Positional/season percentiles (0-1 scale).
    grp = df.groupby(["season", "pos_coarse"])
    df["def_intensity_pct"] = grp["def_intensity_per_90"].rank(pct=True, na_option="keep")
    df["sot_pct_rank"] = grp["sot_pct"].rank(pct=True, na_option="keep")
    df["gls_per_sot_pct"] = grp["gls_per_sot"].rank(pct=True, na_option="keep")
    df["crs_per_90_pct"] = grp["crs_per_90"].rank(pct=True, na_option="keep")
    df["fouls_won_pct"] = grp["fouls_won_ratio"].rank(pct=True, na_option="keep")

    return df


def _pick_best_club_row(df: pd.DataFrame) -> pd.DataFrame:
    """For players transferred mid-season (multiple squads), keep the row with most minutes."""
    if df.empty:
        return df
    return (
        df.sort_values(["norm_name", "minutes"], ascending=[True, False])
        .drop_duplicates(subset=["norm_name"], keep="first")
        .copy()
    )


def _validation_status(row: pd.Series) -> str:
    """Assign honest Spanish validation status across 25/26 and 26/27."""
    has_2526 = pd.notna(row.get("min_2526"))
    has_2627 = pd.notna(row.get("min_2627"))
    if not has_2526 and not has_2627:
        return "Fuera de Big-5 / < Min"

    pos_group = str(row.get("pos_group", ""))
    def_pcts = [v for v in [row.get("def_intensity_pct_2526"), row.get("def_intensity_pct_2627")] if pd.notna(v)]
    gls_pcts = [v for v in [row.get("gls_per_sot_pct_2526"), row.get("gls_per_sot_pct_2627")] if pd.notna(v)]
    sot_pcts = [v for v in [row.get("sot_pct_rank_2526"), row.get("sot_pct_rank_2627")] if pd.notna(v)]
    crs_pcts = [v for v in [row.get("crs_per_90_pct_2526"), row.get("crs_per_90_pct_2627")] if pd.notna(v)]
    fld_pcts = [v for v in [row.get("fouls_won_pct_2526"), row.get("fouls_won_pct_2627")] if pd.notna(v)]

    if pos_group in {"ST", "W_AM"}:
        key_scores = gls_pcts + sot_pcts + fld_pcts
    elif pos_group == "FB":
        key_scores = def_pcts + crs_pcts
    else:  # CB, CM
        key_scores = def_pcts + fld_pcts

    if not key_scores:
        return "Fuera de Big-5 / < Min"

    avg_pct = float(np.mean(key_scores))
    max_pct = float(np.max(key_scores))
    if avg_pct >= 0.50 or max_pct >= 0.70:
        return "Validado en 25/26–26/27"
    return "Regresión / Baja Eficacia"


def run_european_radar_2527(
    cfg: ProjectConfig | None = None,
    write_to_db: bool = True,
) -> dict[str, pd.DataFrame]:
    """Build `gold_european_radar_basic` and `gold_knn_validation_2527`."""
    cfg = cfg or load_config()
    evo_cfg = cfg.leagues["analytics"]["evolution_suite"]

    frames: list[pd.DataFrame] = []
    for season, filename, min_key in RADAR_SOURCES:
        min_minutes = float(evo_cfg[min_key])
        frames.append(_load_radar_season(cfg, season, filename, min_minutes))

    radar_df = pd.concat(frames, ignore_index=True)

    con = duckdb.connect(str(cfg.duckdb_path), read_only=not write_to_db)
    try:
        recs = con.execute(
            """
            SELECT
                target_manager,
                scenario,
                pos_group,
                rank,
                player_id,
                player_name,
                team AS team_2425,
                league AS league_2425,
                age AS age_2425,
                minutes AS minutes_2425,
                talent_percentile AS talent_pct_2425,
                tactical_fit_percentile AS fit_pct_2425,
                perfect_fit_score AS pfs_2425
            FROM gold_scouting_recommendations
            ORDER BY target_manager, pos_group, rank
            """
        ).df()

        recs["norm_name"] = recs["player_name"].apply(_normalize_name)

        r25 = _pick_best_club_row(radar_df[radar_df["season"] == "2025-2026"])
        r26 = _pick_best_club_row(radar_df[radar_df["season"] == "2026-2027"])

        keep_25 = {
            "norm_name": "norm_name",
            "squad": "squad_2526",
            "league": "league_2526",
            "minutes": "min_2526",
            "gls_per_90": "gls_per_90_2526",
            "ast_per_90": "ast_per_90_2526",
            "sh_per_90": "sh_per_90_2526",
            "gls_per_sot": "gls_per_sot_2526",
            "sot_pct": "sot_pct_2526",
            "def_intensity_per_90": "def_intensity_2526",
            "crs_per_90": "crs_per_90_2526",
            "fouls_won_ratio": "fouls_won_ratio_2526",
            "def_intensity_pct": "def_intensity_pct_2526",
            "sot_pct_rank": "sot_pct_rank_2526",
            "gls_per_sot_pct": "gls_per_sot_pct_2526",
            "crs_per_90_pct": "crs_per_90_pct_2526",
            "fouls_won_pct": "fouls_won_pct_2526",
        }
        keep_26 = {
            "norm_name": "norm_name",
            "squad": "squad_2627",
            "league": "league_2627",
            "minutes": "min_2627",
            "gls_per_90": "gls_per_90_2627",
            "ast_per_90": "ast_per_90_2627",
            "sh_per_90": "sh_per_90_2627",
            "gls_per_sot": "gls_per_sot_2627",
            "sot_pct": "sot_pct_2627",
            "def_intensity_per_90": "def_intensity_2627",
            "crs_per_90": "crs_per_90_2627",
            "fouls_won_ratio": "fouls_won_ratio_2627",
            "def_intensity_pct": "def_intensity_pct_2627",
            "sot_pct_rank": "sot_pct_rank_2627",
            "gls_per_sot_pct": "gls_per_sot_pct_2627",
            "crs_per_90_pct": "crs_per_90_pct_2627",
            "fouls_won_pct": "fouls_won_pct_2627",
        }

        val_df = recs.merge(
            r25[list(keep_25.keys())].rename(columns=keep_25),
            on="norm_name",
            how="left",
        ).merge(
            r26[list(keep_26.keys())].rename(columns=keep_26),
            on="norm_name",
            how="left",
        )
        val_df["validation_status"] = val_df.apply(_validation_status, axis=1)

        if write_to_db:
            con.register("_tmp_radar_basic", radar_df)
            con.execute(
                """
                CREATE OR REPLACE TABLE gold_european_radar_basic AS
                SELECT * FROM _tmp_radar_basic
                """
            )
            con.unregister("_tmp_radar_basic")

            con.register("_tmp_knn_val", val_df)
            con.execute(
                """
                CREATE OR REPLACE TABLE gold_knn_validation_2527 AS
                SELECT * FROM _tmp_knn_val
                """
            )
            con.unregister("_tmp_knn_val")

        return {
            "european_radar_basic": radar_df,
            "knn_validation_2527": val_df,
        }
    finally:
        con.close()


if __name__ == "__main__":
    out = run_european_radar_2527(write_to_db=False)
    radar = out["european_radar_basic"]
    val = out["knn_validation_2527"]
    print("=== EUROPEAN RADAR BASIC COUNTS ===")
    print(radar.groupby("season").size().to_string())
    print("\n=== KNN VALIDATION STATUS BREAKDOWN ===")
    print(val.groupby(["target_manager", "validation_status"]).size().to_string())
