"""2025/26 Spurs Core XI Availability Audit (FPL Match Logs).

Evaluates how the physical availability of Tottenham Hotspur's 2024/25 Core XI
(`core_xi_size` from `config/leagues_seasons.yaml -> analytics.evolution_suite`)
correlates with match-level `team_xg` and `team_pts` across the 38 Premier League
matches of 2025/26 (Thomas Frank era).

Key methodological distinction:
  - `core_xi_availability_pct`: raw minutes of all 11 members of the 24/25 Core XI
    divided by `core_xi_size * 90`.
  - `retained_core_availability_pct`: excludes Core XI players who permanently left
    Spurs prior to that fixture (e.g., pre-season departures such as Son Heung-min,
    or mid-season transfers no longer on the FPL roster for that fixture), separating
    permanent roster churn from injuries/unavailability.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

from src.config_loader import ProjectConfig, load_config

TARGET_TEAM = "Tottenham Hotspur"
BASELINE_SEASON = "2024-2025"
AUDIT_SEASON = "2025-2026"

# Explicit normalized FBref/Gold -> FPL 2025/26 alias lookup.
CORE_TO_FPL_ALIASES: dict[str, list[str]] = {
    "pedro porro": ["pedro porro sauceda", "pedro porro"],
    "dominic solanke": ["dominic solanke mitchell", "dominic solanke"],
    "richarlison": ["richarlison de andrade", "richarlison"],
    "son heung min": ["son heung min", "heung min son"],
    "dejan kulusevski": ["dejan kulusevski"],
    "destiny udogie": ["destiny udogie"],
    "cristian romero": ["cristian romero"],
    "djed spence": ["djed spence"],
    "rodrigo bentancur": ["rodrigo bentancur"],
    "brennan johnson": ["brennan johnson"],
    "micky van de ven": ["micky van de ven"],
    "ben davies": ["ben davies"],
    "james maddison": ["james maddison"],
}

# Known permanent pre-season departures after 2024/25 (not injuries in 2025/26).
# Detected dynamically as well when a player has 0 total FPL minutes AND is absent from
# Spurs' 2025/26 Kaggle squad CSV; kept here as an explicit fallback safety net.
KNOWN_PRE_SEASON_DEPARTURES: set[str] = {
    "son heung min",
}


def _normalize_name(name: str | None) -> str:
    """Lowercase, strip accents, and collapse punctuation/hyphens to single spaces."""
    if not name or not isinstance(name, str):
        return ""
    decomposed = unicodedata.normalize("NFKD", name)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", ascii_only.lower()).strip()


def _detect_pre_season_departures(
    cfg: ProjectConfig,
    core_norm_names: list[str],
    player_total_min: dict[str, float],
) -> set[str]:
    """Identify 24/25 Core XI members who permanently left Spurs before 2025/26."""
    departed = set(KNOWN_PRE_SEASON_DEPARTURES) & set(core_norm_names)
    kaggle_2526_path = cfg.bronze_dir / "kaggle" / "players_data-2025_2026.csv"
    if not kaggle_2526_path.exists():
        return departed

    try:
        k25 = pd.read_csv(kaggle_2526_path, usecols=["Player", "Squad"])
    except Exception:
        return departed

    spurs_2526_norm = {
        _normalize_name(p)
        for p, sq in zip(k25["Player"], k25["Squad"])
        if isinstance(sq, str) and "tottenham" in sq.lower()
    }
    other_2526_norm = {
        _normalize_name(p)
        for p, sq in zip(k25["Player"], k25["Squad"])
        if isinstance(sq, str) and "tottenham" not in sq.lower()
    }

    for norm_name in core_norm_names:
        # Only flag as departed if they played 0 min for Spurs AND are in another Big-5 club
        # (prevents misclassifying injured players like Kulusevski who have 0 min and no other club).
        if player_total_min.get(norm_name, 0.0) == 0.0 and norm_name not in spurs_2526_norm:
            if norm_name in other_2526_norm:
                departed.add(norm_name)
    return departed


def _match_fpl_player(core_name: str, fpl_norm_to_raw: dict[str, str]) -> str | None:
    """Resolve a 24/25 Core XI player name to its raw FPL player_name."""
    base = _normalize_name(core_name)
    candidates = [base] + [_normalize_name(a) for a in CORE_TO_FPL_ALIASES.get(base, [])]
    seen: set[str] = set()
    for key in candidates:
        if not key or key in seen:
            continue
        seen.add(key)
        if key in fpl_norm_to_raw:
            return fpl_norm_to_raw[key]
    # Substring fallback only for unique match of >= 2 tokens.
    tokens = set(base.split())
    if len(tokens) >= 2:
        hits = [
            raw for norm_k, raw in fpl_norm_to_raw.items()
            if tokens.issubset(set(norm_k.split()))
        ]
        if len(hits) == 1:
            return hits[0]
    return None


def _corr_pair(x: pd.Series, y: pd.Series) -> dict[str, float | None]:
    """Compute Pearson and Spearman correlations with p-values safely."""
    valid = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(valid) < 3 or valid["x"].nunique() < 2 or valid["y"].nunique() < 2:
        return {
            "pearson_r": None,
            "pearson_p": None,
            "spearman_r": None,
            "spearman_p": None,
        }
    pr, pp = stats.pearsonr(valid["x"], valid["y"])
    sr, sp = stats.spearmanr(valid["x"], valid["y"])
    return {
        "pearson_r": float(pr),
        "pearson_p": float(pp),
        "spearman_r": float(sr),
        "spearman_p": float(sp),
    }


def _high_low_split(df: pd.DataFrame, col: str) -> dict[str, Any]:
    """Compare Spurs mean xG/PJ & Pts/PJ above vs. below median availability."""
    median_val = float(df[col].median())
    high = df[df[col] >= median_val]
    low = df[df[col] < median_val]
    return {
        "metric": col,
        "median_pct": round(median_val, 2),
        "high_n": int(len(high)),
        "low_n": int(len(low)),
        "high_mean_xg": round(float(high["team_xg"].mean()), 3) if len(high) else None,
        "low_mean_xg": round(float(low["team_xg"].mean()), 3) if len(low) else None,
        "high_mean_pts": round(float(high["team_pts"].mean()), 3) if len(high) else None,
        "low_mean_pts": round(float(low["team_pts"].mean()), 3) if len(low) else None,
    }


def run_availability_audit(
    cfg: ProjectConfig | None = None,
    write_to_db: bool = True,
) -> dict[str, Any]:
    """Run the 2025/26 Core XI availability audit and optionally write `gold_fpl_availability_impact`."""
    cfg = cfg or load_config()
    evo_cfg = cfg.leagues["analytics"]["evolution_suite"]
    core_xi_size = int(evo_cfg["core_xi_size"])
    min_minutes_active = float(evo_cfg["min_minutes_match"])

    con = duckdb.connect(str(cfg.duckdb_path), read_only=not write_to_db)
    try:
        # Step A: Identify the High-Quality Core XI of Spurs 2024/25
        core_df = con.execute(
            """
            WITH dedup AS (
                SELECT
                    player_id,
                    player_name,
                    pos_group,
                    minutes,
                    talent_percentile,
                    0.65 * talent_percentile + 0.35 * (minutes / 3420.0) AS core_score,
                    ROW_NUMBER() OVER (
                        PARTITION BY player_id
                        ORDER BY (0.65 * talent_percentile + 0.35 * (minutes / 3420.0)) DESC
                    ) AS rn
                FROM gold_player_fit_scores
                WHERE season = ?
                  AND team = ?
            )
            SELECT
                player_id,
                player_name,
                pos_group,
                minutes,
                talent_percentile,
                core_score
            FROM dedup
            WHERE rn = 1
            ORDER BY core_score DESC
            LIMIT ?
            """,
            [BASELINE_SEASON, TARGET_TEAM, core_xi_size],
        ).df()

        # Load Spurs 2025/26 match logs from silver_fpl_match_logs
        fpl_df = con.execute(
            """
            SELECT
                fixture,
                gw,
                match_date,
                opponent,
                venue,
                team_goals,
                opp_goals,
                result,
                player_name,
                minutes,
                expected_goals,
                expected_assists
            FROM silver_fpl_match_logs
            WHERE team = ?
              AND season = ?
            ORDER BY gw, fixture, player_name
            """,
            [TARGET_TEAM, AUDIT_SEASON],
        ).df()

        if fpl_df.empty:
            raise ValueError(
                f"No rows found in silver_fpl_match_logs for {TARGET_TEAM} / {AUDIT_SEASON}"
            )

        fpl_norm_to_raw = {
            _normalize_name(nm): nm
            for nm in fpl_df["player_name"].dropna().unique().tolist()
        }

        core_df["norm_name"] = core_df["player_name"].apply(_normalize_name)
        core_df["fpl_player_name"] = core_df["player_name"].apply(
            lambda nm: _match_fpl_player(nm, fpl_norm_to_raw)
        )

        # Compute total 25/26 FPL minutes per matched core player
        player_total_min: dict[str, float] = {}
        fpl_tot = fpl_df.groupby("player_name", as_index=False)["minutes"].sum()
        fpl_tot_map = dict(zip(fpl_tot["player_name"], fpl_tot["minutes"].astype(float)))
        for _, crow in core_df.iterrows():
            fpl_nm = crow["fpl_player_name"]
            player_total_min[crow["norm_name"]] = (
                fpl_tot_map.get(fpl_nm, 0.0) if fpl_nm else 0.0
            )

        pre_season_departed = _detect_pre_season_departures(
            cfg, core_df["norm_name"].tolist(), player_total_min
        )
        core_df["total_min_2526"] = core_df["norm_name"].map(player_total_min)
        core_df["is_pre_season_departure"] = core_df["norm_name"].isin(pre_season_departed)

        # Step B: Match-level availability & outcome metrics across GW 1-38
        # Team-level outcomes aggregated from all Spurs players in each fixture.
        team_matches = (
            fpl_df.groupby(
                ["fixture", "gw", "match_date", "opponent", "venue", "team_goals", "opp_goals", "result"],
                as_index=False,
                dropna=False,
            )
            .agg(
                team_xg=("expected_goals", "sum"),
                team_xa=("expected_assists", "sum"),
            )
            .sort_values(["gw", "fixture"])
            .reset_index(drop=True)
        )

        result_to_pts = {"W": 3, "D": 1, "L": 0}
        team_matches["team_pts"] = team_matches["result"].map(result_to_pts).astype("Int64")
        team_matches["goal_diff"] = (
            team_matches["team_goals"].astype(float) - team_matches["opp_goals"].astype(float)
        )

        # Build fast lookup: fixture -> {fpl_player_name: minutes}
        fixture_roster_min: dict[int, dict[str, float]] = {}
        for fix_id, grp in fpl_df.groupby("fixture"):
            fixture_roster_min[int(fix_id)] = {
                str(pn): float(mn) if pd.notna(mn) else 0.0
                for pn, mn in zip(grp["player_name"], grp["minutes"])
            }

        records: list[dict[str, Any]] = []
        for _, mrow in team_matches.iterrows():
            fix_id = int(mrow["fixture"])
            roster_map = fixture_roster_min.get(fix_id, {})

            core_xi_minutes = 0.0
            core_xi_active_count = 0
            retained_core_minutes = 0.0
            retained_core_size = 0
            missing_all: list[str] = []
            missing_retained: list[str] = []
            departed_this_match: list[str] = []

            for _, crow in core_df.iterrows():
                pname = str(crow["player_name"])
                fpl_nm = crow["fpl_player_name"]
                is_pre_dep = bool(crow["is_pre_season_departure"])
                short_name = "Son" if _normalize_name(pname) == "son heung min" else (pname.split()[-1] if pname else pname)

                on_match_roster = fpl_nm is not None and fpl_nm in roster_map
                mins_played = roster_map.get(fpl_nm, 0.0) if on_match_roster else 0.0

                core_xi_minutes += mins_played
                if mins_played >= min_minutes_active:
                    core_xi_active_count += 1
                else:
                    missing_all.append(short_name)

                # Retained core excludes pre-season departures AND mid-season transfers
                # once a player leaves the FPL club roster (no row for that fixture).
                if is_pre_dep or not on_match_roster:
                    departed_this_match.append(short_name)
                else:
                    retained_core_size += 1
                    retained_core_minutes += mins_played
                    if mins_played < min_minutes_active:
                        missing_retained.append(short_name)

            core_avail_pct = 100.0 * core_xi_minutes / (core_xi_size * 90.0)
            retained_avail_pct = (
                100.0 * retained_core_minutes / (retained_core_size * 90.0)
                if retained_core_size > 0
                else np.nan
            )

            records.append(
                {
                    "season": AUDIT_SEASON,
                    "team": TARGET_TEAM,
                    "fixture": fix_id,
                    "gw": int(mrow["gw"]),
                    "match_date": mrow["match_date"],
                    "opponent": str(mrow["opponent"]),
                    "venue": str(mrow["venue"]),
                    "team_goals": float(mrow["team_goals"]),
                    "opp_goals": float(mrow["opp_goals"]),
                    "goal_diff": float(mrow["goal_diff"]),
                    "result": str(mrow["result"]),
                    "team_pts": int(mrow["team_pts"]) if pd.notna(mrow["team_pts"]) else None,
                    "team_xg": round(float(mrow["team_xg"]), 4),
                    "team_xa": round(float(mrow["team_xa"]), 4),
                    "core_xi_size": core_xi_size,
                    "core_xi_minutes_played": round(core_xi_minutes, 1),
                    "core_xi_availability_pct": round(core_avail_pct, 2),
                    "core_xi_active_count": int(core_xi_active_count),
                    "retained_core_size": int(retained_core_size),
                    "retained_core_minutes_played": round(retained_core_minutes, 1),
                    "retained_core_availability_pct": (
                        round(float(retained_avail_pct), 2)
                        if pd.notna(retained_avail_pct)
                        else None
                    ),
                    "departed_core_players": ", ".join(departed_this_match),
                    "missing_core_players": ", ".join(missing_all),
                    "missing_retained_core_players": ", ".join(missing_retained),
                }
            )

        impact_df = pd.DataFrame(records).sort_values(["gw", "fixture"]).reset_index(drop=True)

        # Step C: Statistical correlations & median splits
        correlations = {
            "core_xi_vs_xg": _corr_pair(impact_df["core_xi_availability_pct"], impact_df["team_xg"]),
            "core_xi_vs_pts": _corr_pair(impact_df["core_xi_availability_pct"], impact_df["team_pts"]),
            "retained_core_vs_xg": _corr_pair(
                impact_df["retained_core_availability_pct"], impact_df["team_xg"]
            ),
            "retained_core_vs_pts": _corr_pair(
                impact_df["retained_core_availability_pct"], impact_df["team_pts"]
            ),
        }

        splits = {
            "core_xi": _high_low_split(impact_df, "core_xi_availability_pct"),
            "retained_core": _high_low_split(impact_df, "retained_core_availability_pct"),
        }

        if write_to_db:
            con.register("_tmp_availability_impact", impact_df)
            con.execute(
                """
                CREATE OR REPLACE TABLE gold_fpl_availability_impact AS
                SELECT * FROM _tmp_availability_impact
                """
            )
            con.unregister("_tmp_availability_impact")

        return {
            "core_xi": core_df,
            "availability_impact": impact_df,
            "correlations": correlations,
            "splits": splits,
            "n_matches": int(len(impact_df)),
            "pre_season_departures": sorted(pre_season_departed),
        }
    finally:
        con.close()


if __name__ == "__main__":
    res = run_availability_audit(write_to_db=False)
    print("=== CORE XI (2024/25) ===")
    print(
        res["core_xi"][
            ["player_name", "pos_group", "minutes", "talent_percentile", "core_score", "fpl_player_name", "total_min_2526", "is_pre_season_departure"]
        ].to_string(index=False)
    )
    print("\n=== CORRELATIONS ===")
    for k, v in res["correlations"].items():
        print(f"  {k}: {v}")
    print("\n=== HIGH vs LOW AVAILABILITY SPLITS ===")
    for k, v in res["splits"].items():
        print(f"  {k}: {v}")
