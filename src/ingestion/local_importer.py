"""Hybrid local importer for compiled Kaggle FBref datasets and raw FBref MultiIndex CSV exports.

Supports two structured drop-in directories under data/bronze/:

1. data/bronze/kaggle/  (Historical Big-5 compiled datasets, 2021/22–2025/26)
   Naming convention:
     - fbref_big5_<YYYY-YYYY>.csv          (e.g. fbref_big5_2024-2025.csv, fbref_big5_2025-2026.csv)
     - players_data-<YYYY_YYYY>.csv        (standard Kaggle FBref filename, e.g. players_data-2024_2025.csv)
     - Any *.csv containing a 4-digit season token (2021-2022 .. 2026-2027) or a `season` column.

2. data/bronze/raw_exports/  (Manual FBref 'Get table as CSV' exports, e.g. 2026/27 De Zerbi Era)
   Naming convention:
     a) Big-5 Combined (or single-league) Season Tables (with FBref double/MultiIndex headers):
        - fbref_big5_<YYYY-YYYY>_<category>.csv
          where <category> ∈ {stats, standard, passing, passing_types, gca, defense, possession, misc, shooting}
          Example:
            fbref_big5_2026-2027_stats.csv
            fbref_big5_2026-2027_passing.csv
            fbref_big5_2026-2027_gca.csv
            fbref_big5_2026-2027_defense.csv
            fbref_big5_2026-2027_possession.csv
            fbref_big5_2026-2027_misc.csv
            fbref_big5_2026-2027_shooting.csv   (optional, adds shots if not in stats)
        - Or single-league exports:
            fbref_<league>_<YYYY-YYYY>_<category>.csv
     b) Team / Player Match Logs (Spurs / Brentford):
        - fbref_matchlogs_<team>_<YYYY-YYYY>[_<category>].csv
          Examples:
            fbref_matchlogs_tottenham_2026-2027.csv
            fbref_matchlogs_tottenham_2026-2027_summary.csv
            fbref_matchlogs_tottenham_2026-2027_passing.csv
            fbref_matchlogs_brentford_2024-2025.csv
          Also accepts pre-normalized `fbref_match*.csv` and `understat_*.csv`.
"""

from __future__ import annotations

import csv
import io
import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl

from src.config_loader import ProjectConfig
from src.ingestion.fbref_scraper import FBREF_MATCH_SCHEMA, FBREF_SEASON_SCHEMA
from src.ingestion.understat_scraper import UNDERSTAT_MATCH_SCHEMA, UNDERSTAT_SEASON_SCHEMA

logger = logging.getLogger(__name__)

# Known FBref competition name normalization -> canonical league code in config/leagues_seasons.yaml
COMP_TO_LEAGUE: dict[str, str] = {
    "eng premier league": "ENG-Premier League",
    "premier league": "ENG-Premier League",
    "epl": "ENG-Premier League",
    "es la liga": "ESP-La Liga",
    "esp la liga": "ESP-La Liga",
    "la liga": "ESP-La Liga",
    "it serie a": "ITA-Serie A",
    "ita serie a": "ITA-Serie A",
    "serie a": "ITA-Serie A",
    "de bundesliga": "GER-Bundesliga",
    "ger bundesliga": "GER-Bundesliga",
    "bundesliga": "GER-Bundesliga",
    "fr ligue 1": "FRA-Ligue 1",
    "fra ligue 1": "FRA-Ligue 1",
    "ligue 1": "FRA-Ligue 1",
}

TEAM_ALIAS_TO_CANONICAL: dict[str, str] = {
    "tottenham": "Tottenham Hotspur",
    "spurs": "Tottenham Hotspur",
    "tottenham hotspur": "Tottenham Hotspur",
    "brentford": "Brentford",
}

KNOWN_CATEGORIES = (
    "passing_types",
    "standard",
    "stats",
    "passing",
    "shooting",
    "gca",
    "defense",
    "possession",
    "misc",
    "summary",
    "schedule",
)

# Column aliases (lowercased flattened MultiIndex or Kaggle column names -> canonical Bronze field)
# Ordered from MOST SPECIFIC (disambiguated Sidorowicz/FBref suffixes) to generic fallbacks.
SEASON_COLUMN_SYNONYMS: dict[str, list[str]] = {
    "player_id": ["player_id", "-additional_-9999", "-9999", "-additional", "player-additional", "rk-additional", "player_href_id"],
    "player_name": ["player", "player_name", "name"],
    "team": ["squad", "team", "club"],
    "league": ["comp", "league", "competition"],
    "season": ["season"],
    "pos_raw": ["pos", "pos_raw", "position"],
    "age": ["age"],
    "minutes": ["min", "minutes", "playing time_min", "playing_time_min", "min_stats_playing_time"],
    "minutes_90s": ["90s", "playing time_90s", "minutes_90s", "90s_stats_playing_time"],
    "touches": ["touches_touches", "touches", "possession_touches"],
    "touches_mid_3rd": ["mid 3rd_stats_possession", "touches_mid 3rd", "touches_mid_3rd", "mid 3rd_touches", "mid_3rd"],
    "touches_att_pen": ["att pen", "touches_att pen", "touches_att_pen", "att_pen", "touches_att_pen_area"],
    "pass_cmp": ["total_cmp", "passes completed", "passes_completed", "pass_cmp", "cmp"],
    "pass_att": ["total_att", "passes attempted", "passes", "pass_att", "att"],
    "short_pass_cmp": ["short_cmp", "passes_completed_short", "short_pass_cmp", "cmp_short", "cmp.1"],
    "short_pass_att": ["short_att", "passes_short", "short_pass_att", "att_short", "att.1"],
    "short_pass_cmp_pct_raw": ["% short pass completed", "short_cmp%", "short_pass_cmp_pct_raw"],
    "long_pass_cmp": ["long_cmp", "passes_completed_long", "long_pass_cmp", "cmp_long", "cmp.3"],
    "long_pass_att": ["long_att", "passes_long", "long_pass_att", "att_long", "att.3"],
    "progressive_passes": ["progressive passes", "prgp", "progression_prgp", "progressive_passes", "prgp_stats_passing"],
    "progressive_carries": ["progressive carries", "prgc", "progression_prgc", "carries_prgc", "progressive_carries", "prgc_stats_possession"],
    "progressive_passes_received": ["prgr", "progression_prgr", "receiving_prgr", "progressive_passes_received", "prgr_stats_possession"],
    # Passing table "1/3" only; possession uses "carries_1/3" / "1/3_stats_possession" (never matched)
    "passes_into_final_third": ["1/3", "passes into final third", "passes_into_final_third"],
    "tackles": ["tackles attempted", "tackles_tkl", "tkl", "tackles"],
    "tackles_won": ["tackles won", "tackles_tklw", "tklw", "tklw_stats_misc", "tackles_won"],
    "tackles_def_3rd": ["tackles_def 3rd", "tackles_def_3rd", "def 3rd", "def_3rd", "tkl_def 3rd"],
    "tackles_att_3rd": ["tackles_att 3rd", "tackles_att_3rd", "att 3rd", "att_3rd", "tkl_att 3rd"],
    "interceptions": ["interceptions", "int", "int_stats_misc", "defense_int"],
    "blocks": ["blocks_stats_defense", "blocks_blocks", "blocks", "defense_blocks"],
    "clearances": ["clearances", "clr", "defense_clr"],
    "aerial_duels_won": ["aerial duels_won", "aerial_duels_won", "aerials_won", "won"],
    "aerial_duels_lost": ["lost_stats_misc", "aerial duels_lost", "aerial_duels_lost", "aerials_lost", "lost"],
    "take_ons_att": ["take ons attempted", "att_stats_possession", "take-ons_att", "take_ons_att", "take_ons", "att_takeons", "takeons_att"],
    "take_ons_won": ["take-ons_succ", "take_ons_won", "take_ons_succ", "succ", "succ_takeons"],
    "miscontrols": ["carries_mis", "mis", "miscontrols"],
    "dispossessed": ["possessions lost", "carries_dis", "dis", "dispossessed"],
    "sca": ["sca_sca", "sca", "gca_sca"],
    "sca_live_pass": ["sca types_passlive", "sca_live_pass", "sca_passes_live", "passlive"],
    "sca_dead_ball": ["sca types_passdead", "sca_dead_ball", "sca_passes_dead", "passdead"],
    "crosses": ["crs_stats_misc", "performance_crs", "pass types_crs", "crs", "crosses"],
    "crosses_into_pa": ["crspa", "crosses_into_pa", "crosses_into_penalty_area"],
    "shots": ["total shots", "standard_sh", "sh", "shots"],
    "fbref_npxg": ["exp npg", "expected_npxg", "npxg", "npxg_stats_shooting", "fbref_npxg"],
}

TARGET_KAGGLE_SEASONS = {
    "2021-2022",
    "2022-2023",
    "2023-2024",
    "2024-2025",
    "2025-2026",
    "2026-2027",
}

MATCH_META_SYNONYMS: dict[str, list[str]] = {
    "match_id": ["match_id"],
    "match_date": ["date", "match_date"],
    "matchweek": ["round", "matchweek", "mw"],
    "opponent": ["opponent", "opp"],
    "venue": ["venue"],
    "formation": ["formation", "opp formation"],
    "team_xg": ["xg", "team_xg", "expected_xg"],
    "opp_xg": ["xga", "opp_xg"],
    "team_goals": ["gf", "team_goals"],
    "opp_goals": ["ga", "opp_goals"],
    "match_performance_rating": ["match_performance_rating", "rating"],
}


def _parse_numeric(val: Any) -> float:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return 0.0
    s = str(val).strip().replace(",", "").replace("%", "")
    if not s or s in {"-", "—", "nan", "None"}:
        return 0.0
    # FBref age format: "23-145" -> 23.40
    if re.fullmatch(r"\d{2}-\d{1,3}", s):
        y, d = s.split("-")
        return round(float(y) + float(d) / 365.25, 2)
    # Matchweek format: "Matchweek 14" -> 14
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if m:
        try:
            return float(m.group(0))
        except ValueError:
            return 0.0
    return 0.0


def _normalize_league(raw: Any) -> str:
    s = str(raw or "").strip()
    if not s:
        return "ENG-Premier League"
    key = re.sub(r"\s+", " ", s.lower().replace("-", " ").replace("_", " ")).strip()
    return COMP_TO_LEAGUE.get(key, s)


def _infer_season_from_path(path: Path) -> str | None:
    name = path.stem
    m4 = re.search(r"(20\d{2})[-_](20\d{2})", name)
    if m4:
        return f"{m4.group(1)}-{m4.group(2)}"
    m2 = re.search(r"(20\d{2})[-_](\d{2})(?!\d)", name)
    if m2:
        return f"{m2.group(1)}-20{m2.group(2)}"
    m_short = re.search(r"(?:^|[-_])(2[1-9])[-_](2[2-9])(?:$|[-_])", name)
    if m_short:
        return f"20{m_short.group(1)}-20{m_short.group(2)}"
    return None


def _infer_category_from_path(path: Path) -> str | None:
    stem = path.stem.lower()
    for cat in KNOWN_CATEGORIES:
        if re.search(rf"(?:^|[-_]){re.escape(cat)}(?:$|[-_])", stem):
            return "stats" if cat == "standard" else cat
    return None


def _infer_team_from_path(path: Path) -> str | None:
    stem = path.stem.lower()
    for alias, canon in TEAM_ALIAS_TO_CANONICAL.items():
        if alias.replace(" ", "_") in stem or alias.replace(" ", "-") in stem or alias in stem:
            return canon
    return None


def _detect_fbref_multiindex(csv_path: Path) -> bool:
    """Detect whether a CSV file has FBref's 2-row MultiIndex header (group row + sub-header row)."""
    with csv_path.open("r", encoding="utf-8-sig", errors="replace") as fh:
        reader = csv.reader(fh)
        row0 = next(reader, [])
        row1 = next(reader, [])
    if not row0 or not row1:
        return False

    row0_clean = [c.strip() for c in row0]
    row1_lower = {c.strip().lower() for c in row1}

    # In FBref MultiIndex CSVs:
    # - row 0 has many empty cells (leading metadata columns) plus group labels like Total, Short, Playing Time, Expected, Tackles, Touches, SCA
    # - row 1 contains standard FBref column headers like Rk, Player, Squad, Date, Opponent, Min, 90s
    empty_ratio_row0 = sum(1 for c in row0_clean if c == "" or c.lower().startswith("unnamed")) / max(len(row0_clean), 1)
    has_row1_keys = bool(row1_lower & {"player", "rk", "date", "squad", "90s", "opponent"})
    row0_lower = {c.lower() for c in row0_clean}
    has_row0_player = "player" in row0_lower or "player_name" in row0_lower
    return (not has_row0_player) and has_row1_keys and (empty_ratio_row0 >= 0.15 or bool(row0_lower & {"playing time", "performance", "expected", "total", "short", "tackles", "touches", "sca", "aerial duels"}))


# Sub-columns that belong to a forward-filled FBref group header (since FBref CSVs only print the
# group label on the first column of each span, leaving subsequent columns of the span blank)
_GROUP_SUBCOLUMNS: dict[str, set[str]] = {
    "total": {"cmp", "att", "cmp%", "totdist", "prgdist"},
    "short": {"cmp", "att", "cmp%"},
    "medium": {"cmp", "att", "cmp%"},
    "long": {"cmp", "att", "cmp%"},
    "playing time": {"mp", "starts", "min", "90s"},
    "performance": {"gls", "ast", "g+a", "g-pk", "pk", "pkatt", "crdy", "crdr", "crs", "int", "tklw"},
    "expected": {"xg", "npxg", "xag", "npxg+xag", "xga"},
    "progression": {"prgc", "prgp", "prgr"},
    "tackles": {"tkl", "tklw", "def 3rd", "mid 3rd", "att 3rd"},
    "challenges": {"tkl", "att", "tkl%", "lost"},
    "blocks": {"blocks", "sh", "pass"},
    "touches": {"touches", "def pen", "def 3rd", "mid 3rd", "att 3rd", "att pen", "live"},
    "take-ons": {"att", "succ", "succ%", "tkld", "tkld%"},
    "carries": {"carries", "totdist", "prgdist", "prgc", "1/3", "cpa", "mis", "dis"},
    "receiving": {"rec", "prgr"},
    "sca": {"sca", "sca90"},
    "sca types": {"passlive", "passdead", "to", "sh", "fld", "def"},
    "aerial duels": {"won", "lost", "won%"},
    "pass types": {"live", "dead", "fk", "tb", "sw", "crs", "ti", "ck"},
    "standard": {"gls", "sh", "sot", "sot%", "sh/90", "sot/90", "g/sh", "g/sot", "dist", "fk", "pk", "pkatt"},
}


def _read_fbref_or_flat_csv(csv_path: Path) -> pd.DataFrame:
    """Read either a flat Kaggle CSV or a double-header FBref CSV, flattening column names cleanly."""
    if _detect_fbref_multiindex(csv_path):
        df = pd.read_csv(csv_path, header=[0, 1], encoding="utf-8-sig", low_memory=False)
        flat_cols: list[str] = []
        seen: dict[str, int] = {}
        active_group = ""
        for top, sub in df.columns:
            t_str = str(top).strip()
            s_str = str(sub).strip()
            s_low = s_str.lower()

            if t_str and not t_str.lower().startswith("unnamed"):
                active_group = t_str
                group_to_use = active_group
            elif active_group and s_low in _GROUP_SUBCOLUMNS.get(active_group.lower(), set()):
                group_to_use = active_group
            else:
                active_group = ""
                group_to_use = ""

            col_name = f"{group_to_use}_{s_str}" if group_to_use else s_str
            key = col_name.lower()
            if key in seen:
                seen[key] += 1
                col_name = f"{col_name}.{seen[key]}"
            else:
                seen[key] = 0
            flat_cols.append(col_name)
        df.columns = flat_cols
    else:
        df = pd.read_csv(csv_path, encoding="utf-8-sig", low_memory=False)

    # Drop repeated FBref header rows embedded inside tables (e.g., Rk == 'Rk' or Player == 'Player')
    cols_lower = {c.lower().strip(): c for c in df.columns}
    if "rk" in cols_lower:
        rk_col = cols_lower["rk"]
        df = df[df[rk_col].astype(str).str.strip().str.lower() != "rk"]
    if "player" in cols_lower:
        p_col = cols_lower["player"]
        df = df[df[p_col].astype(str).str.strip().str.lower() != "player"]
        df = df[df[p_col].notna() & (df[p_col].astype(str).str.strip() != "")]
    if "date" in cols_lower and "player" not in cols_lower:
        d_col = cols_lower["date"]
        df = df[df[d_col].astype(str).str.strip().str.lower() != "date"]
        df = df[df[d_col].notna() & (df[d_col].astype(str).str.strip() != "")]

    return df.reset_index(drop=True)


def _find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _extract_season_fields(
    df: pd.DataFrame,
    source_path: Path,
    category_hint: str | None = None,
) -> pd.DataFrame:
    """Map an arbitrary Kaggle or FBref CSV DataFrame onto canonical FBref season fields."""
    inferred_season = _infer_season_from_path(source_path) or "2025-2026"
    out = pd.DataFrame(index=df.index)

    # Handle context-specific ambiguous columns in FBref single-category exports
    # e.g., `Att` means `pass_att` in passing, `take_ons_att` in possession
    synonyms = {k: list(v) for k, v in SEASON_COLUMN_SYNONYMS.items()}
    if category_hint == "possession":
        synonyms["take_ons_att"] = ["take-ons_att", "take_ons_att", "att", "take_ons"]
        synonyms["pass_att"] = ["total_att", "passes", "pass_att"]
        synonyms["passes_into_final_third"] = []  # possession "1/3" = carries
    elif category_hint == "defense":
        synonyms["tackles_def_3rd"] = ["tackles_def 3rd", "tackles_def_3rd", "def 3rd", "def_3rd"]
        synonyms["tackles_att_3rd"] = ["tackles_att 3rd", "tackles_att_3rd", "att 3rd", "att_3rd"]
    elif category_hint == "passing_types":
        synonyms["crosses"] = ["pass types_crs", "crs", "crosses"]

    # Extract string metadata
    for str_col in ("player_id", "player_name", "team", "league", "season", "pos_raw"):
        src_col = _find_col(df, synonyms[str_col])
        if src_col is not None:
            out[str_col] = df[src_col].astype(str).str.strip()
        else:
            out[str_col] = ""

    # Fallback season normalization (convert '2021-22' -> '2021-2022')
    def _norm_season(val: Any) -> str:
        s = str(val or "").strip()
        if not s or s.lower() in {"nan", "none"}:
            return inferred_season
        m2 = re.fullmatch(r"(20\d{2})[-_](\d{2})", s)
        if m2:
            return f"{m2.group(1)}-20{m2.group(2)}"
        return s.replace("_", "-")

    out["season"] = out["season"].apply(_norm_season)
    out["league"] = out["league"].apply(_normalize_league)
    out["pos_raw"] = out["pos_raw"].replace({"": "CM", "nan": "CM", "None": "CM"})

    # Generate deterministic fallback player_id when not provided by `-additional` column
    missing_pid = out["player_id"].isin({"", "nan", "None"})
    if missing_pid.any():
        out.loc[missing_pid, "player_id"] = [
            f"fb_{abs(hash((p.lower(), t.lower()))) % 10**8:08d}"
            for p, t in zip(out.loc[missing_pid, "player_name"], out.loc[missing_pid, "team"])
        ]

    # Extract numeric fields only if actually present in this CSV (so category merges don't overwrite with 0!)
    numeric_cols = [c for c in FBREF_SEASON_SCHEMA if c not in {"player_id", "player_name", "team", "league", "season", "pos_raw"}]
    for num_col in numeric_cols:
        src_col = _find_col(df, synonyms.get(num_col, [num_col]))
        if src_col is not None:
            out[num_col] = df[src_col].apply(_parse_numeric)

    # Historical Kaggle schema (`cleaned_2021-22.csv` .. `cleaned_2023-24.csv`) derived fields:
    # 1) minutes: the column labelled `Avg Mins per Match` actually holds TOTAL season minutes
    #    (verified: Son 21/22 -> 3006 = 23 goals / 0.69 goals-per-90 * 90). Use it directly.
    if "minutes" not in out.columns:
        col_avgm = _find_col(df, ["avg mins per match"])
        if col_avgm is not None:
            out["minutes"] = df[col_avgm].apply(_parse_numeric)
        else:
            col_90s = _find_col(df, synonyms["minutes_90s"])
            if col_90s is not None:
                out["minutes"] = df[col_90s].apply(_parse_numeric) * 90.0

    # 2) blocks = Shots blocked + Passes blocked (when combined `blocks` column absent)
    if "blocks" not in out.columns:
        col_sb = _find_col(df, ["shots blocked"])
        col_pb = _find_col(df, ["passes blocked"])
        if col_sb is not None or col_pb is not None:
            sb = df[col_sb].apply(_parse_numeric) if col_sb is not None else 0.0
            pb = df[col_pb].apply(_parse_numeric) if col_pb is not None else 0.0
            out["blocks"] = sb + pb

    # 3) take_ons_won from `% Successful take-ons` * take_ons_att / 100
    if "take_ons_won" not in out.columns and "take_ons_att" in out.columns:
        col_to_pct = _find_col(df, ["% successful take-ons"])
        if col_to_pct is not None:
            out["take_ons_won"] = (out["take_ons_att"] * df[col_to_pct].apply(_parse_numeric) / 100.0).round(2)

    # 4) sca from `Shot creating actions p 90` * (minutes / 90)
    if "sca" not in out.columns and "minutes" in out.columns:
        col_sca90 = _find_col(df, ["shot creating actions p 90"])
        if col_sca90 is not None:
            out["sca"] = (df[col_sca90].apply(_parse_numeric) * (out["minutes"] / 90.0)).round(2)

    # 5) aerial_duels_won/lost lossless ratio when only `% Aerial Duels won` is available
    if "aerial_duels_won" not in out.columns:
        col_aer_pct = _find_col(df, ["% aerial duels won"])
        if col_aer_pct is not None:
            aer_pct = df[col_aer_pct].apply(_parse_numeric).clip(0.0, 100.0)
            out["aerial_duels_won"] = aer_pct
            out["aerial_duels_lost"] = (100.0 - aer_pct).where(aer_pct > 0.0, 0.0)

    # 6) Historical `Possessions lost` = miscontrols + dispossessed combined. Store the total in
    #    `dispossessed` and set `miscontrols = 0` so the Silver sum (mis + dis) stays correct.
    if "dispossessed" in out.columns and "miscontrols" not in out.columns:
        if _find_col(df, ["possessions lost"]) is not None:
            out["miscontrols"] = 0.0

    # 7) Keep only valid player rows
    out = out[out["player_name"].notna() & (out["player_name"] != "") & (out["player_name"] != "nan")]
    return out.reset_index(drop=True)


def _merge_season_frames(frames: list[pd.DataFrame]) -> pl.DataFrame:
    """Merge multi-category FBref tables & compiled Kaggle tables into a unified Polars DataFrame."""
    if not frames:
        return pl.DataFrame(schema=FBREF_SEASON_SCHEMA)

    # Group by (season, player_name_lower, team_lower) and coalesce non-null numeric metrics across category files
    records: dict[tuple[str, str, str], dict[str, Any]] = {}
    for df in frames:
        for row in df.to_dict(orient="records"):
            pname = str(row.get("player_name", "")).strip()
            team = str(row.get("team", "")).strip()
            season = str(row.get("season", "")).strip()
            if not pname:
                continue
            key = (season, pname.lower(), team.lower())
            if key not in records:
                # Absent metrics stay NULL (None) so Silver/Gold can distinguish "not measured"
                # from a genuine zero. Zero-filling would corrupt per-90 rates and Z-scores.
                base = {
                    col: ("" if dtype == pl.Utf8 else None)
                    for col, dtype in FBREF_SEASON_SCHEMA.items()
                }
                base.update(
                    {
                        "player_id": str(row.get("player_id", "")),
                        "player_name": pname,
                        "team": team,
                        "league": str(row.get("league", "ENG-Premier League")),
                        "season": season,
                        "pos_raw": str(row.get("pos_raw", "CM")),
                    }
                )
                records[key] = base

            rec = records[key]
            # Prefer real FBref 8-char hex player_id over synthetic hash if available
            cand_pid = str(row.get("player_id", ""))
            if cand_pid and not cand_pid.startswith("fb_") and rec["player_id"].startswith("fb_"):
                rec["player_id"] = cand_pid
            if row.get("league") and rec["league"] in {"", "ENG-Premier League"}:
                rec["league"] = str(row["league"])
            if row.get("pos_raw") and rec["pos_raw"] in {"", "CM"}:
                rec["pos_raw"] = str(row["pos_raw"])

            for col, dtype in FBREF_SEASON_SCHEMA.items():
                if dtype != pl.Float64:
                    continue
                if col in row and row[col] is not None and not pd.isna(row[col]):
                    val = float(row[col])
                    # Fill NULL, or overwrite 0 with non-zero metric from its authoritative category file
                    if rec[col] is None or rec[col] == 0.0 or (col == "minutes" and val > rec[col]):
                        rec[col] = val

    return pl.DataFrame(list(records.values()), schema=FBREF_SEASON_SCHEMA)


def _extract_match_log_frame(df: pd.DataFrame, source_path: Path) -> pd.DataFrame:
    """Normalize a match-log CSV (FBref MultiIndex or flat CSV) onto FBREF_MATCH_SCHEMA fields."""
    inferred_season = _infer_season_from_path(source_path) or "2026-2027"
    inferred_team = _infer_team_from_path(source_path) or "Tottenham Hotspur"
    cat_hint = _infer_category_from_path(source_path)

    base = _extract_season_fields(df, source_path, category_hint=cat_hint)
    # If team-level match log (no `Player` column), create a squad-level placeholder so it still imports cleanly
    if base.empty and len(df) > 0:
        base = pd.DataFrame(index=df.index)
        base["player_id"] = f"team_{inferred_team[:3].lower()}"
        base["player_name"] = f"{inferred_team} (Team)"
        base["team"] = inferred_team
        base["league"] = "ENG-Premier League"
        base["season"] = inferred_season
        base["pos_raw"] = "CM"
        base["age"] = 25.0
        base["minutes"] = 90.0
    else:
        base["team"] = base["team"].replace({"": inferred_team, "nan": inferred_team})

    for mcol, cands in MATCH_META_SYNONYMS.items():
        src_col = _find_col(df, cands)
        if src_col is not None:
            if mcol in {"match_id", "match_date", "opponent", "venue", "formation"}:
                base[mcol] = df[src_col].astype(str).str.strip()
            elif mcol == "matchweek":
                base[mcol] = df[src_col].apply(lambda v: int(_parse_numeric(v)))
            else:
                base[mcol] = df[src_col].apply(_parse_numeric)

    if "match_date" not in base.columns:
        base["match_date"] = ""
    if "opponent" not in base.columns:
        base["opponent"] = ""
    if "venue" not in base.columns:
        base["venue"] = "Home"
    if "formation" not in base.columns:
        base["formation"] = "4-2-3-1"
    if "matchweek" not in base.columns:
        base["matchweek"] = range(1, len(base) + 1)
    if "match_id" not in base.columns or base["match_id"].eq("").all():
        base["match_id"] = [
            f"{t[:3].lower()}_{d}_{o[:3].lower()}"
            for t, d, o in zip(base["team"], base["match_date"], base["opponent"])
        ]
    for fcol in ("team_xg", "opp_xg", "team_goals", "opp_goals"):
        if fcol not in base.columns:
            base[fcol] = 0.0
    if "match_performance_rating" not in base.columns:
        xg_diff = base["team_xg"] - base["opp_xg"]
        npxg_v = base["fbref_npxg"] if "fbref_npxg" in base.columns else 0.0
        sca_v = base["sca"] if "sca" in base.columns else 0.0
        base["match_performance_rating"] = (6.5 + 0.35 * xg_diff + 0.25 * npxg_v + 0.10 * sca_v).round(3)

    return base


def _coerce_polars_schema(df: pl.DataFrame, schema: dict[str, pl.DataType]) -> pl.DataFrame:
    exprs: list[pl.Expr] = []
    existing = set(df.columns)
    for col, dtype in schema.items():
        if col in existing:
            exprs.append(pl.col(col).cast(dtype, strict=False).alias(col))
        else:
            default_val: Any = "" if dtype == pl.Utf8 else (0 if dtype == pl.Int64 else 0.0)
            exprs.append(pl.lit(default_val).cast(dtype).alias(col))
    return df.select(exprs)


def _merge_match_frames(frames: list[pd.DataFrame]) -> pl.DataFrame:
    if not frames:
        return pl.DataFrame(schema=FBREF_MATCH_SCHEMA)
    # Merge multi-table match exports sharing (match_date, team, player_name)
    records: dict[tuple[str, str, str], dict[str, Any]] = {}
    for df in frames:
        for row in df.to_dict(orient="records"):
            key = (
                str(row.get("match_date", "")).strip(),
                str(row.get("team", "")).strip().lower(),
                str(row.get("player_name", "")).strip().lower(),
            )
            if key not in records:
                rec = {
                    col: ("" if dtype == pl.Utf8 else (0 if dtype == pl.Int64 else 0.0))
                    for col, dtype in FBREF_MATCH_SCHEMA.items()
                }
                records[key] = rec
            rec = records[key]
            for col, dtype in FBREF_MATCH_SCHEMA.items():
                if col not in row or row[col] is None or pd.isna(row[col]):
                    continue
                if dtype == pl.Utf8:
                    val_s = str(row[col]).strip()
                    if val_s and (not rec[col] or (col == "player_id" and rec[col].startswith("fb_"))):
                        rec[col] = val_s
                elif dtype == pl.Int64:
                    val_i = int(_parse_numeric(row[col]))
                    if rec[col] == 0 and val_i != 0:
                        rec[col] = val_i
                else:
                    val_f = float(_parse_numeric(row[col]))
                    if rec[col] == 0.0 or (col == "minutes" and val_f > rec[col]):
                        rec[col] = val_f
    return pl.DataFrame(list(records.values()), schema=FBREF_MATCH_SCHEMA)


def ingest_local_exports(
    cfg: ProjectConfig,
    kaggle_dir: Path | None = None,
    export_dir: Path | None = None,
    preserve_existing_understat: bool = True,
) -> dict[str, tuple[Path, int]]:
    """Ingest compiled Kaggle FBref CSVs + raw FBref MultiIndex CSV exports into Bronze Parquet.

    When `preserve_existing_understat=True`, existing Understat Parquet files generated by
    UnderstatScraper are preserved unless new `understat_*.csv` files are explicitly dropped in.
    """
    k_dir = kaggle_dir or (cfg.bronze_dir / "kaggle")
    r_dir = export_dir or (cfg.bronze_dir / "raw_exports")
    k_dir.mkdir(parents=True, exist_ok=True)
    r_dir.mkdir(parents=True, exist_ok=True)

    season_dir = cfg.bronze_dir / "season_totals"
    match_dir = cfg.bronze_dir / "match_logs"
    season_dir.mkdir(parents=True, exist_ok=True)
    match_dir.mkdir(parents=True, exist_ok=True)

    season_frames: list[pd.DataFrame] = []
    match_frames: list[pd.DataFrame] = []
    us_season_frames: list[pl.DataFrame] = []
    us_match_frames: list[pl.DataFrame] = []

    # 1. Read compiled Kaggle FBref Big-5 datasets (data/bronze/kaggle/*.csv)
    # Automatically skip `_light` variants and seasons outside 2021-2022 .. 2026-2027
    for csv_path in sorted(k_dir.glob("*.csv")):
        lname = csv_path.name.lower()
        if "_light" in lname:
            logger.info("Skipping light Kaggle variant: %s", csv_path.name)
            continue
        inferred_s = _infer_season_from_path(csv_path)
        if inferred_s is not None and inferred_s not in TARGET_KAGGLE_SEASONS:
            logger.info("Skipping out-of-scope historical season (%s): %s", inferred_s, csv_path.name)
            continue
        logger.info("Reading Kaggle CSV: %s", csv_path.name)
        raw_df = _read_fbref_or_flat_csv(csv_path)
        if "match" in csv_path.stem.lower():
            match_frames.append(_extract_match_log_frame(raw_df, csv_path))
        else:
            season_frames.append(_extract_season_fields(raw_df, csv_path, category_hint=None))

    # 2. Read manual FBref 'Get table as CSV' exports (data/bronze/raw_exports/*.csv)
    for csv_path in sorted(r_dir.glob("*.csv")):
        lname = csv_path.name.lower()
        logger.info("Reading raw export CSV: %s", csv_path.name)
        if lname.startswith("understat_season"):
            us_season_frames.append(
                _coerce_polars_schema(pl.read_csv(csv_path, infer_schema_length=1000), UNDERSTAT_SEASON_SCHEMA)
            )
        elif lname.startswith("understat_match"):
            us_match_frames.append(
                _coerce_polars_schema(pl.read_csv(csv_path, infer_schema_length=1000), UNDERSTAT_MATCH_SCHEMA)
            )
        elif "matchlog" in lname or "match_log" in lname or lname.startswith("fbref_match"):
            raw_df = _read_fbref_or_flat_csv(csv_path)
            match_frames.append(_extract_match_log_frame(raw_df, csv_path))
        else:
            raw_df = _read_fbref_or_flat_csv(csv_path)
            cat_hint = _infer_category_from_path(csv_path)
            season_frames.append(_extract_season_fields(raw_df, csv_path, category_hint=cat_hint))

    if not season_frames and not match_frames:
        raise FileNotFoundError(
            f"No FBref CSV files found in {k_dir} or {r_dir}. "
            "Drop Kaggle Big-5 CSVs into data/bronze/kaggle/ and/or FBref 2026/27 CSV exports "
            "into data/bronze/raw_exports/."
        )

    fb_st_df = _merge_season_frames(season_frames)
    fb_ml_df = _merge_match_frames(match_frames)

    p_fb_st = season_dir / "fbref_season_totals.parquet"
    p_fb_ml = match_dir / "fbref_match_logs.parquet"
    p_us_st = season_dir / "understat_season_totals.parquet"
    p_us_ml = match_dir / "understat_match_logs.parquet"

    fb_st_df.write_parquet(p_fb_st)
    if fb_ml_df.height > 0 or not p_fb_ml.exists():
        fb_ml_df.write_parquet(p_fb_ml)
    else:
        # Keep previously ingested match logs, but upgrade them to the current Bronze schema
        # (new base fields arrive as NULL = "not measured", never as 0).
        prev = pl.read_parquet(p_fb_ml)
        if list(prev.columns) != list(FBREF_MATCH_SCHEMA):
            prev.select(
                [
                    pl.col(c).cast(t, strict=False) if c in prev.columns else pl.lit(None, dtype=t).alias(c)
                    for c, t in FBREF_MATCH_SCHEMA.items()
                ]
            ).write_parquet(p_fb_ml)

    if us_season_frames:
        us_st_df = pl.concat(us_season_frames, how="vertical")
        us_st_df.write_parquet(p_us_st)
    elif preserve_existing_understat and p_us_st.exists():
        us_st_df = pl.read_parquet(p_us_st)
    else:
        us_st_df = pl.DataFrame(schema=UNDERSTAT_SEASON_SCHEMA)
        us_st_df.write_parquet(p_us_st)

    if us_match_frames:
        us_ml_df = pl.concat(us_match_frames, how="vertical")
        us_ml_df.write_parquet(p_us_ml)
    elif preserve_existing_understat and p_us_ml.exists():
        us_ml_df = pl.read_parquet(p_us_ml)
    else:
        us_ml_df = pl.DataFrame(schema=UNDERSTAT_MATCH_SCHEMA)
        us_ml_df.write_parquet(p_us_ml)

    return {
        "fbref_season_totals": (p_fb_st, fb_st_df.height),
        "fbref_match_logs": (p_fb_ml, pl.read_parquet(p_fb_ml).height),
        "understat_season_totals": (p_us_st, us_st_df.height),
        "understat_match_logs": (p_us_ml, us_ml_df.height),
    }
