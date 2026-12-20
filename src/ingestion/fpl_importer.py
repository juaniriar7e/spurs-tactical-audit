"""FPL match-log importer (vaastav/Fantasy-Premier-League on GitHub).

Downloads `data/<season>/gws/merged_gw.csv` (+ `teams.csv` for opponent names) for the seasons in
`config/leagues_seasons.yaml -> fpl_match_logs`, keeps only the configured clubs (Spurs, Brentford)
and writes one clean row per (player, fixture) to `data/bronze/match_logs/fpl_match_logs.parquet`.

All rows are kept, including 0-minute appearances (needed for availability analysis). Columns that a
season does not publish (e.g. `tackles`, `recoveries` before 2025-26; xG before 2022-23) stay NULL.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any, Callable

import polars as pl

from src.config_loader import ProjectConfig
from src.ingestion.base_scraper import RateLimitedScraper

logger = logging.getLogger(__name__)

# Bronze column -> source column in merged_gw.csv
FPL_COLUMN_MAP: dict[str, str] = {
    "fpl_element": "element",
    "player_name": "name",
    "fpl_position": "position",
    "fpl_team": "team",
    "gw": "GW",
    "fixture": "fixture",
    "kickoff_time": "kickoff_time",
    "opponent_team_id": "opponent_team",
    "was_home": "was_home",
    "team_h_score": "team_h_score",
    "team_a_score": "team_a_score",
    "minutes": "minutes",
    "starts": "starts",
    "goals_scored": "goals_scored",
    "assists": "assists",
    "expected_goals": "expected_goals",
    "expected_assists": "expected_assists",
    "expected_goal_involvements": "expected_goal_involvements",
    "expected_goals_conceded": "expected_goals_conceded",
    "bps": "bps",
    "bonus": "bonus",
    "total_points": "total_points",
    "influence": "influence",
    "creativity": "creativity",
    "threat": "threat",
    "ict_index": "ict_index",
    "tackles": "tackles",
    "clearances_blocks_interceptions": "clearances_blocks_interceptions",
    "recoveries": "recoveries",
    "defensive_contribution": "defensive_contribution",
    "yellow_cards": "yellow_cards",
    "red_cards": "red_cards",
}

FPL_MATCH_SCHEMA: dict[str, pl.DataType] = {
    "season": pl.Utf8,
    "team": pl.Utf8,
    "match_date": pl.Utf8,
    "opponent": pl.Utf8,
    "venue": pl.Utf8,
    "team_goals": pl.Float64,
    "opp_goals": pl.Float64,
    "fpl_element": pl.Int64,
    "player_name": pl.Utf8,
    "fpl_position": pl.Utf8,
    "fpl_team": pl.Utf8,
    "gw": pl.Int64,
    "fixture": pl.Int64,
    "kickoff_time": pl.Utf8,
    "opponent_team_id": pl.Int64,
    "was_home": pl.Boolean,
    **{
        c: pl.Float64
        for c in FPL_COLUMN_MAP
        if c
        not in {
            "fpl_element", "player_name", "fpl_position", "fpl_team", "gw", "fixture",
            "kickoff_time", "opponent_team_id", "was_home",
        }
    },
}

_REQUIRED_SOURCE_COLS = {"element", "name", "team", "GW", "fixture", "kickoff_time", "minutes", "was_home"}


def _canonical_season(fpl_season: str) -> str:
    """'2025-26' -> '2025-2026'."""
    start, end = fpl_season.split("-")
    return f"{start}-{start[:2]}{end}" if len(end) == 2 else f"{start}-{end}"


def parse_fpl_season(
    merged_gw_csv: str,
    teams_csv: str | None,
    fpl_season: str,
    team_map: dict[str, str],
) -> pl.DataFrame:
    """Parse one season of merged_gw.csv text into the Bronze FPL schema (filtered to `team_map`)."""
    raw = pl.read_csv(io.StringIO(merged_gw_csv), infer_schema_length=0)  # all Utf8, cast below
    missing = _REQUIRED_SOURCE_COLS - set(raw.columns)
    if missing:
        raise ValueError(f"FPL {fpl_season} merged_gw.csv lacks required columns: {sorted(missing)}")

    # FPL started publishing xG mid-2022-23 (GW16): earlier GWs carry 0.0 for every player.
    # A GW whose expected_* columns are all zero league-wide means "not published" -> NULL.
    xg_cols = [c for c in ("expected_goals", "expected_assists", "expected_goal_involvements", "expected_goals_conceded") if c in raw.columns]
    if xg_cols:
        gw_xg = raw.group_by("GW").agg(
            pl.sum_horizontal([pl.col(c).cast(pl.Float64, strict=False).abs().sum() for c in xg_cols]).alias("_xg_total")
        )
        unpublished = gw_xg.filter(pl.col("_xg_total") == 0)["GW"].to_list()
        if unpublished:
            logger.info("FPL %s: xG not published in GWs %s -> NULL", fpl_season, sorted(unpublished, key=int))
            raw = raw.with_columns(
                [pl.when(pl.col("GW").is_in(unpublished)).then(None).otherwise(pl.col(c)).alias(c) for c in xg_cols]
            )

    raw = raw.filter(pl.col("team").is_in(list(team_map)))
    exprs: list[pl.Expr] = []
    for out_col, src_col in FPL_COLUMN_MAP.items():
        dtype = FPL_MATCH_SCHEMA[out_col]
        if src_col not in raw.columns:
            exprs.append(pl.lit(None, dtype=dtype).alias(out_col))
        elif dtype == pl.Boolean:
            exprs.append(pl.col(src_col).str.to_lowercase().eq("true").alias(out_col))
        else:
            exprs.append(pl.col(src_col).cast(dtype, strict=False).alias(out_col))
    df = raw.select(exprs)

    opp_names: dict[int, str] = {}
    if teams_csv:
        teams = pl.read_csv(io.StringIO(teams_csv), infer_schema_length=0)
        if {"id", "name"} <= set(teams.columns):
            opp_names = {int(i): n for i, n in zip(teams["id"], teams["name"])}

    df = df.with_columns(
        pl.lit(_canonical_season(fpl_season)).alias("season"),
        pl.col("fpl_team").replace_strict(team_map, default=None).alias("team"),
        pl.col("kickoff_time").str.slice(0, 10).alias("match_date"),
        pl.col("opponent_team_id").replace_strict(opp_names, default=None, return_dtype=pl.Utf8).alias("opponent"),
        pl.when(pl.col("was_home")).then(pl.lit("Home")).otherwise(pl.lit("Away")).alias("venue"),
        pl.when(pl.col("was_home")).then(pl.col("team_h_score")).otherwise(pl.col("team_a_score")).alias("team_goals"),
        pl.when(pl.col("was_home")).then(pl.col("team_a_score")).otherwise(pl.col("team_h_score")).alias("opp_goals"),
    )
    # Double gameweeks produce >1 row per GW; the natural key is (player, fixture)
    df = df.unique(subset=["fpl_element", "fixture"], keep="first", maintain_order=True)
    return df.select(list(FPL_MATCH_SCHEMA)).sort(["team", "kickoff_time", "player_name"])


def ingest_fpl_match_logs(
    cfg: ProjectConfig,
    refresh: bool = False,
    fetch: Callable[[str, bool], str] | None = None,
) -> tuple[Path, pl.DataFrame]:
    """Download (with cache) and normalize FPL match logs for the configured clubs and seasons.

    `fetch(url, force_refresh)` can be injected for offline tests. Seasons listed in
    `live_seasons` are always re-downloaded so the in-progress campaign never goes stale.
    """
    fpl_cfg: dict[str, Any] = cfg.leagues["fpl_match_logs"]
    base_url = str(fpl_cfg["base_url"]).rstrip("/")
    team_map: dict[str, str] = dict(fpl_cfg["teams"])
    live = set(fpl_cfg.get("live_seasons", []))

    scraper: RateLimitedScraper | None = None
    if fetch is None:
        scraping = {**cfg.leagues["scraping"], **fpl_cfg.get("scraping", {})}
        scraper = RateLimitedScraper(scraping, cfg.bronze_dir / "_http_cache" / "fpl")

        def fetch(url: str, force: bool) -> str:  # type: ignore[no-redef]
            if force:
                scraper._cache_path(url, ".csv").unlink(missing_ok=True)
            return scraper.fetch_text(url, cache_suffix=".csv")

    frames: list[pl.DataFrame] = []
    try:
        for season in fpl_cfg["seasons"]:
            force = refresh or season in live
            merged = fetch(f"{base_url}/{season}/gws/merged_gw.csv", force)
            try:
                teams = fetch(f"{base_url}/{season}/teams.csv", force)
            except Exception as exc:  # opponent names are optional
                logger.warning("FPL teams.csv unavailable for %s: %s", season, exc)
                teams = None
            df = parse_fpl_season(merged, teams, season, team_map)
            logger.info("FPL %s: %d rows for %s", season, df.height, sorted(team_map.values()))
            frames.append(df)
    finally:
        if scraper is not None:
            scraper.close()

    out = pl.concat(frames, how="vertical") if frames else pl.DataFrame(schema=FPL_MATCH_SCHEMA)
    out_path = cfg.bronze_dir / "match_logs" / "fpl_match_logs.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(out_path)
    return out_path, out
