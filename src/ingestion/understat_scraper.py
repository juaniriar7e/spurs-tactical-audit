"""Understat modular scraper for xG, npxG, xA, xGChain, and xGBuildup.

Parses embedded JSON payloads from Understat league and match pages with rate-limiting and local cache.
"""

from __future__ import annotations

import codecs
import json
import logging
import re
from pathlib import Path
from typing import Any

import polars as pl

from src.config_loader import ProjectConfig
from src.ingestion.base_scraper import RateLimitedScraper

logger = logging.getLogger(__name__)

UNDERSTAT_BASE = "https://understat.com"

UNDERSTAT_SEASON_SCHEMA: dict[str, pl.DataType] = {
    "player_name": pl.Utf8,
    "team": pl.Utf8,
    "league": pl.Utf8,
    "season": pl.Utf8,
    "shots": pl.Float64,
    "xg": pl.Float64,
    "npxg": pl.Float64,
    "xa": pl.Float64,
    "xg_chain": pl.Float64,
    "xg_buildup": pl.Float64,
}

UNDERSTAT_MATCH_SCHEMA: dict[str, pl.DataType] = {
    "match_date": pl.Utf8,
    "player_name": pl.Utf8,
    "team": pl.Utf8,
    "season": pl.Utf8,
    "shots": pl.Float64,
    "xg": pl.Float64,
    "npxg": pl.Float64,
    "xa": pl.Float64,
    "xg_chain": pl.Float64,
    "xg_buildup": pl.Float64,
}


def _extract_embedded_json(html: str, var_name: str) -> Any:
    """Decode Understat's `var <var_name> = JSON.parse('...')` hex-escaped string."""
    pattern = rf"var\s+{re.escape(var_name)}\s*=\s*JSON\.parse\('([^']+)'\)"
    match = re.search(pattern, html)
    if not match:
        return None
    raw = codecs.decode(match.group(1), "unicode_escape")
    return json.loads(raw)


def _season_to_understat_year(season: str) -> str:
    """Convert '2024-2025' -> '2024'."""
    return season.split("-")[0]


class UnderstatScraper:
    """Scrapes Understat Big-5 season totals and Spurs/Brentford match-level xGBuildup/xGChain."""

    def __init__(self, cfg: ProjectConfig) -> None:
        self.cfg = cfg
        self.cache_dir = cfg.bronze_dir / "_http_cache" / "understat"
        us_scraping_cfg = {
            **cfg.leagues["scraping"],
            "sleep_min_sec": 0.8,
            "sleep_max_sec": 1.5,
        }
        self.scraper = RateLimitedScraper(us_scraping_cfg, self.cache_dir)

    def _check_maintenance(self, html: str, url: str) -> None:
        if "We will come back soon" in html or "/css/errors.css" in html:
            raise ConnectionError(
                f"Understat is currently offline for maintenance ('We will come back soon') at {url}."
            )

    def close(self) -> None:
        self.scraper.close()

    def scrape_league_season(self, league_cfg: dict[str, Any], season: str) -> pl.DataFrame:
        year = _season_to_understat_year(season)
        url = f"{UNDERSTAT_BASE}/league/{league_cfg['understat_league']}/{year}"
        logger.info("Fetching Understat %s %s", league_cfg["code"], season)
        html = self.scraper.fetch_text(url)
        self._check_maintenance(html, url)
        players_data = _extract_embedded_json(html, "playersData") or []

        rows: list[dict[str, Any]] = []
        for p in players_data:
            rows.append(
                {
                    "player_name": str(p.get("player_name", "")),
                    "team": str(p.get("team_title", "")).split(",")[0].strip(),
                    "league": league_cfg["code"],
                    "season": season,
                    "shots": float(p.get("shots", 0.0) or 0.0),
                    "xg": float(p.get("xG", 0.0) or 0.0),
                    "npxg": float(p.get("npxG", 0.0) or 0.0),
                    "xa": float(p.get("xA", 0.0) or 0.0),
                    "xg_chain": float(p.get("xGChain", 0.0) or 0.0),
                    "xg_buildup": float(p.get("xGBuildup", 0.0) or 0.0),
                }
            )
        if not rows:
            return pl.DataFrame(schema=UNDERSTAT_SEASON_SCHEMA)
        return pl.DataFrame(rows, schema=UNDERSTAT_SEASON_SCHEMA)

    def scrape_team_match_logs(self, team_cfg: dict[str, Any], season: str) -> pl.DataFrame:
        year = _season_to_understat_year(season)
        team_slug = team_cfg["understat_team"]
        url = f"{UNDERSTAT_BASE}/team/{team_slug}/{year}"
        logger.info("Fetching Understat match list for %s %s", team_slug, season)
        html = self.scraper.fetch_text(url)
        self._check_maintenance(html, url)
        dates_data = _extract_embedded_json(html, "datesData") or []

        rows: list[dict[str, Any]] = []
        for m in dates_data:
            if not m.get("isResult"):
                continue
            match_id = m.get("id")
            match_date = str(m.get("datetime", ""))[:10]
            side = str(m.get("side", "h"))
            match_html = self.scraper.fetch_text(f"{UNDERSTAT_BASE}/match/{match_id}")
            rosters = _extract_embedded_json(match_html, "rostersData") or {}
            side_roster = rosters.get(side, {})
            for p in side_roster.values():
                rows.append(
                    {
                        "match_date": match_date,
                        "player_name": str(p.get("player", "")),
                        "team": team_cfg["team"],
                        "season": season,
                        "shots": float(p.get("shots", 0.0) or 0.0),
                        "xg": float(p.get("xG", 0.0) or 0.0),
                        "npxg": float(p.get("xG", 0.0) or 0.0),
                        "xa": float(p.get("xA", 0.0) or 0.0),
                        "xg_chain": float(p.get("xGChain", 0.0) or 0.0),
                        "xg_buildup": float(p.get("xGBuildup", 0.0) or 0.0),
                    }
                )
        if not rows:
            return pl.DataFrame(schema=UNDERSTAT_MATCH_SCHEMA)
        return pl.DataFrame(rows, schema=UNDERSTAT_MATCH_SCHEMA)

    def run_live_ingestion(self) -> tuple[Path, Path]:
        season_out = self.cfg.bronze_dir / "season_totals" / "understat_season_totals.parquet"
        match_out = self.cfg.bronze_dir / "match_logs" / "understat_match_logs.parquet"
        season_out.parent.mkdir(parents=True, exist_ok=True)
        match_out.parent.mkdir(parents=True, exist_ok=True)

        season_frames: list[pl.DataFrame] = []
        for league_cfg in self.cfg.leagues["season_totals_targets"]["leagues"]:
            for season in self.cfg.leagues["season_totals_targets"]["seasons"]:
                df = self.scrape_league_season(league_cfg, season)
                if df.height > 0:
                    season_frames.append(df)

        if season_frames:
            pl.concat(season_frames).write_parquet(season_out)
        else:
            pl.DataFrame(schema=UNDERSTAT_SEASON_SCHEMA).write_parquet(season_out)

        match_frames: list[pl.DataFrame] = []
        for team_cfg in self.cfg.leagues["match_logs_targets"]:
            for season in team_cfg["seasons"]:
                df = self.scrape_team_match_logs(team_cfg, season)
                if df.height > 0:
                    match_frames.append(df)

        if match_frames:
            pl.concat(match_frames).write_parquet(match_out)
        else:
            pl.DataFrame(schema=UNDERSTAT_MATCH_SCHEMA).write_parquet(match_out)

        return season_out, match_out
