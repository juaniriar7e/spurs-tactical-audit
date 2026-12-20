"""FBref modular scraper for Big-5 season_totals and Spurs/Brentford match_logs.

Writes strictly typed Polars Parquet files to data/bronze/season_totals/ and data/bronze/match_logs/.
Uses mandatory 4-6s rate-limiting and local caching via RateLimitedScraper.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import polars as pl
from bs4 import BeautifulSoup, Comment

from src.config_loader import ProjectConfig
from src.ingestion.base_scraper import RateLimitedScraper

logger = logging.getLogger(__name__)

FBREF_BASE = "https://fbref.com/en"

# Required bronze schema columns for FBref season_totals
FBREF_SEASON_SCHEMA: dict[str, pl.DataType] = {
    "player_id": pl.Utf8,
    "player_name": pl.Utf8,
    "team": pl.Utf8,
    "league": pl.Utf8,
    "season": pl.Utf8,
    "pos_raw": pl.Utf8,
    "age": pl.Float64,
    "minutes": pl.Float64,
    "touches": pl.Float64,
    "touches_mid_3rd": pl.Float64,
    "touches_att_pen": pl.Float64,
    "pass_cmp": pl.Float64,
    "pass_att": pl.Float64,
    "short_pass_cmp": pl.Float64,
    "short_pass_att": pl.Float64,
    # Historic Kaggle schema only publishes "% Short pass completed" (no counts)
    "short_pass_cmp_pct_raw": pl.Float64,
    "long_pass_att": pl.Float64,
    "long_pass_cmp": pl.Float64,
    "progressive_passes": pl.Float64,
    "progressive_carries": pl.Float64,
    "progressive_passes_received": pl.Float64,
    # FBref Passing "1/3": completed passes into the final third (xGBuildup proxy)
    "passes_into_final_third": pl.Float64,
    "tackles": pl.Float64,
    "tackles_won": pl.Float64,
    "tackles_def_3rd": pl.Float64,
    "tackles_att_3rd": pl.Float64,
    "interceptions": pl.Float64,
    "blocks": pl.Float64,
    "clearances": pl.Float64,
    "aerial_duels_won": pl.Float64,
    "aerial_duels_lost": pl.Float64,
    "take_ons_att": pl.Float64,
    "take_ons_won": pl.Float64,
    "miscontrols": pl.Float64,
    "dispossessed": pl.Float64,
    "sca": pl.Float64,
    "sca_live_pass": pl.Float64,
    "sca_dead_ball": pl.Float64,
    "crosses": pl.Float64,
    "crosses_into_pa": pl.Float64,
    "shots": pl.Float64,
    "fbref_npxg": pl.Float64,
}

FBREF_MATCH_SCHEMA: dict[str, pl.DataType] = {
    "match_id": pl.Utf8,
    "match_date": pl.Utf8,
    "matchweek": pl.Int64,
    "opponent": pl.Utf8,
    "venue": pl.Utf8,
    "formation": pl.Utf8,
    "team_xg": pl.Float64,
    "opp_xg": pl.Float64,
    "team_goals": pl.Float64,
    "opp_goals": pl.Float64,
    "match_performance_rating": pl.Float64,
    **FBREF_SEASON_SCHEMA,
}

STAT_CATEGORIES = ["stats", "passing", "passing_types", "gca", "defense", "possession", "misc"]


def _parse_float(val: str | None) -> float:
    if val is None:
        return 0.0
    cleaned = val.strip().replace(",", "").replace("%", "")
    if not cleaned or cleaned in {"-", "—"}:
        return 0.0
    # Age formatted as "23-145" -> 23.4
    if "-" in cleaned and cleaned.count("-") == 1 and cleaned[0].isdigit():
        years, days = cleaned.split("-")
        try:
            return round(float(years) + float(days) / 365.25, 2)
        except ValueError:
            return 0.0
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def _extract_table_rows(html: str, table_id_prefix: str) -> list[dict[str, str]]:
    """Extract FBref table rows, including tables wrapped inside HTML comments."""
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table", id=re.compile(f"^{re.escape(table_id_prefix)}"))

    if table is None:
        for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
            if table_id_prefix in comment:
                comment_soup = BeautifulSoup(str(comment), "lxml")
                table = comment_soup.find("table", id=re.compile(f"^{re.escape(table_id_prefix)}"))
                if table is not None:
                    break

    if table is None:
        return []

    rows: list[dict[str, str]] = []
    tbody = table.find("tbody")
    if tbody is None:
        return rows

    for tr in tbody.find_all("tr"):
        if "thead" in (tr.get("class") or []) or "spacer" in (tr.get("class") or []):
            continue
        row_data: dict[str, str] = {}
        for cell in tr.find_all(["th", "td"]):
            stat = cell.get("data-stat")
            if not stat:
                continue
            row_data[stat] = cell.get_text(strip=True)
            if stat == "player":
                a_tag = cell.find("a", href=True)
                if a_tag and "/players/" in a_tag["href"]:
                    parts = a_tag["href"].split("/")
                    if len(parts) >= 4:
                        row_data["player_id"] = parts[3]
        if row_data.get("player"):
            rows.append(row_data)
    return rows


class FBrefScraper:
    """Downloads and normalizes FBref season totals and team match logs to Parquet."""

    def __init__(self, cfg: ProjectConfig) -> None:
        self.cfg = cfg
        self.cache_dir = cfg.bronze_dir / "_http_cache" / "fbref"
        self.scraper = RateLimitedScraper(cfg.leagues["scraping"], self.cache_dir)

    def close(self) -> None:
        self.scraper.close()

    def scrape_league_season_totals(
        self,
        league_cfg: dict[str, Any],
        season: str,
    ) -> pl.DataFrame:
        """Scrape all stat categories for a league/season and merge into a single Polars DataFrame."""
        comp_id = league_cfg["fbref_comp_id"]
        slug = league_cfg["fbref_slug"]
        league_code = league_cfg["code"]

        merged: dict[tuple[str, str], dict[str, Any]] = {}
        for cat in STAT_CATEGORIES:
            url = f"{FBREF_BASE}/comps/{comp_id}/{season}/{cat}/{season}-{slug}-Stats"
            logger.info("Fetching FBref %s %s [%s]", league_code, season, cat)
            html = self.scraper.fetch_text(url)
            rows = _extract_table_rows(html, f"stats_{cat}")
            for r in rows:
                p_name = r.get("player", "")
                team = r.get("team", "")
                p_id = r.get("player_id") or f"fb_{abs(hash((p_name, team))) % 10**8}"
                key = (p_id, team)
                rec = merged.setdefault(
                    key,
                    {
                        "player_id": p_id,
                        "player_name": p_name,
                        "team": team,
                        "league": league_code,
                        "season": season,
                        "pos_raw": r.get("position", "CM"),
                        "age": _parse_float(r.get("age")),
                        "minutes": 0.0,
                        "touches": 0.0,
                        "touches_mid_3rd": 0.0,
                        "touches_att_pen": 0.0,
                        "pass_cmp": 0.0,
                        "pass_att": 0.0,
                        "short_pass_cmp": 0.0,
                        "short_pass_att": 0.0,
                        "long_pass_att": 0.0,
                        "long_pass_cmp": 0.0,
                        "progressive_passes": 0.0,
                        "progressive_carries": 0.0,
                        "progressive_passes_received": 0.0,
                        "tackles": 0.0,
                        "tackles_won": 0.0,
                        "tackles_def_3rd": 0.0,
                        "tackles_att_3rd": 0.0,
                        "interceptions": 0.0,
                        "blocks": 0.0,
                        "clearances": 0.0,
                        "aerial_duels_won": 0.0,
                        "aerial_duels_lost": 0.0,
                        "take_ons_att": 0.0,
                        "take_ons_won": 0.0,
                        "miscontrols": 0.0,
                        "dispossessed": 0.0,
                        "sca": 0.0,
                        "sca_live_pass": 0.0,
                        "sca_dead_ball": 0.0,
                        "crosses": 0.0,
                        "crosses_into_pa": 0.0,
                        "shots": 0.0,
                        "fbref_npxg": 0.0,
                    },
                )
                if cat == "stats":
                    rec["minutes"] = _parse_float(r.get("minutes"))
                    rec["fbref_npxg"] = _parse_float(r.get("npxg"))
                    rec["progressive_carries"] = _parse_float(r.get("progressive_carries"))
                    rec["progressive_passes"] = _parse_float(r.get("progressive_passes"))
                    rec["progressive_passes_received"] = _parse_float(
                        r.get("progressive_passes_received")
                    )
                    rec["shots"] = _parse_float(r.get("shots"))
                elif cat == "passing":
                    rec["pass_cmp"] = _parse_float(r.get("passes_completed"))
                    rec["pass_att"] = _parse_float(r.get("passes"))
                    rec["short_pass_cmp"] = _parse_float(r.get("passes_completed_short"))
                    rec["short_pass_att"] = _parse_float(r.get("passes_short"))
                    rec["long_pass_cmp"] = _parse_float(r.get("passes_completed_long"))
                    rec["long_pass_att"] = _parse_float(r.get("passes_long"))
                    rec["crosses_into_pa"] = _parse_float(r.get("crosses_into_penalty_area"))
                elif cat == "passing_types":
                    rec["crosses"] = _parse_float(r.get("crosses"))
                elif cat == "gca":
                    rec["sca"] = _parse_float(r.get("sca"))
                    rec["sca_live_pass"] = _parse_float(r.get("sca_passes_live"))
                    rec["sca_dead_ball"] = _parse_float(r.get("sca_passes_dead"))
                elif cat == "defense":
                    rec["tackles"] = _parse_float(r.get("tackles"))
                    rec["tackles_won"] = _parse_float(r.get("tackles_won"))
                    rec["tackles_def_3rd"] = _parse_float(r.get("tackles_def_3rd"))
                    rec["tackles_att_3rd"] = _parse_float(r.get("tackles_att_3rd"))
                    rec["interceptions"] = _parse_float(r.get("interceptions"))
                    rec["blocks"] = _parse_float(r.get("blocks"))
                    rec["clearances"] = _parse_float(r.get("clearances"))
                elif cat == "possession":
                    rec["touches"] = _parse_float(r.get("touches"))
                    rec["touches_mid_3rd"] = _parse_float(r.get("touches_mid_3rd"))
                    rec["touches_att_pen"] = _parse_float(r.get("touches_att_pen_area"))
                    rec["take_ons_att"] = _parse_float(r.get("take_ons"))
                    rec["take_ons_won"] = _parse_float(r.get("take_ons_won"))
                    rec["miscontrols"] = _parse_float(r.get("miscontrols"))
                    rec["dispossessed"] = _parse_float(r.get("dispossessed"))
                elif cat == "misc":
                    rec["aerial_duels_won"] = _parse_float(r.get("aerials_won"))
                    rec["aerial_duels_lost"] = _parse_float(r.get("aerials_lost"))

        if not merged:
            return pl.DataFrame(schema=FBREF_SEASON_SCHEMA)
        return pl.DataFrame(list(merged.values()), schema=FBREF_SEASON_SCHEMA)

    def scrape_team_schedule_links(self, team_cfg: dict[str, Any], season: str) -> list[dict[str, Any]]:
        """Fetch FBref team schedule page to obtain match report URLs for match-level scraping."""
        team_id = team_cfg["fbref_team_id"]
        slug = team_cfg["fbref_slug"]
        url = f"{FBREF_BASE}/squads/{team_id}/{season}/matchlogs/all_comps/schedule/{slug}-Scores-and-Fixtures-All-Competitions"
        html = self.scraper.fetch_text(url)
        soup = BeautifulSoup(html, "lxml")
        table = soup.find("table", id=re.compile(r"^matchlogs_"))
        if table is None:
            return []

        matches: list[dict[str, Any]] = []
        for idx, tr in enumerate(table.find("tbody").find_all("tr"), start=1):
            if "thead" in (tr.get("class") or []):
                continue
            comp_cell = tr.find("td", {"data-stat": "comp"})
            if comp_cell and "Premier League" not in comp_cell.get_text(strip=True):
                continue
            report_cell = tr.find("td", {"data-stat": "match_report"})
            a_tag = report_cell.find("a", href=True) if report_cell else None
            if not a_tag or "/matches/" not in a_tag["href"]:
                continue
            date_cell = tr.find(["th", "td"], {"data-stat": "date"})
            opp_cell = tr.find("td", {"data-stat": "opponent"})
            venue_cell = tr.find("td", {"data-stat": "venue"})
            form_cell = tr.find("td", {"data-stat": "formation"})
            xg_for = tr.find("td", {"data-stat": "xg_for"})
            xg_ag = tr.find("td", {"data-stat": "xg_against"})
            gf = tr.find("td", {"data-stat": "goals_for"})
            ga = tr.find("td", {"data-stat": "goals_against"})

            matches.append(
                {
                    "match_url": f"https://fbref.com{a_tag['href']}",
                    "match_id": a_tag["href"].split("/")[3],
                    "match_date": date_cell.get_text(strip=True) if date_cell else "",
                    "matchweek": idx,
                    "opponent": opp_cell.get_text(strip=True) if opp_cell else "",
                    "venue": venue_cell.get_text(strip=True) if venue_cell else "Home",
                    "formation": form_cell.get_text(strip=True) if form_cell else "4-3-3",
                    "team_xg": _parse_float(xg_for.get_text(strip=True) if xg_for else None),
                    "opp_xg": _parse_float(xg_ag.get_text(strip=True) if xg_ag else None),
                    "team_goals": _parse_float(gf.get_text(strip=True) if gf else None),
                    "opp_goals": _parse_float(ga.get_text(strip=True) if ga else None),
                }
            )
        return matches

    def run_live_ingestion(self) -> tuple[Path, Path]:
        """Run full live FBref ingestion for season_totals (Big-5) and match_logs (Spurs/Brentford)."""
        season_out = self.cfg.bronze_dir / "season_totals" / "fbref_season_totals.parquet"
        match_out = self.cfg.bronze_dir / "match_logs" / "fbref_match_logs.parquet"
        season_out.parent.mkdir(parents=True, exist_ok=True)
        match_out.parent.mkdir(parents=True, exist_ok=True)

        season_frames: list[pl.DataFrame] = []
        for league_cfg in self.cfg.leagues["season_totals_targets"]["leagues"]:
            for season in self.cfg.leagues["season_totals_targets"]["seasons"]:
                df = self.scrape_league_season_totals(league_cfg, season)
                if df.height > 0:
                    season_frames.append(df)

        if season_frames:
            pl.concat(season_frames).write_parquet(season_out)
        else:
            pl.DataFrame(schema=FBREF_SEASON_SCHEMA).write_parquet(season_out)

        # Match logs extraction per team/season
        match_rows: list[dict[str, Any]] = []
        for team_cfg in self.cfg.leagues["match_logs_targets"]:
            team_id = team_cfg["fbref_team_id"]
            for season in team_cfg["seasons"]:
                schedule = self.scrape_team_schedule_links(team_cfg, season)
                for match_meta in schedule:
                    html = self.scraper.fetch_text(match_meta["match_url"])
                    summary_rows = _extract_table_rows(html, f"stats_{team_id}_summary")
                    passing_rows = {
                        r.get("player", ""): r
                        for r in _extract_table_rows(html, f"stats_{team_id}_passing")
                    }
                    defense_rows = {
                        r.get("player", ""): r
                        for r in _extract_table_rows(html, f"stats_{team_id}_defense")
                    }
                    poss_rows = {
                        r.get("player", ""): r
                        for r in _extract_table_rows(html, f"stats_{team_id}_possession")
                    }
                    misc_rows = {
                        r.get("player", ""): r
                        for r in _extract_table_rows(html, f"stats_{team_id}_misc")
                    }
                    for s_row in summary_rows:
                        pname = s_row.get("player", "")
                        p_row = passing_rows.get(pname, {})
                        d_row = defense_rows.get(pname, {})
                        po_row = poss_rows.get(pname, {})
                        m_row = misc_rows.get(pname, {})
                        mins = _parse_float(s_row.get("minutes"))
                        if mins <= 0:
                            continue
                        xg_diff = match_meta["team_xg"] - match_meta["opp_xg"]
                        match_rows.append(
                            {
                                **match_meta,
                                "player_id": s_row.get("player_id")
                                or f"fb_{abs(hash((pname, team_cfg['team']))) % 10**8}",
                                "player_name": pname,
                                "team": team_cfg["team"],
                                "league": team_cfg["league"],
                                "season": season,
                                "pos_raw": s_row.get("position", "CM"),
                                "age": _parse_float(s_row.get("age")),
                                "minutes": mins,
                                "touches": _parse_float(s_row.get("touches")),
                                "touches_mid_3rd": _parse_float(po_row.get("touches_mid_3rd")),
                                "touches_att_pen": _parse_float(po_row.get("touches_att_pen_area")),
                                "pass_cmp": _parse_float(s_row.get("passes_completed")),
                                "pass_att": _parse_float(s_row.get("passes")),
                                "short_pass_cmp": _parse_float(p_row.get("passes_completed_short")),
                                "short_pass_att": _parse_float(p_row.get("passes_short")),
                                "long_pass_att": _parse_float(p_row.get("passes_long")),
                                "long_pass_cmp": _parse_float(p_row.get("passes_completed_long")),
                                "progressive_passes": _parse_float(s_row.get("progressive_passes")),
                                "progressive_carries": _parse_float(
                                    s_row.get("progressive_carries")
                                ),
                                "progressive_passes_received": _parse_float(
                                    po_row.get("progressive_passes_received")
                                ),
                                "tackles": _parse_float(d_row.get("tackles")),
                                "tackles_won": _parse_float(d_row.get("tackles_won")),
                                "tackles_def_3rd": _parse_float(d_row.get("tackles_def_3rd")),
                                "tackles_att_3rd": _parse_float(d_row.get("tackles_att_3rd")),
                                "interceptions": _parse_float(d_row.get("interceptions")),
                                "blocks": _parse_float(d_row.get("blocks")),
                                "clearances": _parse_float(d_row.get("clearances")),
                                "aerial_duels_won": _parse_float(m_row.get("aerials_won")),
                                "aerial_duels_lost": _parse_float(m_row.get("aerials_lost")),
                                "take_ons_att": _parse_float(s_row.get("take_ons")),
                                "take_ons_won": _parse_float(s_row.get("take_ons_won")),
                                "miscontrols": _parse_float(po_row.get("miscontrols")),
                                "dispossessed": _parse_float(po_row.get("dispossessed")),
                                "sca": _parse_float(s_row.get("sca")),
                                "sca_live_pass": _parse_float(s_row.get("sca")) * 0.72,
                                "sca_dead_ball": _parse_float(s_row.get("sca")) * 0.14,
                                "crosses": _parse_float(m_row.get("crosses")),
                                "crosses_into_pa": _parse_float(
                                    p_row.get("crosses_into_penalty_area")
                                ),
                                "shots": _parse_float(s_row.get("shots")),
                                "fbref_npxg": _parse_float(s_row.get("npxg")),
                                "match_performance_rating": round(
                                    6.5
                                    + 0.35 * xg_diff
                                    + 0.25 * _parse_float(s_row.get("npxg"))
                                    + 0.12 * _parse_float(s_row.get("sca")),
                                    3,
                                ),
                            }
                        )

        if match_rows:
            clean_rows = [
                {k: v for k, v in r.items() if k in FBREF_MATCH_SCHEMA} for r in match_rows
            ]
            pl.DataFrame(clean_rows, schema=FBREF_MATCH_SCHEMA).write_parquet(match_out)
        else:
            pl.DataFrame(schema=FBREF_MATCH_SCHEMA).write_parquet(match_out)

        return season_out, match_out
