"""Open Football Data API ingestion (StatsBomb Open Data + football-data.org).

Provides typed Pydantic v2 models, graceful offline fallbacks, and DuckDB
persistence into `bronze_open_competitions`.
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import httpx
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

STATSBOMB_COMPETITIONS_URL = (
    "https://raw.githubusercontent.com/statsbomb/open-data/master/data/competitions.json"
)
FOOTBALL_DATA_STANDINGS_URL = (
    "https://api.football-data.org/v4/competitions/{code}/standings"
)
FOOTBALL_DATA_SCORERS_URL = (
    "https://api.football-data.org/v4/competitions/{code}/scorers"
)
DEFAULT_DB_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "gold" / "tactical_audit.duckdb"
)
# Big 5 + Champions League + Eredivisie + Primeira Liga + Championship
EUROPEAN_COMPETITIONS = ["PL", "PD", "BL1", "SA", "FL1", "CL", "DED", "PPL", "ELC"]


class OpenCompetition(BaseModel):
    """Subset of StatsBomb open-data competition metadata."""

    model_config = ConfigDict(extra="ignore")

    competition_id: int
    season_id: int
    country_name: str
    competition_name: str
    competition_gender: str | None = None
    competition_youth: bool | None = None
    competition_international: bool | None = None
    season_name: str
    match_updated: str | None = None
    match_available: str | None = None


class OpenMatchSummary(BaseModel):
    """Normalized standing / match summary row from football-data.org."""

    model_config = ConfigDict(extra="ignore")

    position: int
    team_name: str
    team_tla: str | None = None
    played_games: int = 0
    won: int = 0
    draw: int = 0
    lost: int = 0
    points: int = 0
    goals_for: int = 0
    goals_against: int = 0
    goal_difference: int = 0
    extra: dict[str, Any] = Field(default_factory=dict)


def _offline_fallback_competitions() -> list[OpenCompetition]:
    """Minimal fallback dataset used only when network access is unavailable."""
    return [
        OpenCompetition(
            competition_id=2,
            season_id=27,
            country_name="England",
            competition_name="Premier League",
            competition_gender="male",
            season_name="2015/2016",
        ),
        OpenCompetition(
            competition_id=11,
            season_id=90,
            country_name="Spain",
            competition_name="La Liga",
            competition_gender="male",
            season_name="2020/2021",
        ),
    ]


def fetch_statsbomb_competitions(
    timeout: float = 15.0,
    url: str = STATSBOMB_COMPETITIONS_URL,
    client: httpx.Client | None = None,
) -> list[OpenCompetition]:
    """Fetch StatsBomb open-data competitions with graceful offline fallback."""
    try:
        if client is not None:
            resp = client.get(url, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
        else:
            with httpx.Client(timeout=timeout, follow_redirects=True) as http:
                resp = http.get(url)
                resp.raise_for_status()
                payload = resp.json()
        if not isinstance(payload, list):
            return _offline_fallback_competitions()
        return [OpenCompetition.model_validate(item) for item in payload]
    except (httpx.HTTPError, ValueError, TypeError):
        return _offline_fallback_competitions()


def fetch_football_data_standings(
    competition_code: str = "PL",
    api_key: str | None = None,
    timeout: float = 15.0,
    client: httpx.Client | None = None,
) -> list[OpenMatchSummary]:
    """Fetch league standings from football-data.org if an API key is available."""
    token = api_key if api_key is not None else os.environ.get("FOOTBALL_DATA_API_KEY")
    if not token:
        return []

    url = FOOTBALL_DATA_STANDINGS_URL.format(code=competition_code.upper())
    headers = {"X-Auth-Token": token}
    try:
        if client is not None:
            resp = client.get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
        else:
            with httpx.Client(timeout=timeout, follow_redirects=True) as http:
                resp = http.get(url, headers=headers)
                resp.raise_for_status()
                payload = resp.json()
    except (httpx.HTTPError, ValueError, TypeError):
        return []

    standings_blocks = payload.get("standings", []) if isinstance(payload, dict) else []
    table: list[dict[str, Any]] = []
    for block in standings_blocks:
        if block.get("type") == "TOTAL":
            table = block.get("table", [])
            break
    if not table and standings_blocks:
        table = standings_blocks[0].get("table", [])

    rows: list[OpenMatchSummary] = []
    for entry in table:
        team = entry.get("team") or {}
        rows.append(
            OpenMatchSummary(
                position=int(entry.get("position", 0)),
                team_name=str(team.get("name", "")),
                team_tla=team.get("tla"),
                played_games=int(entry.get("playedGames", 0)),
                won=int(entry.get("won", 0)),
                draw=int(entry.get("draw", 0)),
                lost=int(entry.get("lost", 0)),
                points=int(entry.get("points", 0)),
                goals_for=int(entry.get("goalsFor", 0)),
                goals_against=int(entry.get("goalsAgainst", 0)),
                goal_difference=int(entry.get("goalDifference", 0)),
            )
        )
    return rows


def save_open_competitions_to_duckdb(
    competitions: list[OpenCompetition],
    db_path: str | Path,
) -> int:
    """Persist open competitions into `bronze_open_competitions` in DuckDB."""
    records = [c.model_dump() for c in competitions]
    df = pd.DataFrame(records)
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    try:
        con.register("_tmp_open_comps", df)
        con.execute(
            "CREATE OR REPLACE TABLE bronze_open_competitions AS SELECT * FROM _tmp_open_comps"
        )
        con.unregister("_tmp_open_comps")
    finally:
        con.close()
    return len(df)


class EuropeanScorerRecord(BaseModel):
    """Normalized top-scorer record from football-data.org."""

    model_config = ConfigDict(extra="ignore")

    competition_code: str
    player_id: int
    player_name: str
    team_name: str
    played_matches: int | None = None
    goals: int | None = None
    assists: int | None = None
    penalties: int | None = None
    fetched_at: str


def fetch_football_data_scorers(
    competition_code: str = "PPL",
    limit: int = 50,
    api_key: str | None = None,
    timeout: float = 15.0,
    client: httpx.Client | None = None,
) -> list[EuropeanScorerRecord]:
    """Fetch top scorers for a European competition via football-data.org."""
    token = api_key if api_key is not None else os.environ.get("FOOTBALL_DATA_API_KEY")
    if not token:
        return []

    code = competition_code.upper()
    url = f"{FOOTBALL_DATA_SCORERS_URL.format(code=code)}?limit={int(limit)}"
    headers = {"X-Auth-Token": token}
    try:
        if client is not None:
            resp = client.get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
        else:
            with httpx.Client(timeout=timeout, follow_redirects=True) as http:
                resp = http.get(url, headers=headers)
                resp.raise_for_status()
                payload = resp.json()
    except (httpx.HTTPError, ValueError, TypeError):
        return []

    fetched_at = datetime.now(timezone.utc).isoformat()
    scorers = payload.get("scorers", []) if isinstance(payload, dict) else []
    rows: list[EuropeanScorerRecord] = []
    for entry in scorers:
        player = entry.get("player") or {}
        team = entry.get("team") or {}
        rows.append(
            EuropeanScorerRecord(
                competition_code=code,
                player_id=int(player.get("id", 0)),
                player_name=str(player.get("name", "")),
                team_name=str(team.get("name", "")),
                played_matches=entry.get("playedMatches"),
                goals=entry.get("goals"),
                assists=entry.get("assists"),
                penalties=entry.get("penalties"),
                fetched_at=fetched_at,
            )
        )
    return rows


def refresh_european_scorers(
    competitions: list[str] | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
    sleep_seconds: float = 6.5,
    limit: int = 50,
    api_key: str | None = None,
) -> dict[str, int]:
    """Loop over European competitions respecting 10 req/min free tier and save to DuckDB."""
    codes = competitions if competitions is not None else list(EUROPEAN_COMPETITIONS)
    all_rows: list[EuropeanScorerRecord] = []
    summary: dict[str, int] = {}

    total = len(codes)
    for idx, code in enumerate(codes, start=1):
        rows = fetch_football_data_scorers(
            competition_code=code, limit=limit, api_key=api_key
        )
        summary[code] = len(rows)
        all_rows.extend(rows)
        print(f"[{idx}/{total}] {code}: {len(rows)} scorers")
        if idx < total and sleep_seconds > 0:
            time.sleep(sleep_seconds)

    if all_rows:
        df = pd.DataFrame([r.model_dump() for r in all_rows])
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        con = duckdb.connect(str(path))
        try:
            con.register("_tmp_euro_scorers", df)
            con.execute(
                "CREATE OR REPLACE TABLE live_europe_scorers AS SELECT * FROM _tmp_euro_scorers"
            )
            con.unregister("_tmp_euro_scorers")
        finally:
            con.close()

    return summary


if __name__ == "__main__":
    counts = refresh_european_scorers()
    print(f"Done. Total scorers saved: {sum(counts.values())} | {counts}")
