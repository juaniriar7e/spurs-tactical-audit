"""API-Football v3 client with 7-day DuckDB caching.

Calls `https://v3.football.api-sports.io/players` using `API_FOOTBALL_KEY`
(`x-apisports-key` header) and caches normalized tactical player stats in
`live_apifootball_players` inside DuckDB for 7 days to preserve the 100 req/day
free tier quota.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import duckdb
import httpx
import pandas as pd
from pydantic import BaseModel, ConfigDict

APIFOOTBALL_BASE_URL = "https://v3.football.api-sports.io"
DEFAULT_DB_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "gold" / "tactical_audit.duckdb"
)
CACHE_TTL_DAYS = 7

TOP_10_LEAGUES: dict[int, str] = {
    39: "ENG-Premier League",
    40: "ENG-Championship",
    140: "ESP-La Liga",
    78: "GER-Bundesliga",
    135: "ITA-Serie A",
    61: "FRA-Ligue 1",
    94: "POR-Primeira Liga",
    88: "NED-Eredivisie",
    144: "BEL-Pro League",
    179: "SCO-Premiership",
}


class APIFootballPlayerStats(BaseModel):
    """Normalized tactical player statistics from API-Football v3."""

    model_config = ConfigDict(extra="ignore")

    player_id: int
    player_name: str
    team_name: str
    league_id: int
    league_name: str
    season: int
    page: int = 1
    position: str = ""
    age: int | None = None
    nationality: str = ""
    minutes: int = 0
    appearances: int = 0
    goals: int = 0
    assists: int = 0
    shots_total: int = 0
    shots_on: int = 0
    passes_total: int = 0
    passes_key: int = 0
    pass_accuracy: float = 0.0
    tackles: int = 0
    interceptions: int = 0
    duels_won: int = 0
    duels_total: int = 0
    dribbles_success: int = 0
    dribbles_attempts: int = 0
    fetched_at: str


def _parse_int(value: Any) -> int:
    try:
        return int(value) if value is not None else 0
    except (TypeError, ValueError):
        return 0


def _parse_float(value: Any) -> float:
    try:
        return float(value) if value is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def _load_cached_players(
    league_id: int,
    season: int,
    page: int,
    db_path: Path,
    cache_ttl_days: int = CACHE_TTL_DAYS,
) -> list[APIFootballPlayerStats] | None:
    """Return cached rows if fresh within `cache_ttl_days`, else None."""
    if not db_path.exists():
        return None
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = {t[0] for t in con.execute("SHOW TABLES").fetchall()}
        if "live_apifootball_players" not in tables:
            return None
        df = con.execute(
            """
            SELECT *
            FROM live_apifootball_players
            WHERE league_id = ? AND season = ? AND page = ?
            """,
            [league_id, season, page],
        ).df()
        if df.empty:
            return None
        newest = max(
            datetime.fromisoformat(str(ts)) for ts in df["fetched_at"].dropna().tolist()
        )
        if newest.tzinfo is None:
            newest = newest.replace(tzinfo=timezone.utc)
        if datetime.now(timezone.utc) - newest > timedelta(days=cache_ttl_days):
            return None
        return [APIFootballPlayerStats(**row) for row in df.to_dict(orient="records")]
    finally:
        con.close()


def save_apifootball_players_to_duckdb(
    players: list[APIFootballPlayerStats],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Upsert API-Football player stats into `live_apifootball_players` in DuckDB."""
    if not players:
        return 0
    df = pd.DataFrame([p.model_dump() for p in players])
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    try:
        tables = {t[0] for t in con.execute("SHOW TABLES").fetchall()}
        con.register("_tmp_apifootball", df)
        if "live_apifootball_players" not in tables:
            con.execute(
                "CREATE TABLE live_apifootball_players AS SELECT * FROM _tmp_apifootball"
            )
        else:
            keys = {(p.league_id, p.season, p.page) for p in players}
            for lid, sea, pg in keys:
                con.execute(
                    "DELETE FROM live_apifootball_players "
                    "WHERE league_id = ? AND season = ? AND page = ?",
                    [lid, sea, pg],
                )
            con.execute(
                "INSERT INTO live_apifootball_players SELECT * FROM _tmp_apifootball"
            )
        con.unregister("_tmp_apifootball")
    finally:
        con.close()
    return len(df)


def fetch_apifootball_players(
    league_id: int,
    season: int = 2026,
    page: int = 1,
    api_key: str | None = None,
    timeout: float = 20.0,
    client: httpx.Client | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
    use_cache: bool = True,
    cache_ttl_days: int = CACHE_TTL_DAYS,
) -> list[APIFootballPlayerStats]:
    """Fetch player tactical stats for a league/season/page with 7-day DuckDB cache."""
    resolved_key = api_key if api_key is not None else os.getenv("API_FOOTBALL_KEY")
    if not resolved_key:
        return []

    path = Path(db_path)
    if use_cache:
        cached = _load_cached_players(league_id, season, page, path, cache_ttl_days)
        if cached is not None:
            return cached

    url = f"{APIFOOTBALL_BASE_URL}/players"
    params = {"league": league_id, "season": season, "page": page}
    headers = {
        "x-apisports-key": resolved_key,
        "User-Agent": "spurs-tactical-audit/1.0",
    }

    if client is not None:
        resp = client.get(url, params=params, headers=headers, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
    else:
        with httpx.Client(timeout=timeout, follow_redirects=True) as http:
            resp = http.get(url, params=params, headers=headers)
            resp.raise_for_status()
            payload = resp.json()

    fetched_at = datetime.now(timezone.utc).isoformat()
    league_name = TOP_10_LEAGUES.get(league_id, f"LEAGUE-{league_id}")
    players: list[APIFootballPlayerStats] = []

    for item in payload.get("response", []):
        p_info = item.get("player") or {}
        stats_list = item.get("statistics") or []
        if not stats_list:
            continue
        st = stats_list[0] or {}
        team_info = st.get("team") or {}
        games = st.get("games") or {}
        goals = st.get("goals") or {}
        shots = st.get("shots") or {}
        passes = st.get("passes") or {}
        tackles = st.get("tackles") or {}
        duels = st.get("duels") or {}
        dribbles = st.get("dribbles") or {}

        players.append(
            APIFootballPlayerStats(
                player_id=_parse_int(p_info.get("id")),
                player_name=str(p_info.get("name", "")).strip(),
                team_name=str(team_info.get("name", "")).strip(),
                league_id=league_id,
                league_name=league_name,
                season=season,
                page=page,
                position=str(games.get("position", "") or "").strip(),
                age=p_info.get("age"),
                nationality=str(p_info.get("nationality", "") or "").strip(),
                minutes=_parse_int(games.get("minutes")),
                appearances=_parse_int(games.get("appearences")),
                goals=_parse_int(goals.get("total")),
                assists=_parse_int(goals.get("assists")),
                shots_total=_parse_int(shots.get("total")),
                shots_on=_parse_int(shots.get("on")),
                passes_total=_parse_int(passes.get("total")),
                passes_key=_parse_int(passes.get("key")),
                pass_accuracy=_parse_float(passes.get("accuracy")),
                tackles=_parse_int(tackles.get("total")),
                interceptions=_parse_int(tackles.get("interceptions")),
                duels_won=_parse_int(duels.get("won")),
                duels_total=_parse_int(duels.get("total")),
                dribbles_success=_parse_int(dribbles.get("success")),
                dribbles_attempts=_parse_int(dribbles.get("attempts")),
                fetched_at=fetched_at,
            )
        )

    if use_cache and players:
        save_apifootball_players_to_duckdb(players, db_path=path)

    return players
