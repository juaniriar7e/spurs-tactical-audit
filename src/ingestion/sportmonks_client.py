"""Sportmonks Football API v3 client.

Calls `https://api.sportmonks.com/v3/football/players` using
`SPORTMONKS_API_TOKEN`, parses records into Pydantic v2 `SportmonksPlayerRecord`,
and persists them into `live_sportmonks_players` in DuckDB.
Returns gracefully with an empty list if the API token is unset.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import httpx
import pandas as pd
from pydantic import BaseModel, ConfigDict

SPORTMONKS_BASE_URL = "https://api.sportmonks.com/v3/football"
DEFAULT_DB_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "gold" / "tactical_audit.duckdb"
)


class SportmonksPlayerRecord(BaseModel):
    """Normalized player record from Sportmonks Football API v3."""

    model_config = ConfigDict(extra="ignore")

    player_id: int
    player_name: str
    common_name: str = ""
    firstname: str = ""
    lastname: str = ""
    nationality_id: int | None = None
    position_id: int | None = None
    date_of_birth: str = ""
    height: int | None = None
    weight: int | None = None
    fetched_at: str


def fetch_sportmonks_players(
    page: int = 1,
    per_page: int = 50,
    api_token: str | None = None,
    timeout: float = 20.0,
    client: httpx.Client | None = None,
    db_path: str | Path | None = None,
) -> list[SportmonksPlayerRecord]:
    """Fetch players from Sportmonks v3 API. Returns [] if token is unset."""
    token = api_token if api_token is not None else os.getenv("SPORTMONKS_API_TOKEN")
    if not token:
        return []

    url = f"{SPORTMONKS_BASE_URL}/players"
    params = {"api_token": token, "page": page, "per_page": per_page}
    headers = {
        "Authorization": token,
        "Accept": "application/json",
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
    players: list[SportmonksPlayerRecord] = []
    for item in payload.get("data", []):
        name = str(item.get("display_name") or item.get("name") or "").strip()
        if not name:
            name = f"{item.get('firstname', '')} {item.get('lastname', '')}".strip()
        players.append(
            SportmonksPlayerRecord(
                player_id=int(item["id"]),
                player_name=name,
                common_name=str(item.get("common_name") or "").strip(),
                firstname=str(item.get("firstname") or "").strip(),
                lastname=str(item.get("lastname") or "").strip(),
                nationality_id=item.get("nationality_id"),
                position_id=item.get("position_id"),
                date_of_birth=str(item.get("date_of_birth") or "").strip(),
                height=item.get("height"),
                weight=item.get("weight"),
                fetched_at=fetched_at,
            )
        )

    if db_path is not None and players:
        save_sportmonks_players_to_duckdb(players, db_path=db_path)

    return players


def save_sportmonks_players_to_duckdb(
    players: list[SportmonksPlayerRecord],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Create or replace `live_sportmonks_players` in DuckDB."""
    if not players:
        return 0
    df = pd.DataFrame([p.model_dump() for p in players])
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    try:
        con.register("_tmp_sportmonks", df)
        con.execute(
            "CREATE OR REPLACE TABLE live_sportmonks_players AS SELECT * FROM _tmp_sportmonks"
        )
        con.unregister("_tmp_sportmonks")
    finally:
        con.close()
    return len(df)
