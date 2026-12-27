"""Live FPL Official API updater for 2026/27 Premier League player stats.

Calls `https://fantasy.premierleague.com/api/bootstrap-static/` and persists
normalized player rows into `live_fpl_2627_players` in DuckDB.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import duckdb
import httpx
import pandas as pd
from pydantic import BaseModel, ConfigDict

FPL_BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
DEFAULT_DB_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "gold" / "tactical_audit.duckdb"
)

ELEMENT_TYPE_TO_POS = {
    1: "GK",
    2: "DEF",
    3: "MID",
    4: "FWD",
}


class FPLLivePlayer(BaseModel):
    """Normalized live player record from the official FPL bootstrap-static API."""

    model_config = ConfigDict(extra="ignore")

    fpl_element: int
    player_name: str
    team_name: str
    pos_group: str
    starts: int = 0
    minutes: int = 0
    goals: int = 0
    assists: int = 0
    xg: float = 0.0
    xa: float = 0.0
    xgi_per_90: float = 0.0
    bps: int = 0
    bps_per_90: float = 0.0
    fetched_at: str


def fetch_fpl_live_players(
    team_filter: str | None = None,
    timeout: float = 20.0,
    client: httpx.Client | None = None,
    url: str = FPL_BOOTSTRAP_URL,
) -> list[FPLLivePlayer]:
    """Fetch live 2026/27 player stats from the official FPL bootstrap-static endpoint."""
    headers = {"User-Agent": "spurs-tactical-audit/1.0"}
    if client is not None:
        resp = client.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
    else:
        with httpx.Client(timeout=timeout, follow_redirects=True) as http:
            resp = http.get(url, headers=headers)
            resp.raise_for_status()
            payload = resp.json()

    teams_by_id: dict[int, str] = {
        int(t["id"]): str(t.get("name", ""))
        for t in payload.get("teams", [])
    }
    fetched_at = datetime.now(timezone.utc).isoformat()
    filter_needle = team_filter.strip().lower() if team_filter else None

    players: list[FPLLivePlayer] = []
    for elem in payload.get("elements", []):
        team_name = teams_by_id.get(int(elem.get("team", -1)), "Unknown")
        if filter_needle and filter_needle not in team_name.lower():
            continue

        first_name = str(elem.get("first_name", "")).strip()
        second_name = str(elem.get("second_name", "")).strip()
        player_name = f"{first_name} {second_name}".strip() or str(elem.get("web_name", ""))

        minutes = int(elem.get("minutes", 0) or 0)
        xg = float(elem.get("expected_goals", 0.0) or 0.0)
        xa = float(elem.get("expected_assists", 0.0) or 0.0)
        bps = int(elem.get("bps", 0) or 0)

        xgi_per_90 = round(((xg + xa) * 90.0) / minutes, 4) if minutes > 0 else 0.0
        bps_per_90 = round((bps * 90.0) / minutes, 4) if minutes > 0 else 0.0

        players.append(
            FPLLivePlayer(
                fpl_element=int(elem["id"]),
                player_name=player_name,
                team_name=team_name,
                pos_group=ELEMENT_TYPE_TO_POS.get(int(elem.get("element_type", 0)), "UNK"),
                starts=int(elem.get("starts", 0) or 0),
                minutes=minutes,
                goals=int(elem.get("goals_scored", 0) or 0),
                assists=int(elem.get("assists", 0) or 0),
                xg=round(xg, 4),
                xa=round(xa, 4),
                xgi_per_90=xgi_per_90,
                bps=bps,
                bps_per_90=bps_per_90,
                fetched_at=fetched_at,
            )
        )
    return players


def save_fpl_live_to_duckdb(
    players: list[FPLLivePlayer],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Create or replace `live_fpl_2627_players` in DuckDB with live FPL player rows."""
    df = pd.DataFrame([p.model_dump() for p in players])
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    try:
        con.register("_tmp_live_fpl", df)
        con.execute(
            "CREATE OR REPLACE TABLE live_fpl_2627_players AS SELECT * FROM _tmp_live_fpl"
        )
        con.unregister("_tmp_live_fpl")
    finally:
        con.close()
    return len(df)


def main() -> None:
    players = fetch_fpl_live_players()
    n_saved = save_fpl_live_to_duckdb(players, DEFAULT_DB_PATH)
    spurs = [p for p in players if "spurs" in p.team_name.lower() or "tottenham" in p.team_name.lower()]
    print(f"Saved {n_saved} live FPL 2026/27 players ({len(spurs)} Spurs) to {DEFAULT_DB_PATH}")
    matches = [p for p in players if "williams-barnett" in p.player_name.lower() or "barnett" in p.player_name.lower()]
    if matches:
        for m in matches:
            print("Luca Williams-Barnett:", m.model_dump())
    else:
        print("Luca Williams-Barnett: not found in live FPL payload")


if __name__ == "__main__":
    main()
