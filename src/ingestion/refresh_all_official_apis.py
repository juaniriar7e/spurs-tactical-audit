"""Unified orchestrator to refresh all official football APIs gracefully.

Runs each connector independently, catches network/timeout errors per source,
skips keyed APIs cleanly when environment variables are unset, and returns a
structured per-source status dictionary.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from src.ingestion.apifootball_client import fetch_apifootball_players
from src.ingestion.clubelo_api import refresh_clubelo
from src.ingestion.fpl_live_api import fetch_fpl_live_players, save_fpl_live_to_duckdb
from src.ingestion.open_football_api import refresh_european_scorers
from src.ingestion.sportmonks_client import fetch_sportmonks_players

DEFAULT_DB_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "gold" / "tactical_audit.duckdb"
)

# API-Football v3 league IDs for priority refresh: PL (39), Championship (40), Primeira Liga (94)
PRIORITY_APIFOOTBALL_LEAGUES: dict[int, str] = {
    39: "PL",
    40: "Championship",
    94: "Primeira Liga",
}


def refresh_all_official_apis(
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Run all official football API connectors and return per-source status."""
    path = Path(db_path)
    results: dict[str, Any] = {}

    # 1. FPL Official API (always runs, no key required)
    try:
        fpl_players = fetch_fpl_live_players()
        fpl_count = save_fpl_live_to_duckdb(fpl_players, db_path=path)
        spurs_count = sum(
            1
            for p in fpl_players
            if "spurs" in p.team_name.lower() or "tottenham" in p.team_name.lower()
        )
        results["fpl_official"] = {
            "status": "ok",
            "count": fpl_count,
            "spurs_count": spurs_count,
        }
    except Exception as exc:
        results["fpl_official"] = {"status": "error", "error": str(exc)}

    # 2. ClubElo API (no key required; gracefully handle timeouts)
    try:
        clubs, strengths = refresh_clubelo(db_path=path)
        results["clubelo"] = {
            "status": "ok",
            "snapshot_date": clubs[0].snapshot_date if clubs else None,
            "clubs_count": len(clubs),
            "leagues_count": len(strengths),
        }
    except Exception as exc:
        results["clubelo"] = {"status": "error", "error": str(exc)}

    # 3. Football-Data.org (optional key)
    if os.getenv("FOOTBALL_DATA_API_KEY"):
        try:
            fd_count = refresh_european_scorers(db_path=path)
            results["football_data_org"] = {"status": "ok", "count": fd_count}
        except Exception as exc:
            results["football_data_org"] = {"status": "error", "error": str(exc)}
    else:
        results["football_data_org"] = {"status": "skipped (no key)"}

    # 4. API-Football v3 (optional key; respects 7-day DuckDB cache)
    if os.getenv("API_FOOTBALL_KEY"):
        league_counts: dict[str, int] = {}
        try:
            for league_id, label in PRIORITY_APIFOOTBALL_LEAGUES.items():
                rows = fetch_apifootball_players(
                    league_id=league_id, season=2026, page=1, db_path=path
                )
                league_counts[label] = len(rows)
            results["apifootball_v3"] = {
                "status": "ok",
                "leagues": league_counts,
                "total": sum(league_counts.values()),
            }
        except Exception as exc:
            results["apifootball_v3"] = {
                "status": "error",
                "error": str(exc),
                "leagues": league_counts,
            }
    else:
        results["apifootball_v3"] = {"status": "skipped (no key)"}

    # 5. Sportmonks v3 (optional token)
    if os.getenv("SPORTMONKS_API_TOKEN"):
        try:
            sm_rows = fetch_sportmonks_players(db_path=path)
            results["sportmonks_v3"] = {"status": "ok", "count": len(sm_rows)}
        except Exception as exc:
            results["sportmonks_v3"] = {"status": "error", "error": str(exc)}
    else:
        results["sportmonks_v3"] = {"status": "skipped (no key)"}

    return results


def main() -> None:
    summary = refresh_all_official_apis(DEFAULT_DB_PATH)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
