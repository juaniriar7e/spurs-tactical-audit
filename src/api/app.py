"""FastAPI application exposing Spurs Tactical Audit data & model comparisons."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
from fastapi import FastAPI, HTTPException

from src.ingestion.clubelo_api import refresh_clubelo
from src.ingestion.fpl_live_api import fetch_fpl_live_players, save_fpl_live_to_duckdb
from src.ingestion.refresh_all_official_apis import refresh_all_official_apis
from src.ingestion.open_football_api import (
    fetch_statsbomb_competitions,
    save_open_competitions_to_duckdb,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "gold" / "tactical_audit.duckdb"
DEFAULT_COMPARE_JSON = PROJECT_ROOT / "reports" / "model_comparison_lgbm_vs_mlp.json"


def _connect_readonly(db_path: Path = DEFAULT_DB_PATH) -> duckdb.DuckDBPyConnection:
    if not db_path.exists():
        raise HTTPException(status_code=503, detail=f"DuckDB not found at {db_path}")
    return duckdb.connect(str(db_path), read_only=True)


def _df_to_records(df: Any) -> list[dict[str, Any]]:
    return json.loads(df.to_json(orient="records", date_format="iso"))


app = FastAPI(
    title="Spurs Tactical Audit API",
    version="1.0.0",
    description="Read-only API for squad fit audits, scouting recommendations, and model comparisons.",
)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "duckdb_exists": DEFAULT_DB_PATH.exists(),
        "model_comparison_exists": DEFAULT_COMPARE_JSON.exists(),
    }


@app.get("/squad/audit/{manager}")
def squad_audit(manager: str) -> dict[str, Any]:
    con = _connect_readonly()
    try:
        needle = manager.strip().lower().replace("-", "_").replace(" ", "_")
        df = con.execute(
            """
            SELECT *
            FROM gold_squad_audit_verdicts
            WHERE LOWER(REPLACE(COALESCE(target_manager, ''), ' ', '_')) LIKE ?
               OR LOWER(REPLACE(COALESCE(era_manager, ''), ' ', '_')) LIKE ?
            ORDER BY tactical_fit_z DESC NULLS LAST
            """,
            [f"%{needle}%", f"%{needle}%"],
        ).df()
        return {"manager": manager, "count": len(df), "players": _df_to_records(df)}
    finally:
        con.close()


@app.get("/scouting/{position}")
def scouting(position: str, limit: int = 10) -> dict[str, Any]:
    con = _connect_readonly()
    try:
        pos = position.strip().upper()
        df = con.execute(
            """
            SELECT *
            FROM gold_scouting_recommendations
            WHERE UPPER(pos_group) = ?
            ORDER BY rank ASC NULLS LAST, perfect_fit_score DESC NULLS LAST
            LIMIT ?
            """,
            [pos, max(1, min(limit, 50))],
        ).df()
        return {"position": pos, "count": len(df), "recommendations": _df_to_records(df)}
    finally:
        con.close()


@app.get("/models/primary")
def models_primary() -> dict[str, Any]:
    if not DEFAULT_COMPARE_JSON.exists():
        raise HTTPException(
            status_code=404,
            detail="Model comparison JSON not found. Run `python -m src.modeling.predictive_mlp` first.",
        )
    data = json.loads(DEFAULT_COMPARE_JSON.read_text(encoding="utf-8"))
    return {
        "active_model": "pytorch_tactical_mlp",
        "baseline_model": "lightgbm",
        "source_table": data.get("source_table"),
        "target_column": data.get("target_column"),
        "n_rows": data.get("n_rows"),
        "n_unique_players": data.get("n_unique_players"),
        "n_splits": data.get("n_splits"),
        "features": data.get("features", []),
        "metrics": data.get("models", {}).get("pytorch_mlp", {}),
        "error_audit": data.get("error_audit", {}).get("pytorch_mlp_top5_worst", []),
    }


@app.get("/models/compare")
def models_compare() -> dict[str, Any]:
    if not DEFAULT_COMPARE_JSON.exists():
        raise HTTPException(
            status_code=404,
            detail="Model comparison JSON not found. Run `python -m src.modeling.predictive_mlp` first.",
        )
    return json.loads(DEFAULT_COMPARE_JSON.read_text(encoding="utf-8"))


@app.get("/open-data/competitions")
def open_data_competitions(limit: int = 50) -> dict[str, Any]:
    limit = max(1, min(limit, 500))
    if DEFAULT_DB_PATH.exists():
        con = _connect_readonly()
        try:
            tables = {t[0] for t in con.execute("SHOW TABLES").fetchall()}
            if "bronze_open_competitions" in tables:
                df = con.execute(
                    "SELECT * FROM bronze_open_competitions LIMIT ?", [limit]
                ).df()
                if len(df) > 0:
                    return {
                        "source": "duckdb",
                        "count": len(df),
                        "competitions": _df_to_records(df),
                    }
        finally:
            con.close()

    comps = fetch_statsbomb_competitions()
    if DEFAULT_DB_PATH.exists() and comps:
        save_open_competitions_to_duckdb(comps, DEFAULT_DB_PATH)
    return {
        "source": "statsbomb_open_data",
        "count": len(comps[:limit]),
        "competitions": [c.model_dump() for c in comps[:limit]],
    }


@app.post("/refresh/fpl")
def refresh_fpl() -> dict[str, Any]:
    players = fetch_fpl_live_players()
    count = save_fpl_live_to_duckdb(players, DEFAULT_DB_PATH)
    spurs_count = sum(
        1
        for p in players
        if "spurs" in p.team_name.lower() or "tottenham" in p.team_name.lower()
    )
    return {"status": "ok", "count": count, "spurs_count": spurs_count}


@app.get("/live/players")
def live_players(
    team: str | None = None,
    min_minutes: int = 0,
    search: str | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    con = _connect_readonly()
    try:
        tables = {t[0] for t in con.execute("SHOW TABLES").fetchall()}
        if "live_fpl_2627_players" not in tables:
            raise HTTPException(
                status_code=404,
                detail="live_fpl_2627_players not found. Run POST /refresh/fpl first.",
            )
        clauses = ["minutes >= ?"]
        params: list[Any] = [max(0, min_minutes)]
        if team:
            clauses.append("LOWER(team_name) LIKE ?")
            params.append(f"%{team.strip().lower()}%")
        if search:
            clauses.append("LOWER(player_name) LIKE ?")
            params.append(f"%{search.strip().lower()}%")
        where_sql = " AND ".join(clauses)
        params.append(max(1, min(limit, 500)))
        df = con.execute(
            f"""
            SELECT *
            FROM live_fpl_2627_players
            WHERE {where_sql}
            ORDER BY bps_per_90 DESC, minutes DESC
            LIMIT ?
            """,
            params,
        ).df()
        return {"count": len(df), "players": _df_to_records(df)}
    finally:
        con.close()


@app.get("/live/europe/scorers")
def live_europe_scorers(
    competition: str | None = None,
    team: str | None = None,
    search: str | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    con = _connect_readonly()
    try:
        tables = {t[0] for t in con.execute("SHOW TABLES").fetchall()}
        if "live_europe_scorers" not in tables:
            raise HTTPException(
                status_code=404,
                detail="live_europe_scorers not found. Run `python -m src.ingestion.open_football_api` with FOOTBALL_DATA_API_KEY set.",
            )
        clauses: list[str] = ["1=1"]
        params: list[Any] = []
        if competition:
            clauses.append("UPPER(competition_code) = ?")
            params.append(competition.strip().upper())
        if team:
            clauses.append("LOWER(team_name) LIKE ?")
            params.append(f"%{team.strip().lower()}%")
        if search:
            clauses.append("LOWER(player_name) LIKE ?")
            params.append(f"%{search.strip().lower()}%")
        where_sql = " AND ".join(clauses)
        params.append(max(1, min(limit, 500)))
        df = con.execute(
            f"""
            SELECT *
            FROM live_europe_scorers
            WHERE {where_sql}
            ORDER BY goals DESC NULLS LAST, assists DESC NULLS LAST
            LIMIT ?
            """,
            params,
        ).df()
        return {"count": len(df), "scorers": _df_to_records(df)}
    finally:
        con.close()


@app.post("/refresh/clubelo")
def refresh_clubelo_endpoint() -> dict[str, Any]:
    clubs, strengths = refresh_clubelo(db_path=DEFAULT_DB_PATH)
    snapshot_date = clubs[0].snapshot_date if clubs else None
    return {
        "status": "ok",
        "snapshot_date": snapshot_date,
        "clubs_count": len(clubs),
        "leagues_count": len(strengths),
        "league_strength": [s.model_dump() for s in strengths],
    }


@app.get("/live/league-strength")
def live_league_strength() -> dict[str, Any]:
    con = _connect_readonly()
    try:
        tables = {t[0] for t in con.execute("SHOW TABLES").fetchall()}
        if "live_league_strength" not in tables:
            raise HTTPException(
                status_code=404,
                detail="live_league_strength not found. Run POST /refresh/clubelo first.",
            )
        df = con.execute(
            """
            SELECT *
            FROM live_league_strength
            ORDER BY strength_multiplier DESC NULLS LAST
            """
        ).df()
        return {"count": len(df), "leagues": _df_to_records(df)}
    finally:
        con.close()


@app.post("/refresh/all")
def refresh_all_endpoint() -> dict[str, Any]:
    return refresh_all_official_apis(db_path=DEFAULT_DB_PATH)
