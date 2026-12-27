"""Live ClubElo API connector and European league strength multiplier calculator.

Fetches daily club Elo ratings from `http://api.clubelo.com/{YYYY-MM-DD}`
(free, no API key required), parses the CSV into Pydantic v2 models, computes
league strength multipliers anchored to the English Premier League (ENG-1 = 1.0000),
and persists `live_clubelo_clubs` and `live_league_strength` to DuckDB.
"""

from __future__ import annotations

import csv
import io
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import duckdb
import httpx
import pandas as pd
from pydantic import BaseModel, ConfigDict

CLUBELO_BASE_URL = "http://api.clubelo.com"
DEFAULT_DB_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "gold" / "tactical_audit.duckdb"
)

TARGET_LEAGUES: dict[str, str] = {
    "ENG-1": "ENG-Premier League",
    "ENG-2": "ENG-Championship",
    "ESP-1": "ESP-La Liga",
    "GER-1": "GER-Bundesliga",
    "ITA-1": "ITA-Serie A",
    "FRA-1": "FRA-Ligue 1",
    "POR-1": "POR-Primeira Liga",
    "NED-1": "NED-Eredivisie",
    "BEL-1": "BEL-Pro League",
    "SCO-1": "SCO-Premiership",
}


class ClubEloRecord(BaseModel):
    """Normalized ClubElo rating row for a single club."""

    model_config = ConfigDict(extra="ignore")

    rank: int | None = None
    club: str
    country: str
    level: int
    elo: float
    date_from: str = ""
    date_to: str = ""
    league_code: str
    snapshot_date: str
    fetched_at: str


class LeagueStrengthRecord(BaseModel):
    """Aggregated league strength multiplier anchored to ENG-1 (1.0000)."""

    model_config = ConfigDict(extra="ignore")

    league_code: str
    league_name: str
    country: str
    level: int
    club_count: int
    avg_elo: float
    top_elo: float
    strength_multiplier: float
    snapshot_date: str
    fetched_at: str


def parse_clubelo_csv(
    csv_text: str,
    snapshot_date: str,
    fetched_at: str | None = None,
) -> list[ClubEloRecord]:
    """Parse ClubElo CSV text (`Rank,Club,Country,Level,Elo,From,To`) into records."""
    ts = fetched_at or datetime.now(timezone.utc).isoformat()
    records: list[ClubEloRecord] = []
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    for row in reader:
        club = str(row.get("Club", "")).strip()
        country = str(row.get("Country", "")).strip().upper()
        if not club or not country:
            continue
        raw_rank = str(row.get("Rank", "")).strip()
        rank = int(raw_rank) if raw_rank.isdigit() else None
        try:
            level = int(str(row.get("Level", "0")).strip())
            elo = float(str(row.get("Elo", "0")).strip())
        except ValueError:
            continue
        records.append(
            ClubEloRecord(
                rank=rank,
                club=club,
                country=country,
                level=level,
                elo=round(elo, 2),
                date_from=str(row.get("From", "")).strip(),
                date_to=str(row.get("To", "")).strip(),
                league_code=f"{country}-{level}",
                snapshot_date=snapshot_date,
                fetched_at=ts,
            )
        )
    return records


def compute_league_strength(
    clubs: list[ClubEloRecord],
    target_leagues: dict[str, str] = TARGET_LEAGUES,
) -> list[LeagueStrengthRecord]:
    """Compute average Elo and strength multiplier (ENG-1 = 1.0000) for target leagues."""
    grouped: dict[str, list[ClubEloRecord]] = {}
    for c in clubs:
        if c.league_code in target_leagues:
            grouped.setdefault(c.league_code, []).append(c)

    if not grouped:
        return []

    if "ENG-1" in grouped and grouped["ENG-1"]:
        eng1_avg = sum(c.elo for c in grouped["ENG-1"]) / len(grouped["ENG-1"])
    else:
        eng1_avg = max(
            sum(c.elo for c in rows) / len(rows) for rows in grouped.values() if rows
        )

    strength_rows: list[LeagueStrengthRecord] = []
    for league_code, league_name in target_leagues.items():
        rows = grouped.get(league_code)
        if not rows:
            continue
        avg_elo = sum(c.elo for c in rows) / len(rows)
        top_elo = max(c.elo for c in rows)
        multiplier = round(avg_elo / eng1_avg, 4) if eng1_avg > 0 else 0.0
        strength_rows.append(
            LeagueStrengthRecord(
                league_code=league_code,
                league_name=league_name,
                country=rows[0].country,
                level=rows[0].level,
                club_count=len(rows),
                avg_elo=round(avg_elo, 2),
                top_elo=round(top_elo, 2),
                strength_multiplier=multiplier,
                snapshot_date=rows[0].snapshot_date,
                fetched_at=rows[0].fetched_at,
            )
        )

    strength_rows.sort(key=lambda r: r.strength_multiplier, reverse=True)
    return strength_rows


def fetch_clubelo_snapshot(
    snapshot_date: str | None = None,
    fallback_date: str | None = "2026-12-26",
    timeout: float = 15.0,
    client: httpx.Client | None = None,
    base_url: str = CLUBELO_BASE_URL,
) -> list[ClubEloRecord]:
    """Fetch ClubElo CSV for `snapshot_date` (defaults to today), falling back if needed."""
    primary_date = snapshot_date or date.today().isoformat()
    dates_to_try = [primary_date]
    if fallback_date and fallback_date != primary_date:
        dates_to_try.append(fallback_date)
    else:
        yesterday = (date.fromisoformat(primary_date) - timedelta(days=1)).isoformat()
        dates_to_try.append(yesterday)

    headers = {"User-Agent": "spurs-tactical-audit/1.0"}
    last_error: Exception | None = None

    def _get_text(d: str) -> str:
        url = f"{base_url.rstrip('/')}/{d}"
        if client is not None:
            resp = client.get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            return resp.text
        with httpx.Client(timeout=timeout, follow_redirects=True) as http:
            resp = http.get(url, headers=headers)
            resp.raise_for_status()
            return resp.text

    for d in dates_to_try:
        try:
            csv_text = _get_text(d)
            records = parse_clubelo_csv(csv_text, snapshot_date=d)
            if records:
                return records
        except Exception as exc:  # pragma: no cover - fallback path
            last_error = exc
            continue

    if last_error is not None:
        raise last_error
    return []


def save_clubelo_to_duckdb(
    clubs: list[ClubEloRecord],
    strengths: list[LeagueStrengthRecord],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> tuple[int, int]:
    """Persist `live_clubelo_clubs` and `live_league_strength` to DuckDB."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clubs_df = pd.DataFrame([c.model_dump() for c in clubs])
    strength_df = pd.DataFrame([s.model_dump() for s in strengths])

    con = duckdb.connect(str(path))
    try:
        con.register("_tmp_clubelo_clubs", clubs_df)
        con.execute(
            "CREATE OR REPLACE TABLE live_clubelo_clubs AS SELECT * FROM _tmp_clubelo_clubs"
        )
        con.unregister("_tmp_clubelo_clubs")

        con.register("_tmp_league_strength", strength_df)
        con.execute(
            "CREATE OR REPLACE TABLE live_league_strength AS SELECT * FROM _tmp_league_strength"
        )
        con.unregister("_tmp_league_strength")
    finally:
        con.close()
    return len(clubs_df), len(strength_df)


def refresh_clubelo(
    snapshot_date: str | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
    client: httpx.Client | None = None,
) -> tuple[list[ClubEloRecord], list[LeagueStrengthRecord]]:
    """Fetch live ClubElo data, compute multipliers, and persist to DuckDB."""
    clubs = fetch_clubelo_snapshot(snapshot_date=snapshot_date, client=client)
    strengths = compute_league_strength(clubs)
    if clubs and strengths:
        save_clubelo_to_duckdb(clubs, strengths, db_path=db_path)
    return clubs, strengths


def main() -> None:
    clubs, strengths = refresh_clubelo()
    snap = clubs[0].snapshot_date if clubs else "unknown"
    print(
        f"Saved {len(clubs)} clubs and {len(strengths)} league strength rows "
        f"(snapshot {snap}) to {DEFAULT_DB_PATH}"
    )
    for row in strengths:
        print(
            f"  {row.league_code:<6} ({row.league_name:<20}) "
            f"clubs={row.club_count:>2} avg_elo={row.avg_elo:>7.2f} "
            f"top_elo={row.top_elo:>7.2f} mult={row.strength_multiplier:.4f}"
        )


if __name__ == "__main__":
    main()
