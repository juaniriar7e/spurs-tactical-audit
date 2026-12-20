"""Offline tests for the vaastav FPL match-log importer (no network: fetch is injected)."""

from __future__ import annotations

import polars as pl

from src.config_loader import ProjectConfig
from src.ingestion.fpl_importer import FPL_MATCH_SCHEMA, ingest_fpl_match_logs

# 2022-23 style header: no tackles/recoveries/defensive_contribution columns
_GW_OLD = (
    "name,position,team,xP,assists,bonus,bps,clean_sheets,creativity,element,expected_assists,"
    "expected_goal_involvements,expected_goals,expected_goals_conceded,fixture,goals_conceded,goals_scored,"
    "ict_index,influence,kickoff_time,minutes,opponent_team,own_goals,red_cards,round,saves,selected,starts,"
    "team_a_score,team_h_score,threat,total_points,value,was_home,yellow_cards,GW\n"
    "Ivan Toney,FWD,Brentford,4.1,0,3,35,0,20.1,101,0.10,0.80,0.70,1.20,1,2,1,9.9,40.0,2022-08-07T14:00:00Z,90,2,0,0,1,0,1000,1,2,2,45.0,8,70,False,0,1\n"
    "Son Heung-min,MID,Spurs,5.0,1,1,25,1,30.0,202,0.40,0.90,0.50,0.80,3,0,0,8.0,25.0,2022-08-06T14:00:00Z,85,3,0,0,1,0,9000,1,1,4,30.0,6,120,True,0,1\n"
    # Double gameweek: same player, same GW, different fixtures -> both kept
    "Son Heung-min,MID,Spurs,5.0,0,0,10,0,10.0,202,0.10,0.20,0.10,1.50,9,2,0,3.0,10.0,2022-08-09T19:00:00Z,0,4,0,0,1,0,9000,0,2,1,5.0,1,120,False,0,1\n"
    # Duplicated row for the same (player, fixture) -> dropped
    "Son Heung-min,MID,Spurs,5.0,1,1,25,1,30.0,202,0.40,0.90,0.50,0.80,3,0,0,8.0,25.0,2022-08-06T14:00:00Z,85,3,0,0,1,0,9000,1,1,4,30.0,6,120,True,0,1\n"
    "Erling Haaland,FWD,Man City,6.0,0,3,40,0,5.0,303,0.00,1.10,1.10,0.30,5,0,2,12.0,60.0,2022-08-07T16:30:00Z,90,5,0,0,1,0,9999,1,0,2,70.0,13,115,False,0,1\n"
)
_GW_NEW = (
    "name,position,team,assists,bonus,bps,creativity,element,expected_assists,expected_goal_involvements,"
    "expected_goals,expected_goals_conceded,fixture,goals_scored,ict_index,influence,kickoff_time,minutes,"
    "opponent_team,red_cards,starts,team_a_score,team_h_score,threat,total_points,was_home,yellow_cards,"
    "clearances_blocks_interceptions,defensive_contribution,recoveries,tackles,GW\n"
    "Lucas Bergvall,MID,Spurs,0,0,22,15.0,404,0.05,0.15,0.10,1.10,7,0,4.0,20.0,2026-08-22T16:30:00Z,78,4,0,1,0,3,5.0,2,False,1,3,11,6,2,1\n"
)
_TEAMS = "code,id,name,short_name\n94,1,Brentford,BRE\n6,2,Arsenal,ARS\n7,3,Chelsea,CHE\n8,4,Everton,EVE\n9,5,Fulham,FUL\n"


def _cfg_with_seasons(cfg: ProjectConfig, seasons: list[str], live: list[str]) -> ProjectConfig:
    leagues = {**cfg.leagues, "fpl_match_logs": {**cfg.leagues["fpl_match_logs"], "seasons": seasons, "live_seasons": live}}
    return ProjectConfig(root_dir=cfg.root_dir, leagues=leagues, weights=cfg.weights)


def test_fpl_importer_filters_dedups_and_maps(isolated_cfg: ProjectConfig) -> None:
    cfg = _cfg_with_seasons(isolated_cfg, ["2022-23", "2026-27"], live=["2026-27"])
    calls: list[tuple[str, bool]] = []

    def fake_fetch(url: str, force: bool) -> str:
        calls.append((url, force))
        if url.endswith("teams.csv"):
            return _TEAMS
        return _GW_OLD if "/2022-23/" in url else _GW_NEW

    out_path, df = ingest_fpl_match_logs(cfg, fetch=fake_fetch)

    assert out_path == cfg.bronze_dir / "match_logs" / "fpl_match_logs.parquet"
    assert out_path.exists()
    assert df.schema == pl.Schema(FPL_MATCH_SCHEMA)
    assert set(df["team"]) == {"Tottenham Hotspur", "Brentford"}           # Man City filtered out
    assert df.height == 4                                                   # 1 Toney + 2 Son (DGW) + 1 Bergvall
    assert df.select(["fpl_element", "fixture"]).is_duplicated().sum() == 0

    son = df.filter(pl.col("fixture") == 3).to_dicts()[0]
    assert son["season"] == "2022-2023" and son["match_date"] == "2022-08-06"
    assert son["venue"] == "Home" and son["opponent"] == "Chelsea"
    assert son["team_goals"] == 4.0 and son["opp_goals"] == 1.0
    assert son["tackles"] is None and son["recoveries"] is None            # not published in 22/23

    son_dgw = df.filter(pl.col("fixture") == 9).to_dicts()[0]
    assert son_dgw["minutes"] == 0.0                                        # 0' rows kept for availability
    assert son_dgw["team_goals"] == 2.0 and son_dgw["opp_goals"] == 1.0     # away: team_a_score is ours

    berg = df.filter(pl.col("player_name") == "Lucas Bergvall").to_dicts()[0]
    assert berg["season"] == "2026-2027" and berg["tackles"] == 2.0 and berg["recoveries"] == 6.0
    assert berg["expected_goal_involvements"] == 0.15 and berg["bps"] == 22.0

    # Live season is always force-refreshed, completed seasons use the cache
    assert all(force for url, force in calls if "/2026-27/" in url)
    assert not any(force for url, force in calls if "/2022-23/" in url)


def test_unpublished_xg_gameweeks_become_null(isolated_cfg: ProjectConfig) -> None:
    """2022-23 GW1-15 had xG=0.0 for every player (feature launched at GW16) -> must be NULL, not 0."""
    hdr = "name,position,team,element,fixture,kickoff_time,minutes,was_home,expected_goals,expected_assists,GW\n"
    gw_csv = hdr + (
        "Son Heung-min,MID,Spurs,202,1,2022-08-06T14:00:00Z,90,True,0.00,0.00,1\n"
        "Erling Haaland,FWD,Man City,303,2,2022-08-07T14:00:00Z,90,False,0.00,0.00,1\n"
        "Son Heung-min,MID,Spurs,202,150,2022-12-26T14:00:00Z,90,True,0.00,0.10,16\n"
        "Erling Haaland,FWD,Man City,303,151,2022-12-28T14:00:00Z,90,False,1.20,0.00,16\n"
    )
    cfg = _cfg_with_seasons(isolated_cfg, ["2022-23"], live=[])
    _, df = ingest_fpl_match_logs(cfg, fetch=lambda url, force: _TEAMS if url.endswith("teams.csv") else gw_csv)
    gw1 = df.filter(pl.col("gw") == 1).to_dicts()[0]
    gw16 = df.filter(pl.col("gw") == 16).to_dicts()[0]
    assert gw1["expected_goals"] is None and gw1["expected_assists"] is None
    assert gw16["expected_goals"] == 0.0 and gw16["expected_assists"] == 0.10  # real zero kept when GW is published
