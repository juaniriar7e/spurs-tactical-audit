"""Tests for Vuelta 1 expansion: TacticalMLP, Open Football API, and FastAPI."""

from __future__ import annotations

from pathlib import Path

import duckdb
import httpx
import pytest
import torch
from fastapi.testclient import TestClient

from src.api.app import app
from src.ingestion.fpl_live_api import FPLLivePlayer, fetch_fpl_live_players
from src.ingestion.open_football_api import (
    EUROPEAN_COMPETITIONS,
    EuropeanScorerRecord,
    OpenCompetition,
    fetch_football_data_scorers,
    fetch_football_data_standings,
    fetch_statsbomb_competitions,
    save_open_competitions_to_duckdb,
)
from src.modeling.predictive_mlp import TacticalMLP


def test_tactical_mlp_forward_and_single_batch_overfit() -> None:
    torch.manual_seed(42)
    model = TacticalMLP(in_features=8, hidden_dim=32, dropout=0.0)
    x = torch.randn(16, 8)
    y = torch.randn(16)

    out = model(x)
    assert out.shape == (16,)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    criterion = torch.nn.MSELoss()
    initial_loss = float(criterion(model(x), y).item())

    for _ in range(40):
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()

    final_loss = float(criterion(model(x), y).item())
    assert final_loss < initial_loss


def test_open_football_api_statsbomb_mocked(tmp_path: Path) -> None:
    sample_payload = [
        {
            "competition_id": 2,
            "season_id": 27,
            "country_name": "England",
            "competition_name": "Premier League",
            "competition_gender": "male",
            "season_name": "2015/2016",
        }
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=sample_payload)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        comps = fetch_statsbomb_competitions(client=client)

    assert len(comps) == 1
    assert isinstance(comps[0], OpenCompetition)
    assert comps[0].competition_name == "Premier League"

    db_path = tmp_path / "test.duckdb"
    n_saved = save_open_competitions_to_duckdb(comps, db_path)
    assert n_saved == 1

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        cnt = con.execute("SELECT COUNT(*) FROM bronze_open_competitions").fetchone()[0]
        assert cnt == 1
    finally:
        con.close()


def test_open_football_api_standings_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FOOTBALL_DATA_API_KEY", raising=False)
    assert fetch_football_data_standings("PL", api_key=None) == []


def test_open_football_api_standings_mocked() -> None:
    payload = {
        "standings": [
            {
                "type": "TOTAL",
                "table": [
                    {
                        "position": 1,
                        "team": {"name": "Tottenham Hotspur", "tla": "TOT"},
                        "playedGames": 10,
                        "won": 7,
                        "draw": 2,
                        "lost": 1,
                        "points": 23,
                        "goalsFor": 22,
                        "goalsAgainst": 9,
                        "goalDifference": 13,
                    }
                ],
            }
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("X-Auth-Token") == "demo-key"
        return httpx.Response(200, json=payload)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rows = fetch_football_data_standings("PL", api_key="demo-key", client=client)

    assert len(rows) == 1
    assert rows[0].team_name == "Tottenham Hotspur"
    assert rows[0].points == 23


def test_fastapi_endpoints() -> None:
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_squad = client.get("/squad/audit/de_zerbi")
    assert r_squad.status_code == 200
    assert "players" in r_squad.json()

    r_scout = client.get("/scouting/CB")
    assert r_scout.status_code == 200
    assert r_scout.json()["position"] == "CB"

    r_cmp = client.get("/models/compare")
    assert r_cmp.status_code == 200
    body = r_cmp.json()
    assert "lightgbm" in body["models"]
    assert "pytorch_mlp" in body["models"]

    r_open = client.get("/open-data/competitions?limit=5")
    assert r_open.status_code == 200
    assert "competitions" in r_open.json()


def test_fetch_fpl_live_players_mocked() -> None:
    payload = {
        "teams": [{"id": 18, "name": "Spurs"}, {"id": 4, "name": "Brentford"}],
        "elements": [
            {
                "id": 999,
                "first_name": "Luca",
                "second_name": "Williams-Barnett",
                "team": 18,
                "element_type": 3,
                "starts": 1,
                "minutes": 90,
                "goals_scored": 1,
                "assists": 1,
                "expected_goals": "0.5",
                "expected_assists": "0.4",
                "bps": 36,
            },
            {
                "id": 1000,
                "first_name": "Zero",
                "second_name": "Minutes",
                "team": 4,
                "element_type": 2,
                "starts": 0,
                "minutes": 0,
                "goals_scored": 0,
                "assists": 0,
                "expected_goals": "0.0",
                "expected_assists": "0.0",
                "bps": 0,
            },
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        all_players = fetch_fpl_live_players(client=client)
        spurs_only = fetch_fpl_live_players(team_filter="spurs", client=client)

    assert len(all_players) == 2
    assert len(spurs_only) == 1
    assert isinstance(spurs_only[0], FPLLivePlayer)
    assert spurs_only[0].pos_group == "MID"
    assert spurs_only[0].xgi_per_90 == 0.9
    assert spurs_only[0].bps_per_90 == 36.0
    zero_p = [p for p in all_players if p.fpl_element == 1000][0]
    assert zero_p.xgi_per_90 == 0.0
    assert zero_p.bps_per_90 == 0.0
    assert "PL" in EUROPEAN_COMPETITIONS and "CL" in EUROPEAN_COMPETITIONS


def test_fastapi_live_players_endpoint() -> None:
    client = TestClient(app)
    r = client.get("/live/players?min_minutes=0&limit=5")
    assert r.status_code == 200
    assert "players" in r.json()
    assert r.json()["count"] <= 5


def test_fastapi_models_primary_endpoint() -> None:
    client = TestClient(app)
    r = client.get("/models/primary")
    assert r.status_code == 200
    body = r.json()
    assert body["active_model"] == "pytorch_tactical_mlp"
    assert body["baseline_model"] == "lightgbm"
    assert "oof_r2" in body["metrics"]
    assert "oof_rmse" in body["metrics"]
    assert "oof_spearman" in body["metrics"]
    assert isinstance(body["error_audit"], list)
    assert len(body["error_audit"]) == 5


def test_fetch_football_data_scorers_mocked() -> None:
    payload = {
        "scorers": [
            {
                "player": {"id": 123, "name": "Viktor Gyokeres"},
                "team": {"name": "Sporting CP"},
                "playedMatches": 20,
                "goals": 22,
                "assists": 4,
                "penalties": 5,
            }
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("X-Auth-Token") == "demo-key"
        return httpx.Response(200, json=payload)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rows = fetch_football_data_scorers("PPL", limit=50, api_key="demo-key", client=client)

    assert len(rows) == 1
    assert isinstance(rows[0], EuropeanScorerRecord)
    assert rows[0].competition_code == "PPL"
    assert rows[0].player_name == "Viktor Gyokeres"
    assert rows[0].goals == 22


def test_fastapi_live_europe_scorers_endpoint() -> None:
    client = TestClient(app)
    r = client.get("/live/europe/scorers?competition=PPL")
    assert r.status_code in (200, 404)
