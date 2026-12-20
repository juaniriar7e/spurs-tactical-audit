"""End-to-end verification tests for Tottenham Tactical Fit & Squad Audit pipeline."""

from __future__ import annotations

import duckdb

from src.config_loader import ProjectConfig
from src.ingestion.fpl_importer import ingest_fpl_match_logs
from src.ingestion.synthetic_seed import generate_synthetic_bronze
from src.modeling.clustering import run_tactical_clustering
from src.modeling.fit_audit import run_squad_audit
from src.modeling.predictive_lgbm import run_frank_lgbm_autopsy
from src.modeling.recommender import run_scouting_recommender
from src.modeling.shrinkage import compute_empirical_bayes_shrinkage
from src.pipeline.orchestrator import build_medallion_pipeline


def test_full_end_to_end_pipeline(isolated_cfg: ProjectConfig) -> None:
    cfg = isolated_cfg

    # 1. Bronze ingestion (synthetic deterministic seed)
    bronze_stats = generate_synthetic_bronze(cfg)
    assert bronze_stats["fbref_match_logs"][1] >= 2500
    assert bronze_stats["fbref_season_totals"][1] >= 1200

    # 1b. FPL match logs (offline fixture) for the Validation & Evolution contract
    from tests.test_fpl_importer import _GW_NEW, _GW_OLD, _TEAMS

    fpl_cfg = {**cfg.leagues["fpl_match_logs"], "seasons": ["2022-23", "2026-27"], "live_seasons": []}
    cfg.leagues["fpl_match_logs"] = fpl_cfg
    ingest_fpl_match_logs(
        cfg, fetch=lambda url, force: _TEAMS if url.endswith("teams.csv") else (_GW_OLD if "/2022-23/" in url else _GW_NEW)
    )

    # 2. SQL-first DuckDB Medallion pipeline
    med = build_medallion_pipeline(cfg)
    assert med["table_counts"]["silver_fpl_match_logs"] == 4
    assert med["table_counts"]["gold_fpl_match_rolling"] == 3  # Son's 0' DGW row is below min minutes
    assert med["table_counts"]["gold_fpl_team_season"] == 3
    assert med["understat_season_match_rate"] >= 0.99
    assert med["understat_match_match_rate"] >= 0.99
    assert med["table_counts"]["gold_dealbreakers"] > 0
    assert med["table_counts"]["gold_match_rolling"] > 2000

    # Verify SQL threshold enforcement directly in DuckDB
    con = duckdb.connect(str(cfg.duckdb_path), read_only=True)
    try:
        min_season = con.execute("SELECT MIN(minutes) FROM gold_season_eligible").fetchone()[0]
        min_match = con.execute("SELECT MIN(minutes) FROM gold_match_eligible").fetchone()[0]
        assert min_season >= cfg.thresholds["min_minutes_season"]
        assert min_match >= cfg.thresholds["min_minutes_match_log"]
    finally:
        con.close()

    # 3. Empirical Bayes shrinkage
    eb_df = compute_empirical_bayes_shrinkage(cfg)
    assert not eb_df.empty
    assert (eb_df["reliability_weight"] > 0.0).all()
    assert (eb_df["reliability_weight"] < 1.0).all()
    assert eb_df["small_sample_flag"].any()

    # 4. PCA/GMM clustering
    cl = run_tactical_clustering(cfg)
    assert cl["best_k"] >= cfg.leagues["analytics"]["clustering"]["gmm_k_min"]

    # 5. Squad Audit 2D + Case Studies (Bergvall, Tel vs Son, van de Ven)
    audit = run_squad_audit(cfg)
    assert audit["spurs_25_26_audit"]["fit_delta_de_zerbi_minus_frank"] > 0.15

    cases = audit["key_case_studies"]
    assert cases["Lucas Bergvall"]["talent_percentile"] >= 0.75
    assert cases["Lucas Bergvall"]["roberto_de_zerbi"]["verdict"] == "KEEP_CORE"
    assert cases["Lucas Bergvall"]["thomas_frank"]["fit_percentile"] < 0.35
    assert cases["Mathys Tel"]["talent_percentile"] > cases["Son Heung-min"]["talent_percentile"]

    # 6. LightGBM GroupKFold(player_id) trained on Brentford + Ex-ante Spurs validation
    lgbm_res = run_frank_lgbm_autopsy(cfg)
    assert lgbm_res.cv_metrics["oof_r2"] > 0.45
    assert lgbm_res.spurs_validation["ex_ante_vs_actual_spearman"] > 0.65
    assert (
        lgbm_res.spurs_validation["spurs_ex_ante_predicted_frank_perf"]
        < lgbm_res.spurs_validation["spurs_24_25_baseline_mean_perf"]
    )

    # 7. Big-5 Scouting Engine (Quality Floor Top 25% + Zero Vetoes + No Spurs)
    recs = run_scouting_recommender(cfg)
    assert len(recs) == 5 * 2 * cfg.leagues["analytics"]["recommender"]["top_k_per_position"]
    assert (recs["talent_percentile"] >= cfg.thresholds["quality_floor_percentile"]).all()
    assert (~recs["is_vetoed"]).all()
    assert not (recs["team"] == "Tottenham Hotspur").any()
