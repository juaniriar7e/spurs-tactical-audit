"""CLI entry point for the Tottenham Tactical Fit & Squad Audit (2024-2026) pipeline."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from src.config_loader import load_config
from src.ingestion.fbref_scraper import FBrefScraper
from src.ingestion.fpl_importer import ingest_fpl_match_logs, parse_fpl_season
from src.ingestion.local_importer import ingest_local_exports
from src.ingestion.synthetic_seed import generate_synthetic_bronze
from src.ingestion.understat_scraper import UnderstatScraper
from src.modeling.clustering import run_tactical_clustering
from src.modeling.fit_audit import run_squad_audit
from src.modeling.predictive_lgbm import run_frank_lgbm_autopsy
from src.modeling.predictive_mlp import run_lgbm_vs_mlp_comparison
from src.modeling.recommender import run_scouting_recommender
from src.modeling.shrinkage import compute_empirical_bayes_shrinkage
from src.pipeline.orchestrator import build_medallion_pipeline
from src.reporting.quadrant_2d import plot_squad_audit_quadrants
from src.reporting.radar_profiles import plot_tactical_radars
from src.reporting.rolling_curves import plot_rolling_adaptation_and_shrinkage
from src.reporting.shap_waterfalls import plot_lgbm_shap_autopsy
from src.reporting.summary_report import generate_executive_summary

app = typer.Typer(
    name="spurs-audit",
    help="Tottenham Hotspur Tactical Fit & Squad Audit (2024-2026) Pipeline CLI",
)
console = Console()


@app.command()
def ingest(
    mode: str = typer.Option(
        "synthetic",
        help="Ingestion mode: 'synthetic' (benchmark), 'local' (Kaggle + raw_exports CSVs), 'understat' (Understat auto-only), 'hybrid' (local FBref CSVs + automatic Understat), or 'live'.",
    ),
    kaggle_dir: Optional[Path] = typer.Option(
        None,
        help="Custom folder for compiled Kaggle Big-5 CSVs (default: data/bronze/kaggle/).",
    ),
    export_dir: Optional[Path] = typer.Option(
        None,
        help="Custom folder for manual FBref CSV exports (default: data/bronze/raw_exports/).",
    ),
    refresh_understat: bool = typer.Option(
        False,
        help="When using --mode hybrid, re-run Understat extraction even if Parquet files already exist.",
    ),
) -> None:
    """Populate the Bronze data layer (data/bronze/match_logs & season_totals)."""
    cfg = load_config()
    if mode == "synthetic":
        console.print("[bold cyan]Generating deterministic Bronze Parquet dataset (FBref + Understat schemas)...[/bold cyan]")
        stats = generate_synthetic_bronze(cfg)
        tbl = Table(title="Bronze Layer Generated")
        tbl.add_column("Dataset")
        tbl.add_column("Path")
        tbl.add_column("Rows", justify="right")
        for name, (path, nrows) in stats.items():
            tbl.add_row(name, str(path), str(nrows))
        console.print(tbl)
    elif mode in {"local", "hybrid"}:
        if mode == "hybrid":
            us_st_p = cfg.bronze_dir / "season_totals" / "understat_season_totals.parquet"
            us_ml_p = cfg.bronze_dir / "match_logs" / "understat_match_logs.parquet"
            if refresh_understat or not (us_st_p.exists() and us_ml_p.exists()):
                console.print("[bold cyan]Running automatic Understat extraction...[/bold cyan]")
                us = UnderstatScraper(cfg)
                try:
                    us_s, us_m = us.run_live_ingestion()
                    console.print(f"[green]Understat saved:[/green] {us_s}, {us_m}")
                finally:
                    us.close()
        console.print("[bold cyan]Importing Kaggle + FBref raw CSV exports into Bronze Parquet layer...[/bold cyan]")
        stats = ingest_local_exports(
            cfg,
            kaggle_dir=kaggle_dir,
            export_dir=export_dir,
            preserve_existing_understat=True,
        )
        tbl = Table(title=f"Bronze Layer Imported ({mode.upper()})")
        tbl.add_column("Dataset")
        tbl.add_column("Path")
        tbl.add_column("Rows", justify="right")
        for name, (path, nrows) in stats.items():
            tbl.add_row(name, str(path), str(nrows))
        console.print(tbl)
    elif mode == "understat":
        console.print("[bold cyan]Running automatic Understat-only extraction...[/bold cyan]")
        us = UnderstatScraper(cfg)
        try:
            us_s, us_m = us.run_live_ingestion()
            console.print(f"[green]Understat saved:[/green] {us_s}, {us_m}")
        finally:
            us.close()
    elif mode == "live":
        console.print("[bold yellow]Running live FBref & Understat scrapers (4-6s rate limit + local cache)...[/bold yellow]")
        fb = FBrefScraper(cfg)
        us = UnderstatScraper(cfg)
        try:
            fb_s, fb_m = fb.run_live_ingestion()
            us_s, us_m = us.run_live_ingestion()
            console.print(f"[green]FBref saved:[/green] {fb_s}, {fb_m}")
            console.print(f"[green]Understat saved:[/green] {us_s}, {us_m}")
        finally:
            fb.close()
            us.close()
    else:
        raise typer.BadParameter("mode must be 'synthetic', 'local', 'hybrid', 'understat', or 'live'")


@app.command("ingest-fpl")
def ingest_fpl(
    refresh: bool = typer.Option(False, help="Ignore the local cache and re-download every FPL season."),
) -> None:
    """Download FPL match logs (vaastav) for Spurs + Brentford into data/bronze/match_logs/fpl_match_logs.parquet."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    out_path, df = ingest_fpl_match_logs(cfg, refresh=refresh)
    tbl = Table(title="FPL Match Logs (Bronze)")
    for col in ("season", "team", "rows", "players", "gw_max", "rows_min_30"):
        tbl.add_column(col)
    if df.height:
        import polars as pl

        summary = (
            df.group_by(["season", "team"])
            .agg(
                pl.len().alias("rows"),
                pl.col("fpl_element").n_unique().alias("players"),
                pl.col("gw").max().alias("gw_max"),
                (pl.col("minutes") >= cfg.thresholds["min_minutes_match_log"]).sum().alias("rows_min_30"),
            )
            .sort(["season", "team"])
        )
        for r in summary.iter_rows():
            tbl.add_row(*[str(v) for v in r])
    console.print(tbl)
    console.print(f"[green]Saved:[/green] {out_path}")


@app.command("update-dezerbi")
def update_dezerbi() -> None:
    """Incrementally update live De Zerbi season FPL match logs, refresh Gold FPL tables & EB shrinkage."""
    import duckdb
    import polars as pl

    from src.ingestion.base_scraper import RateLimitedScraper

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    evo_cfg = cfg.leagues["analytics"]["evolution_suite"]
    live_fpl_season = str(evo_cfg["dezerbi_live_season_fpl"])
    live_canonical_season = str(evo_cfg["dezerbi_live_season_canonical"])

    fpl_cfg = cfg.leagues["fpl_match_logs"]
    base_url = str(fpl_cfg["base_url"]).rstrip("/")
    team_map = dict(fpl_cfg["teams"])
    scraping = {**cfg.leagues["scraping"], **fpl_cfg.get("scraping", {})}

    console.print(
        f"[bold cyan]Downloading latest FPL data for live season {live_fpl_season} ({live_canonical_season})...[/bold cyan]"
    )
    scraper = RateLimitedScraper(scraping, cfg.bronze_dir / "_http_cache" / "fpl")
    try:
        merged_url = f"{base_url}/{live_fpl_season}/gws/merged_gw.csv"
        teams_url = f"{base_url}/{live_fpl_season}/teams.csv"
        scraper._cache_path(merged_url, ".csv").unlink(missing_ok=True)
        scraper._cache_path(teams_url, ".csv").unlink(missing_ok=True)

        merged_csv = scraper.fetch_text(merged_url, cache_suffix=".csv")
        try:
            teams_csv = scraper.fetch_text(teams_url, cache_suffix=".csv")
        except Exception as exc:
            logging.warning("FPL teams.csv unavailable for %s: %s", live_fpl_season, exc)
            teams_csv = None
    finally:
        scraper.close()

    live_df = parse_fpl_season(merged_csv, teams_csv, live_fpl_season, team_map)
    parquet_path = cfg.bronze_dir / "match_logs" / "fpl_match_logs.parquet"
    parquet_path.parent.mkdir(parents=True, exist_ok=True)

    if parquet_path.exists():
        hist_df = pl.read_parquet(parquet_path).filter(pl.col("season") != live_canonical_season)
        combined_df = pl.concat([hist_df, live_df], how="vertical")
    else:
        combined_df = live_df
    combined_df.write_parquet(parquet_path)

    console.print(
        f"[green]Updated Bronze Parquet:[/green] replaced {live_canonical_season} rows "
        f"({live_df.height} new rows; {combined_df.height} total rows)."
    )

    # Refresh bronze_fpl_match_logs view and run ONLY sql/gold_fpl_evolution.sql
    con = duckdb.connect(str(cfg.duckdb_path))
    try:
        con.execute(
            f"CREATE OR REPLACE VIEW bronze_fpl_match_logs AS SELECT * FROM read_parquet('{parquet_path.as_posix()}')"
        )
        sql_text = (cfg.sql_dir / "gold_fpl_evolution.sql").read_text(encoding="utf-8")
        con.execute(sql_text)
        gw_row = con.execute(
            "SELECT MAX(gw) FROM silver_fpl_match_logs WHERE team = ? AND season = ?",
            ["Tottenham Hotspur", live_canonical_season],
        ).fetchone()
        latest_gw = int(gw_row[0]) if gw_row and gw_row[0] is not None else 0
        team_row = con.execute(
            """
            SELECT matches, points_per_match, xg_for_per_match, xa_for_per_match
            FROM gold_fpl_team_season
            WHERE team = ? AND season = ?
            """,
            ["Tottenham Hotspur", live_canonical_season],
        ).fetchone()
    finally:
        con.close()

    eb_df = compute_empirical_bayes_shrinkage(cfg, write_to_db=True)

    summary_tbl = Table(title=f"De Zerbi Live Snapshot ({live_canonical_season} — GW {latest_gw})")
    summary_tbl.add_column("Metric")
    summary_tbl.add_column("Value", justify="right")
    if team_row:
        matches, pts_pm, xg_pm, xa_pm = team_row
        summary_tbl.add_row("Matches (PJ)", str(int(matches)))
        summary_tbl.add_row("Points / Match", f"{pts_pm:.2f}")
        summary_tbl.add_row("xG / Match", f"{xg_pm:.2f}")
        summary_tbl.add_row("xA / Match", f"{xa_pm:.2f}")
    console.print(summary_tbl)

    if not eb_df.empty:
        top_tbl = Table(title=f"Top 5 Spurs Players by EB BPS/90 ({live_canonical_season})")
        top_tbl.add_column("Player")
        top_tbl.add_column("Pos")
        top_tbl.add_column("Min", justify="right")
        top_tbl.add_column("Raw BPS/90", justify="right")
        top_tbl.add_column("EB BPS/90", justify="right")
        for _, r in eb_df.head(5).iterrows():
            top_tbl.add_row(
                str(r["player_name"]),
                str(r["fpl_pos_group"]),
                f"{r['minutes']:.0f}",
                f"{r['bps_per_90']:.2f}",
                f"{r['eb_bps_per_90']:.2f}",
            )
        console.print(top_tbl)


@app.command("build-medallion")
def build_medallion() -> None:
    """Execute SQL-first Silver & Gold Medallion scripts in DuckDB."""
    cfg = load_config()
    console.print("[bold cyan]Running DuckDB SQL-first Medallion pipeline (silver_clean.sql -> gold_metrics.sql)...[/bold cyan]")
    diag = build_medallion_pipeline(cfg)
    tbl = Table(title="DuckDB Medallion Diagnostics")
    tbl.add_column("Table")
    tbl.add_column("Row Count", justify="right")
    for k, v in diag["table_counts"].items():
        tbl.add_row(k, str(v))
    console.print(tbl)
    console.print(
        f"Understat entity resolution rate — Season Totals: [bold green]{diag['understat_season_match_rate']*100:.1f}%[/bold green] | "
        f"Match Logs: [bold green]{diag['understat_match_match_rate']*100:.1f}%[/bold green]"
    )


@app.command("train-and-audit")
def train_and_audit() -> None:
    """Run Empirical Bayes shrinkage, PCA/GMM clustering, Squad Audit 2D, LightGBM+SHAP, and Big-5 k-NN Scouting."""
    cfg = load_config()
    console.print("[bold cyan]1/5 Running Empirical Bayes shrinkage (De Zerbi 26/27 small samples)...[/bold cyan]")
    eb_df = compute_empirical_bayes_shrinkage(cfg)
    console.print(f"   -> Shrunk {len(eb_df)} Spurs players ({int(eb_df['small_sample_flag'].sum())} flagged as small sample).")

    console.print("[bold cyan]2/5 Running PCA + GMM tactical clustering (Big-5)...[/bold cyan]")
    cl_info = run_tactical_clustering(cfg)
    console.print(f"   -> Selected k={cl_info['best_k']} clusters via BIC ({cl_info['embedding_method']}).")

    console.print("[bold cyan]3/5 Running 2D Squad Audit & SQL Dealbreaker Verdicts...[/bold cyan]")
    audit_info = run_squad_audit(cfg)
    sp25 = audit_info["spurs_25_26_audit"]
    console.print(
        f"   -> Spurs Mean Fit: Frank [red]{sp25['frank_mean_fit_pct']*100:.1f}th pct[/red] "
        f"(vetoes={sp25['frank_vetoed']}) vs. De Zerbi [green]{sp25['de_zerbi_mean_fit_pct']*100:.1f}th pct[/green] "
        f"(vetoes={sp25['de_zerbi_vetoed']})."
    )

    console.print("[bold cyan]4/5 Training PRIMARY PyTorch TacticalMLP (vs LightGBM baseline, GroupKFold by player_id)...[/bold cyan]")
    cmp_res = run_lgbm_vs_mlp_comparison(cfg)
    console.print(
        f"   -> [bold green]PRIMARY TacticalMLP[/bold green] OOF R²={cmp_res.mlp_metrics['oof_r2']:.4f}, "
        f"RMSE={cmp_res.mlp_metrics['oof_rmse']:.4f}, Spearman ρ={cmp_res.mlp_metrics['oof_spearman']:.4f} "
        f"| Baseline LightGBM R²={cmp_res.lgbm_metrics['oof_r2']:.4f}."
    )

    console.print("[bold cyan]5/5 Running Big-5 Quality-Floor + Weighted k-NN Scouting Recommender...[/bold cyan]")
    recs_df = run_scouting_recommender(cfg)
    console.print(f"   -> Generated {len(recs_df)} scouting recommendations across 5 positions × 2 managers.")


@app.command("train-mlp")
def train_mlp() -> None:
    """Train the PRIMARY PyTorch TacticalMLP model (and compare against LightGBM baseline)."""
    cfg = load_config()
    console.print("[bold cyan]Training PRIMARY PyTorch TacticalMLP vs LightGBM baseline (GroupKFold by player_id)...[/bold cyan]")
    res = run_lgbm_vs_mlp_comparison(cfg)
    tbl = Table(title=f"Predictive Model Comparison ({res.source_table} -> {res.target_column})")
    tbl.add_column("Model")
    tbl.add_column("Role")
    tbl.add_column("OOF R²", justify="right")
    tbl.add_column("OOF RMSE", justify="right")
    tbl.add_column("Spearman ρ", justify="right")
    tbl.add_row(
        "PyTorch TacticalMLP",
        "PRIMARY",
        f"{res.mlp_metrics['oof_r2']:.4f}",
        f"{res.mlp_metrics['oof_rmse']:.4f}",
        f"{res.mlp_metrics['oof_spearman']:.4f}",
    )
    tbl.add_row(
        "LightGBM",
        "Baseline",
        f"{res.lgbm_metrics['oof_r2']:.4f}",
        f"{res.lgbm_metrics['oof_rmse']:.4f}",
        f"{res.lgbm_metrics['oof_spearman']:.4f}",
    )
    console.print(tbl)


@app.command()
def report() -> None:
    """Generate all 4 publication figures and reports/audit_summary.md."""
    cfg = load_config()
    console.print("[bold cyan]Generating charts & executive summary report...[/bold cyan]")
    lgbm_res = run_frank_lgbm_autopsy(cfg)
    cl_info = run_tactical_clustering(cfg)

    figs = [
        plot_squad_audit_quadrants(cfg),
        plot_rolling_adaptation_and_shrinkage(cfg),
        plot_tactical_radars(cfg),
        plot_lgbm_shap_autopsy(lgbm_res, cfg),
    ]
    md_path = generate_executive_summary(
        cfg=cfg,
        lgbm_cv=lgbm_res.cv_metrics,
        lgbm_val=lgbm_res.spurs_validation,
        cluster_info=cl_info,
        figure_paths=figs,
    )
    for fp in figs:
        console.print(f"   [green]Saved chart:[/green] {fp}")
    console.print(f"   [bold green]Saved executive report:[/bold green] {md_path}")


@app.command("run-all")
def run_all(
    mode: str = typer.Option("synthetic", help="Ingestion mode: 'synthetic', 'local', 'hybrid', or 'live'"),
    kaggle_dir: Optional[Path] = typer.Option(None, help="Custom Kaggle CSV dir for --mode local/hybrid"),
    export_dir: Optional[Path] = typer.Option(None, help="Custom CSV export dir for --mode local/hybrid"),
    refresh_understat: bool = typer.Option(False, help="Force Understat re-download in --mode hybrid"),
) -> None:
    """Execute the complete end-to-end pipeline (Ingest -> Medallion SQL -> ML -> Reporting)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ingest(mode=mode, kaggle_dir=kaggle_dir, export_dir=export_dir, refresh_understat=refresh_understat)
    build_medallion()
    cfg = load_config()
    compute_empirical_bayes_shrinkage(cfg)
    cl_info = run_tactical_clustering(cfg)
    audit_info = run_squad_audit(cfg)
    lgbm_res = run_frank_lgbm_autopsy(cfg)
    recs_df = run_scouting_recommender(cfg)

    figs = [
        plot_squad_audit_quadrants(cfg),
        plot_rolling_adaptation_and_shrinkage(cfg),
        plot_tactical_radars(cfg),
        plot_lgbm_shap_autopsy(lgbm_res, cfg),
    ]
    md_path = generate_executive_summary(
        cfg=cfg,
        lgbm_cv=lgbm_res.cv_metrics,
        lgbm_val=lgbm_res.spurs_validation,
        cluster_info=cl_info,
        figure_paths=figs,
    )

    console.print("\n[bold green]=== END-TO-END PIPELINE COMPLETED SUCCESSFULLY ===[/bold green]")
    console.print(json.dumps(
        {
            "lgbm_cv": lgbm_res.cv_metrics,
            "spurs_validation": {k: v for k, v in lgbm_res.spurs_validation.items() if k != "worst_predicted_fits"},
            "squad_audit_25_26": audit_info["spurs_25_26_audit"],
            "scouting_recommendations_count": int(len(recs_df)),
            "report_path": str(md_path),
            "figures": [str(f) for f in figs],
        },
        indent=2,
    ))


if __name__ == "__main__":
    app()
