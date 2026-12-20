# Tottenham Tactical Fit & Squad Audit (2024–2026)

Pipeline de ingeniería de datos (SQL-first con DuckDB + Parquet), estadística inferencial (Empirical Bayes & bootstrapping) y Machine Learning (LightGBM + SHAP, GMM/PCA, Weighted k-NN) para auditar el encaje táctico de la plantilla del Tottenham Hotspur a través de tres eras:

1. **Baseline (2024/25):** Plantilla de Ange Postecoglou campeona de la UEFA Europa League.
2. **Autopsia del "Horrible Fit" (2025/26):** Modelo predictivo LightGBM entrenado partido a partido sobre el Brentford de Thomas Frank (2021–2025) con `GroupKFold(player_id)` y validado contra Spurs 24/25 y 25/26.
3. **Evaluación Actual (Era De Zerbi 2026/27):** Curva de adaptación con medias móviles de 5 partidos y *Empirical Bayes shrinkage* para controlar muestras pequeñas.
4. **Squad Audit & Scouting Engine (5 Grandes Ligas):** Matriz 2D Calidad Intrínseca (`per 100 touches`) vs. Tactical Fit, reglas de veto (*Dealbreakers*) en SQL y recomendador Weighted k-NN con *Quality Floor* (Top 25%) para los escenarios contrafactual (Frank) y actual (De Zerbi).

## Arquitectura

```text
spurs-tactical-audit/
├── config/
│   ├── leagues_seasons.yaml      # Ligas, temporadas, eras, scraping y parámetros ML
│   └── metrics_weights.yaml      # Contrato de esquema (pesos Talent/Fit y Dealbreakers)
├── data/
│   ├── bronze/                   # Crudos Parquet/JSON (match_logs/ y season_totals/)
│   ├── silver/                   # Tablas limpias y entity resolution FBref <-> Understat
│   └── gold/                     # tactical_audit.duckdb con tablas analíticas finales
├── sql/
│   ├── silver_clean.sql          # Limpieza, normalización y tasas per 90 / per 100 touches
│   └── gold_metrics.sql          # Z-scores posicionales, percentiles, rolling 5-match y Dealbreakers
├── src/
│   ├── ingestion/                # Scrapers FBref y Understat (rate-limit 4–6s, retry, caché) + seed sintético
│   ├── pipeline/                 # Orquestador Polars + DuckDB SQL
│   ├── modeling/                 # Shrinkage, clustering, fit_audit, predictive_lgbm, recommender
│   └── reporting/                # Cuadrantes 2D, rolling curves, radar profiles, SHAP waterfalls
├── reports/figures/              # Gráficos exportados y resumen ejecutivo
└── pyproject.toml
```

## Instalación

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
# Opcional para scraping avanzado y UMAP:
uv pip install -e ".[scraping,umap]"
```

## Ejecución

### Pipeline completo end-to-end (modo benchmark reproducible)
```bash
spurs-audit run-all --mode synthetic
```

### Pipeline con scraping real de FBref + Understat (con caché local y `sleep(4–6s)`)
```bash
spurs-audit ingest --mode live
spurs-audit build-medallion
spurs-audit train-and-audit
spurs-audit report
```

### Comandos individuales
- `spurs-audit ingest --mode [live|synthetic]` — Descarga/genera capa Bronze (`data/bronze/`).
- `spurs-audit build-medallion` — Ejecuta `sql/silver_clean.sql` y `sql/gold_metrics.sql` en DuckDB.
- `spurs-audit train-and-audit` — Ejecuta Empirical Bayes shrinkage, GMM/PCA clustering, Squad Audit 2D, LightGBM (`GroupKFold`) + SHAP y Scouting Engine k-NN.
- `spurs-audit report` — Genera los 4 bloques de visualizaciones en `reports/figures/` y el informe `reports/audit_summary.md`.
