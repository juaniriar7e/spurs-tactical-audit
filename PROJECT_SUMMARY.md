# Tottenham Tactical Fit & Squad Audit (2024–2026) — Resumen del Proyecto

Repositorio: `/home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit`

---

## 1. Estructura Implementada

- **Configuración (fuente única de verdad, cero valores hardcodeados):**
  - [metrics_weights.yaml](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/config/metrics_weights.yaml): Contrato de umbrales, pesos de *Talent Score* (`per 100 touches`), perfiles tácticos (*Thomas Frank* vs. *Roberto De Zerbi*) y reglas de veto (*Dealbreakers*).
  - [leagues_seasons.yaml](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/config/leagues_seasons.yaml): Ligas, temporadas, eras de entrenadores, alias de resolución de entidades, límites de scraping (`sleep 4–6s`) e hiperparámetros de modelado.
  - [config_loader.py](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/src/config_loader.py) y [pyproject.toml](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/pyproject.toml).

- **Capa Medallion SQL-First en DuckDB + Parquet:**
  - [silver_clean.sql](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/sql/silver_clean.sql): Macro `norm_player_name()` con transliteración nórdica/turca/eslava + alias FBref ↔ Understat, normalización a 5 grupos posicionales (`CB`, `FB`, `CM`, `W_AM`, `ST`) y cálculo de las 31 métricas `per 90`, `per 100 touches` y porcentajes.
  - [gold_metrics.sql](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/sql/gold_metrics.sql): `UNPIVOT` + *Window Functions* (`AVG`, `STDDEV_POP`, `PERCENT_RANK`) para Z-scores y percentiles posicionales, *Talent Score*, *Quality Floor* (Top 25%), *Tactical Fit Score* (Weighted Z + Similitud de Coseno), reglas de veto **Dealbreakers** en SQL y medias móviles de 5 partidos (`ROWS BETWEEN 4 PRECEDING AND CURRENT ROW`).
  - [orchestrator.py](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/src/pipeline/orchestrator.py): Carga las tablas `cfg_*` desde YAML vía Polars a DuckDB (`data/gold/tactical_audit.duckdb`), persiste Parquet en `data/silver/` y ejecuta ambos scripts SQL.

- **Ingesta Modular (`src/ingestion/`):**
  - [base_scraper.py](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/src/ingestion/base_scraper.py), [fbref_scraper.py](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/src/ingestion/fbref_scraper.py) y [understat_scraper.py](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/src/ingestion/understat_scraper.py): Scrapers con `sleep(4–6s)`, reintentos con *exponential backoff* y caché local en `data/bronze/`.
  - [synthetic_seed.py](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/src/ingestion/synthetic_seed.py): Generador determinista con el esquema exacto de FBref + Understat (3,433 `match_logs` de Brentford 21/22–24/25 y Spurs 24/25–26/27 + 1,797 `season_totals` de las 5 grandes ligas) para pruebas reproducibles *end-to-end*.

- **Modelado Estadístico y ML (`src/modeling/`):**
  - [shrinkage.py](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/src/modeling/shrinkage.py): *Empirical Bayes shrinkage* + intervalos de confianza *bootstrap* (`scipy`) para muestras pequeñas en la era De Zerbi (26/27).
  - [clustering.py](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/src/modeling/clustering.py): PCA (+ UMAP opcional) y *Gaussian Mixture Models* (`scikit-learn`) con selección de `k` por BIC.
  - [fit_audit.py](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/src/modeling/fit_audit.py): Matriz 2D Calidad Intrínseca vs. Tactical Fit + integración de vetos SQL y veredictos de plantilla.
  - [predictive_lgbm.py](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/src/modeling/predictive_lgbm.py): `LightGBM` entrenado exclusivamente en Brentford con **`GroupKFold` por `player_id`** + `SHAP` (`TreeExplainer`), proyectado *ex-ante* sobre Spurs 24/25 y validado contra Spurs 25/26.
  - [recommender.py](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/src/modeling/recommender.py): Motor de scouting sobre las 5 grandes ligas con *Quality Floor* (Top 25%), filtro de *Dealbreakers* y *Weighted k-NN* + Similitud de Coseno para ambos escenarios (Frank contrafactual y De Zerbi actual).

- **Reporting, CLI y Tests:**
  - [quadrant_2d.py](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/src/reporting/quadrant_2d.py), [rolling_curves.py](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/src/reporting/rolling_curves.py), [radar_profiles.py](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/src/reporting/radar_profiles.py), [shap_waterfalls.py](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/src/reporting/shap_waterfalls.py), [summary_report.py](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/src/reporting/summary_report.py).
  - CLI en [cli.py](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/src/cli.py) (`spurs-audit`) y test de integración en [test_pipeline.py](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/tests/test_pipeline.py).

---

## 2. Verificación End-to-End (`--mode synthetic`)

Ejecutado con `spurs-audit run-all --mode synthetic` y `pytest -v` (**1/1 `PASSED`**):

| Componente | Resultado |
| --- | --- |
| **Entity Resolution (FBref ↔ Understat)** | **100.0%** en `season_totals` (1,797 filas) y **100.0%** en `match_logs` (3,433 filas) |
| **Reglas de Veto SQL (`gold_dealbreakers`)** | 879 alertas evaluadas directamente en SQL |
| **Medias Móviles (`gold_match_rolling`)** | 3,302 filas con ventana de 5 partidos |
| **LightGBM Brentford (`GroupKFold` por `player_id`)** | 2,101 actuaciones / 19 jugadores · OOF R² = `0.8319` · RMSE = `0.3722` · Spearman ρ = `0.905` |
| **Validación Ex-Ante Spurs 24/25 → Real 25/26** | Baseline `7.408` → Predicho `6.517` (Real `6.514`) · Spearman ρ = `0.9714` · Pearson r = `0.9617` |
| **Squad Audit — Thomas Frank (25/26)** | Fit medio **52.3° percentil** · 7 Core Fits · Vetos SQL a Bergvall y van de Ven |
| **Squad Audit — Roberto De Zerbi (25/26)** | Fit medio **68.8° percentil** · 13 Core Fits · Bergvall 99.5° Talent / 99.0° Fit · Mathys Tel 98.0° eficiencia `per 100 touches` vs. Son 52.0° |
| **Scouting Engine (5 Grandes Ligas)** | 50 recomendaciones (Top 5 × 5 posiciones × 2 entrenadores), Quality Floor Top 25% y cero vetos |

### Salidas generadas
- Informe ejecutivo detallado: [audit_summary.md](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/reports/audit_summary.md)
- Gráficos:
  - [squad_audit_quadrants_2d.png](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/reports/figures/squad_audit_quadrants_2d.png)
  - [rolling_adaptation_and_shrinkage.png](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/reports/figures/rolling_adaptation_and_shrinkage.png)
  - [tactical_radar_profiles.png](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/reports/figures/tactical_radar_profiles.png)
  - [lgbm_shap_frank_autopsy.png](file:///home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit/reports/figures/lgbm_shap_frank_autopsy.png)

---

## 3. Cómo Ejecutar

```bash
cd /home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit
source .venv/bin/activate

# Benchmark completo reproducible (ya verificado):
spurs-audit run-all --mode synthetic

# Ingesta real desde FBref + Understat (con sleep 4-6s y caché local) + pipeline completo:
spurs-audit run-all --mode live
```
