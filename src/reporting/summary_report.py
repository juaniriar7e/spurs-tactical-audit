"""Executive Markdown Summary Report generator compiling all Phase 3 & Phase 4 Gold DuckDB tables."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from src.config_loader import ProjectConfig, load_config


def _df_to_md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_Sin registros disponibles._"
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, r in df.iterrows():
        vals = []
        for c in cols:
            v = r[c]
            if pd.isna(v):
                vals.append("—")
            elif isinstance(v, float):
                vals.append(f"{v:.2f}")
            elif isinstance(v, bool):
                vals.append("Sí" if v else "No")
            else:
                vals.append(str(v))
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *rows])


def _table_exists(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    return (
        con.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?",
            [name],
        ).fetchone()[0]
        > 0
    )


def generate_executive_summary(
    cfg: ProjectConfig | None = None,
    figure_paths: list[Path] | None = None,
) -> Path:
    """Write reports/audit_summary.md from Phase 3 + Phase 4 Gold DuckDB tables."""
    cfg = cfg or load_config()
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    ref_season = "2024-2025"

    con = duckdb.connect(str(cfg.duckdb_path), read_only=True)
    try:
        centroid_df = con.execute(
            """
            SELECT
                team_a,
                team_b,
                ROUND(euclidean_z_weighted, 3) AS Euc_Z_Weighted,
                euclidean_z_weighted_rank AS Rank,
                ROUND(euclidean_z_weighted_pct_more_distant * 100, 1) AS Pct_More_Distant,
                ROUND(cosine_z_weighted, 3) AS Cos_Z_Weighted
            FROM gold_club_centroid_distances
            WHERE is_spurs_vs_brentford = TRUE
            """
        ).df()

        top_distant = con.execute(
            """
            SELECT
                team_a AS Team_A,
                team_b AS Team_B,
                ROUND(euclidean_z_weighted, 3) AS Euc_Z_Weighted,
                euclidean_z_weighted_rank AS Rank
            FROM gold_club_centroid_distances
            ORDER BY euclidean_z_weighted DESC
            LIMIT 8
            """
        ).df()

        frank_audit = con.execute(
            """
            SELECT
                player_name AS Jugador,
                pos_group AS Pos,
                CAST(ROUND(minutes, 0) AS INTEGER) AS Mins,
                ROUND(talent_percentile * 100, 1) AS Talento_Pct,
                ROUND(tactical_fit_percentile * 100, 1) AS Frank_Fit_Pct,
                has_dealbreaker_flag AS Flag,
                squad_verdict AS Veredicto,
                CAST(ROUND(delta_minutes, 0) AS INTEGER) AS Delta_Min_2526
            FROM gold_squad_audit_verdicts
            WHERE season = ? AND target_manager = 'thomas_frank'
            ORDER BY talent_percentile DESC
            """,
            [ref_season],
        ).df()

        dz_audit = con.execute(
            """
            SELECT
                player_name AS Jugador,
                pos_group AS Pos,
                CAST(ROUND(minutes, 0) AS INTEGER) AS Mins,
                ROUND(talent_percentile * 100, 1) AS Talento_Pct,
                ROUND(tactical_fit_percentile * 100, 1) AS DeZerbi_Fit_Pct,
                has_dealbreaker_flag AS Flag,
                squad_verdict AS Veredicto,
                veto_reasons AS Motivo_Flag
            FROM gold_squad_audit_verdicts
            WHERE season = ? AND target_manager = 'roberto_de_zerbi'
            ORDER BY talent_percentile DESC
            """,
            [ref_season],
        ).df()

        eb_df = con.execute(
            """
            SELECT
                player_name AS Jugador,
                fpl_pos_group AS Pos,
                appearances AS PJ,
                CAST(ROUND(minutes, 0) AS INTEGER) AS Mins,
                ROUND(bps_per_90, 2) AS BPS90_Raw,
                ROUND(eb_bps_per_90, 2) AS BPS90_EB,
                ROUND(eb_bps_ci_low, 2) AS CI_Low,
                ROUND(eb_bps_ci_high, 2) AS CI_High,
                small_sample_flag AS Muestra_Peq
            FROM gold_de_zerbi_shrunk_scores
            ORDER BY minutes DESC
            LIMIT 18
            """
        ).df()

        shap_df = con.execute(
            """
            SELECT
                player_name AS Jugador,
                pos_group AS Pos,
                ROUND(pred_frank_success, 3) AS Pred_Frank,
                top_positive_feature AS Driver_Positivo,
                ROUND(top_positive_shap, 4) AS SHAP_Pos,
                top_negative_feature AS Driver_Negativo,
                ROUND(top_negative_shap, 4) AS SHAP_Neg
            FROM gold_predictive_shap
            ORDER BY pred_frank_success DESC
            """
        ).df()

        if _table_exists(con, "gold_scouting_recommendations"):
            recs_dz = con.execute(
                """
                SELECT
                    pos_group AS Pos,
                    rank AS Rank,
                    player_name AS Jugador,
                    team AS Club,
                    league AS Liga,
                    age AS Edad,
                    ROUND(talent_percentile * 100, 1) AS Talento_Pct,
                    ROUND(tactical_fit_percentile * 100, 1) AS Fit_Pct,
                    ROUND(weighted_cosine, 3) AS Cosine,
                    ROUND(perfect_fit_score * 100, 1) AS Perfect_Fit
                FROM gold_scouting_recommendations
                WHERE target_manager = 'roberto_de_zerbi' AND rank <= 3
                ORDER BY pos_group, rank
                """
            ).df()

            recs_fr = con.execute(
                """
                SELECT
                    pos_group AS Pos,
                    rank AS Rank,
                    player_name AS Jugador,
                    team AS Club,
                    league AS Liga,
                    age AS Edad,
                    ROUND(talent_percentile * 100, 1) AS Talento_Pct,
                    ROUND(tactical_fit_percentile * 100, 1) AS Fit_Pct,
                    ROUND(weighted_cosine, 3) AS Cosine,
                    ROUND(perfect_fit_score * 100, 1) AS Perfect_Fit
                FROM gold_scouting_recommendations
                WHERE target_manager = 'thomas_frank' AND rank <= 3
                ORDER BY pos_group, rank
                """
            ).df()
        else:
            recs_dz = pd.DataFrame()
            recs_fr = pd.DataFrame()

        if _table_exists(con, "gold_manager_recommendations"):
            mgr_df = con.execute(
                """
                SELECT
                    player_level_rank AS Rank,
                    manager_24_25 AS DT_2425,
                    team AS Club,
                    league AS Liga,
                    ROUND(player_level_pos_fit_cos, 3) AS Squad_Pos_Fit,
                    ROUND(cb_fit_cos, 3) AS CB,
                    ROUND(fb_fit_cos, 3) AS FB,
                    ROUND(cm_fit_cos, 3) AS CM,
                    ROUND(wam_fit_cos, 3) AS W_AM,
                    ROUND(st_fit_cos, 3) AS ST
                FROM gold_manager_recommendations
                WHERE player_level_rank IS NOT NULL
                  AND (player_level_rank <= 10 OR team IN ('Brentford', 'Marseille', 'Getafe'))
                ORDER BY player_level_rank
                """
            ).df()
        else:
            mgr_df = pd.DataFrame()
    finally:
        con.close()

    # Format Spurs vs Brentford metric callout
    svb_line = "_No disponible._"
    if not centroid_df.empty:
        r0 = centroid_df.iloc[0]
        svb_line = (
            f"Distancia euclidiana z ponderada **Spurs vs. Brentford** = `{r0['Euc_Z_Weighted']:.3f}` "
            f"(Ranking **#{int(r0['Rank'])}** de 190 pares Premier League; `{r0['Pct_More_Distant']:.1f}%` más distante que la mediana; "
            f"similitud coseno = `{r0['Cos_Z_Weighted']:.3f}`)."
        )

    fig_block = ""
    if figure_paths:
        items = "\n".join(f"- `reports/figures/{p.name}`" for p in figure_paths)
        fig_block = f"\n## Figuras Generadas\n\n{items}\n"
    else:
        fig_block = (
            "\n## Figuras Generadas\n\n"
            "- `reports/figures/squad_audit_quadrants_2d.png`\n"
            "- `reports/figures/rolling_adaptation_and_shrinkage.png`\n"
            "- `reports/figures/tactical_radar_profiles.png`\n"
            "- `reports/figures/lgbm_shap_frank_autopsy.png`\n"
        )

    md = f"""# Auditoría Táctica de Plantilla — Tottenham Hotspur (2024/25 → 2026/27)

Informe ejecutivo generado automáticamente a partir de las tablas Gold en `data/gold/tactical_audit.duckdb`.
Evalúa la compatibilidad estructural de la plantilla de Tottenham Hotspur bajo **Thomas Frank** (autopsia 2025/26) y **Roberto De Zerbi** (adaptación 2026/27 GW1–10), junto con scouting Big-5 y compatibilidad de entrenadores.

## 1. Distancia Táctica entre Clubes (Centroides 2024/25)

{svb_line}

{_df_to_md_table(top_distant)}

## 2. Auditoría de Plantilla — Thomas Frank (`2024-2025` Baseline)

Clasificación en cuatro veredictos (`Intocable`, `Activo Desperdiciado`, `Soldado de Sistema`, `Lastre Estructural`) y delta real de minutos FPL en `2025-2026`.

{_df_to_md_table(frank_audit)}

## 3. Auditoría de Plantilla — Roberto De Zerbi (`2024-2025` Baseline)

{_df_to_md_table(dz_audit)}

## 4. Adaptación 2026/27 GW1–10 — Empirical Bayes Shrinkage

Control de muestra pequeña sobre las primeras 10 jornadas de De Zerbi en FPL (`bps_per_90` crudo vs. estimación Empirical Bayes con intervalo de credibilidad del 95%).

{_df_to_md_table(eb_df)}

## 5. Autopsia Predictiva (Brentford Ridge + SHAP)

Contribuciones SHAP individuales sobre las 12 métricas comunes entre Brentford y Tottenham 2024/25.

{_df_to_md_table(shap_df)}

## 6. Recomendaciones de Scouting Big-5 (`gold_scouting_recommendations`)

### Top 3 por Posición — Roberto De Zerbi
{_df_to_md_table(recs_dz)}

### Top 3 por Posición — Thomas Frank
{_df_to_md_table(recs_fr)}

## 7. Compatibilidad de Entrenadores (`gold_manager_recommendations`)

{_df_to_md_table(mgr_df)}

## Nota Metodológica

1. **Doble alcance temporal (`full_contract` vs. `evolution`):** La evaluación estructural completa (talento intrínseco por 100 toques, fit táctico por centroides y scouting Big-5) se ejecuta sobre el corte `full_contract` de la temporada **2024-2025** (100% de cobertura en las 26 métricas activas de Opta/FBref). La evolución longitudinal **2025-2026 → 2026-2027 GW1–10** utiliza exclusivamente registros partido a partido de **FPL** (`silver_fpl_match_logs`, `gold_de_zerbi_shrunk_scores`).
2. **Caso Mathys Tel (24/25 vs. 26/27):** En la muestra base **2024-2025** (911 minutos, cesión), **Mathys Tel** registra un `28.3%` de éxito en regates (`take_on_success_pct`), lo que activa alertas/bajo talento en el corte 24/25. Esto **no** refleja necesariamente su salto real en el 1v1 durante la campaña 2026/27, ya que **FBref retiró las estadísticas de posesión de Opta a partir de 2025/26+** y el pipeline evita imputar métricas inexistentes.
3. **Divergencia de perfiles — Mateus Fernandes vs. Jan Paul van Hecke:** El modelo diferencia explícitamente la aptitud por sistema táctico. **Mateus Fernandes** (Southampton 24/25) encaja en un **89.8% Frank Fit** gracias a su perfil de recorrido vertical y trabajo sin balón, mientras que **Jan Paul van Hecke** (Brighton 24/25) destaca con **97.6% De Zerbi Fit** por su volumen y precisión en salida asociativa bajo presión.
{fig_block}"""

    out_path = cfg.reports_dir / "audit_summary.md"
    out_path.write_text(md, encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = generate_executive_summary()
    print(f"Saved {p}")
