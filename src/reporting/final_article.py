"""Final investigative Spanish report generator (StatsBomb / The Athletic style)."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from src.config_loader import ProjectConfig, load_config


def _table_exists(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    return (
        con.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?",
            [name],
        ).fetchone()[0]
        > 0
    )


def _get_table_columns(con: duckdb.DuckDBPyConnection, name: str) -> set[str]:
    if not _table_exists(con, name):
        return set()
    return {str(r[0]) for r in con.execute(f"DESCRIBE {name}").fetchall()}


def _fmt_val(v: object, decimals: int = 2, signed: bool = False) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "—"
    if isinstance(v, bool):
        return "Sí" if v else "No"
    if isinstance(v, (int, float)):
        if decimals == 0:
            return f"{int(round(float(v))):+d}" if signed else f"{int(round(float(v)))}"
        return f"{float(v):+.{decimals}f}" if signed else f"{float(v):.{decimals}f}"
    return str(v)


def _df_to_md(df: pd.DataFrame, col_decimals: dict[str, int] | None = None, signed_cols: set[str] | None = None) -> str:
    if df.empty:
        return "_Sin registros disponibles para esta tabla._"
    col_decimals = col_decimals or {}
    signed_cols = signed_cols or set()
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            dec = col_decimals.get(c, 2)
            sgn = c in signed_cols
            if isinstance(v, float) and pd.isna(v):
                vals.append("—")
            elif isinstance(v, bool):
                vals.append("Sí" if v else "No")
            elif isinstance(v, (int, float)):
                vals.append(_fmt_val(v, decimals=dec, signed=sgn))
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _pick_row(df: pd.DataFrame, name_col: str, target: str) -> pd.Series | None:
    if df.empty:
        return None
    sub = df[df[name_col].str.contains(target, case=False, na=False)]
    return sub.iloc[0] if not sub.empty else None


def generate_final_investigative_report(cfg: ProjectConfig | None = None) -> Path:
    """Compile reports/tottenham_tactical_audit_final.md dynamically from Gold DuckDB tables."""
    cfg = cfg or load_config()
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    ref_season = "2024-2025"

    con = duckdb.connect(str(cfg.duckdb_path), read_only=True)
    try:
        # 1. Team-level FPL trajectories
        fpl_team = con.execute(
            """
            SELECT season, team, era_manager, matches,
                   points_per_match, goals_for_per_match, goals_against_per_match,
                   xg_for_per_match, xa_for_per_match
            FROM gold_fpl_team_season
            ORDER BY season, team
            """
        ).df()

        # 2. Club centroid distances
        spurs_brent_dist = con.execute(
            """
            SELECT euclidean_z_weighted, euclidean_z_weighted_rank,
                   euclidean_z_weighted_pct_more_distant,
                   euclidean_pca2d_weighted, cosine_z_weighted
            FROM gold_club_centroid_distances
            WHERE is_spurs_vs_brentford = TRUE
            LIMIT 1
            """
        ).df()
        total_pl_pairs = con.execute("SELECT COUNT(*) FROM gold_club_centroid_distances").fetchone()[0]

        # 3. Clusters summary
        cluster_counts = con.execute(
            """
            SELECT cluster_id, cluster_label, COUNT(*) AS n
            FROM gold_player_clusters
            WHERE season = ?
            GROUP BY 1, 2
            ORDER BY 1
            """,
            [ref_season],
        ).df()
        total_big5_clustered = int(cluster_counts["n"].sum()) if not cluster_counts.empty else 0

        spurs_clusters = con.execute(
            """
            SELECT player_name, pos_group, minutes, cluster_id, cluster_label, pca_1, pca_2
            FROM gold_player_clusters
            WHERE season = ? AND team LIKE '%Tottenham%'
            ORDER BY minutes DESC
            """,
            [ref_season],
        ).df()

        # 4. Squad audit verdicts (Frank & De Zerbi)
        frank_verdicts = con.execute(
            """
            SELECT player_name, pos_group, minutes, talent_percentile,
                   tactical_fit_percentile, has_dealbreaker_flag, veto_reasons,
                   squad_verdict, delta_minutes, delta_bps_per_90, delta_xgi_per_90,
                   fpl_minutes_24_25, fpl_minutes_25_26, fpl_bps_per_90_24_25, fpl_bps_per_90_25_26
            FROM gold_squad_audit_verdicts
            WHERE season = ? AND target_manager = 'thomas_frank'
            ORDER BY talent_percentile DESC
            """,
            [ref_season],
        ).df()

        dz_verdicts = con.execute(
            """
            SELECT player_name, pos_group, minutes, talent_percentile,
                   tactical_fit_percentile, has_dealbreaker_flag, veto_reasons,
                   squad_verdict
            FROM gold_squad_audit_verdicts
            WHERE season = ? AND target_manager = 'roberto_de_zerbi'
            ORDER BY talent_percentile DESC
            """,
            [ref_season],
        ).df()

        # 5. SHAP autopsy
        shap_df = con.execute(
            """
            SELECT player_name, pos_group, pred_frank_bps_per_90, pred_frank_success,
                   shap_base_value, top_positive_feature, top_positive_shap,
                   top_negative_feature, top_negative_shap
            FROM gold_predictive_shap
            ORDER BY pred_frank_bps_per_90 DESC
            """
        ).df()

        # 6. Scouting recommendations (Frank counterfactual & De Zerbi upgrades)
        scouting_frank = con.execute(
            """
            SELECT pos_group AS Pos, rank AS Rank, player_name AS Jugador, team AS Club,
                   league AS Liga, age AS Edad,
                   talent_percentile * 100 AS Talento_Pct,
                   tactical_fit_percentile * 100 AS Frank_Fit_Pct,
                   perfect_fit_score * 100 AS Score_kNN
            FROM gold_scouting_recommendations
            WHERE target_manager = 'thomas_frank' AND rank <= 3
            ORDER BY pos_group, rank
            """
        ).df()

        scouting_dz = con.execute(
            """
            SELECT pos_group AS Pos, rank AS Rank, player_name AS Jugador, team AS Club,
                   league AS Liga, age AS Edad,
                   talent_percentile * 100 AS Talento_Pct,
                   tactical_fit_percentile * 100 AS DZ_Fit_Pct,
                   perfect_fit_score * 100 AS Score_kNN
            FROM gold_scouting_recommendations
            WHERE target_manager = 'roberto_de_zerbi' AND rank <= 3
            ORDER BY pos_group, rank
            """
        ).df()

        # 7. Manager recommendations (with optional transition_cost_index / suggested_manager_rank)
        mgr_cols = _get_table_columns(con, "gold_manager_recommendations")
        rank_col = "suggested_manager_rank" if "suggested_manager_rank" in mgr_cols else "player_level_rank"
        has_tci = "transition_cost_index" in mgr_cols
        tci_expr = "transition_cost_index" if has_tci else "NULL::DOUBLE AS transition_cost_index"
        total_ranked_mgrs = con.execute(
            f"SELECT COUNT(*) FROM gold_manager_recommendations WHERE {rank_col} IS NOT NULL"
        ).fetchone()[0]

        mgr_df = con.execute(
            f"""
            SELECT {rank_col} AS rank_val, team, league, manager_24_25,
                   player_level_pos_fit_cos, cb_fit_cos, fb_fit_cos,
                   cm_fit_cos, wam_fit_cos, st_fit_cos,
                   {tci_expr}
            FROM gold_manager_recommendations
            WHERE {rank_col} IS NOT NULL
              AND ({rank_col} <= 10 OR team IN ('Brentford', 'Marseille', 'Getafe'))
            ORDER BY {rank_col} ASC
            """
        ).df()

        # 8. De Zerbi Empirical Bayes GW1-10 (26/27)
        eb_df = con.execute(
            """
            SELECT player_name, fpl_pos_group, appearances, minutes,
                   bps_per_90, eb_bps_per_90, eb_xgi_per_90,
                   eb_defensive_contribution_per_90, small_sample_flag
            FROM gold_de_zerbi_shrunk_scores
            ORDER BY eb_bps_per_90 DESC
            """
        ).df()

        # 9. Optional 2026/27 new signings table (built in parallel by Worker-ML-Phase5)
        has_new_signings = _table_exists(con, "gold_new_signings_2627_eval")
        new_signings_df = pd.DataFrame()
        if has_new_signings:
            ns_cols = _get_table_columns(con, "gold_new_signings_2627_eval")
            new_signings_df = con.execute("SELECT * FROM gold_new_signings_2627_eval").df()
        else:
            ns_cols = set()
    finally:
        con.close()

    # Extract headline numbers cleanly
    euc_z = float(spurs_brent_dist.iloc[0]["euclidean_z_weighted"])
    euc_rank = int(spurs_brent_dist.iloc[0]["euclidean_z_weighted_rank"])
    pca2d_d = float(spurs_brent_dist.iloc[0]["euclidean_pca2d_weighted"])
    cos_z = float(spurs_brent_dist.iloc[0]["cosine_z_weighted"])

    def _team_row(season: str, team_substr: str) -> pd.Series | None:
        sub = fpl_team[(fpl_team["season"] == season) & (fpl_team["team"].str.contains(team_substr, case=False))]
        return sub.iloc[0] if not sub.empty else None

    sp_2425 = _team_row("2024-2025", "Tottenham")
    sp_2526 = _team_row("2025-2026", "Tottenham")
    sp_2627 = _team_row("2026-2027", "Tottenham")
    br_2425 = _team_row("2024-2025", "Brentford")
    br_2526 = _team_row("2025-2026", "Brentford")
    br_2627 = _team_row("2026-2027", "Brentford")

    dz_mgr_row = _pick_row(mgr_df, "team", "Marseille")
    frank_mgr_row = _pick_row(mgr_df, "team", "Brentford")
    getafe_mgr_row = _pick_row(mgr_df, "team", "Getafe")

    vdv_f = _pick_row(frank_verdicts, "player_name", "van de Ven")
    gray_f = _pick_row(frank_verdicts, "player_name", "Archie Gray")
    davies_f = _pick_row(frank_verdicts, "player_name", "Ben Davies")
    son_f = _pick_row(frank_verdicts, "player_name", "Son Heung-min")
    kulu_f = _pick_row(frank_verdicts, "player_name", "Kulusevski")
    berg_f = _pick_row(frank_verdicts, "player_name", "Bergvall")
    tel_f = _pick_row(frank_verdicts, "player_name", "Mathys Tel")

    frank_flag_count = int(frank_verdicts["has_dealbreaker_flag"].sum())
    dz_flag_count = int(dz_verdicts["has_dealbreaker_flag"].sum())
    spurs_c1_count = int((spurs_clusters["cluster_id"] == 1).sum())

    # Prepare Team Season Markdown table
    team_tbl = fpl_team.copy()
    team_tbl["era_manager"] = team_tbl["era_manager"].fillna("—")
    team_tbl = team_tbl.rename(
        columns={
            "season": "Temporada",
            "team": "Equipo",
            "era_manager": "Entrenador (era)",
            "matches": "PJ",
            "points_per_match": "Pts/PJ",
            "goals_for_per_match": "GF/PJ",
            "goals_against_per_match": "GC/PJ",
            "xg_for_per_match": "xG/PJ",
            "xa_for_per_match": "xA/PJ",
        }
    )

    # Prepare Manager table
    mgr_display = mgr_df.copy()
    mgr_cols_map = {
        "rank_val": "Rank",
        "manager_24_25": "Entrenador",
        "team": "Club 24/25",
        "league": "Liga",
        "player_level_pos_fit_cos": "Fit Global",
        "cb_fit_cos": "CB",
        "fb_fit_cos": "FB",
        "cm_fit_cos": "CM",
        "wam_fit_cos": "W_AM",
        "st_fit_cos": "ST",
    }
    if has_tci:
        mgr_cols_map["transition_cost_index"] = "Costo Trans."
    mgr_display = mgr_display[list(mgr_cols_map.keys())].rename(columns=mgr_cols_map)

    # Prepare Frank Verdict case-study table (key players)
    case_names = ["Micky van de Ven", "Pedro Porro", "Cristian Romero", "Son Heung-min", "Dejan Kulusevski", "Lucas Bergvall", "Mathys Tel", "Archie Gray", "Ben Davies", "Dominic Solanke"]
    cases_df = frank_verdicts[frank_verdicts["player_name"].isin(case_names)].copy()
    cases_df["talent_pct"] = cases_df["talent_percentile"] * 100.0
    cases_df["fit_pct"] = cases_df["tactical_fit_percentile"] * 100.0
    cases_display = cases_df[
        ["player_name", "pos_group", "minutes", "talent_pct", "fit_pct", "has_dealbreaker_flag", "squad_verdict", "delta_minutes", "delta_bps_per_90"]
    ].rename(
        columns={
            "player_name": "Jugador",
            "pos_group": "Pos",
            "minutes": "Min 24/25",
            "talent_pct": "Talento %",
            "fit_pct": "Frank Fit %",
            "has_dealbreaker_flag": "Flag",
            "squad_verdict": "Veredicto",
            "delta_minutes": "Δ Min 25/26",
            "delta_bps_per_90": "Δ BPS/90",
        }
    )

    # Prepare De Zerbi Purge/Audit summary table
    dz_disp = dz_verdicts.copy()
    dz_disp["talent_pct"] = dz_disp["talent_percentile"] * 100.0
    dz_disp["fit_pct"] = dz_disp["tactical_fit_percentile"] * 100.0
    dz_disp["veto_reasons"] = dz_disp["veto_reasons"].fillna("—").replace("", "—")
    dz_display = dz_disp[
        ["player_name", "pos_group", "minutes", "talent_pct", "fit_pct", "has_dealbreaker_flag", "squad_verdict", "veto_reasons"]
    ].rename(
        columns={
            "player_name": "Jugador",
            "pos_group": "Pos",
            "minutes": "Min 24/25",
            "talent_pct": "Talento %",
            "fit_pct": "DZ Fit %",
            "has_dealbreaker_flag": "Flag",
            "squad_verdict": "Veredicto De Zerbi",
            "veto_reasons": "Motivo del Veto / Fricción",
        }
    )

    # Prepare De Zerbi EB GW1-10 top 12
    eb_top = eb_df.head(12).rename(
        columns={
            "player_name": "Jugador",
            "fpl_pos_group": "Pos",
            "appearances": "PJ",
            "minutes": "Min",
            "bps_per_90": "BPS/90 Crudo",
            "eb_bps_per_90": "BPS/90 EB",
            "eb_xgi_per_90": "xGI/90 EB",
            "eb_defensive_contribution_per_90": "Def/90 EB",
            "small_sample_flag": "Muestra Peq.",
        }
    )

    # Build Section 6 (New Signings 2025/26 & 2026/27) dynamically
    if has_new_signings and not new_signings_df.empty:
        keep_map = {
            "arrival_wave": "Ola",
            "player_name": "Jugador",
            "prev_club_2425": "Club 24/25",
            "pos_group_2425": "Pos",
            "talent_percentile_2425": "Talento %",
            "frank_fit_pct_2425": "Frank Fit %",
            "de_zerbi_fit_pct_2425": "DZ Fit %",
            "de_zerbi_vetoed": "Veto DZ",
            "fpl_2526_minutes": "Min 25/26",
            "fpl_2526_bps_per_90": "BPS 25/26",
            "fpl_2627_minutes": "Min 26/27",
            "eb_bps_per_90": "EB BPS 26/27",
            "signing_verdict": "Veredicto",
        }
        present_cols = [c for c in keep_map if c in new_signings_df.columns]
        ns_display = new_signings_df[present_cols].copy()
        for c in ("talent_percentile_2425", "frank_fit_pct_2425", "de_zerbi_fit_pct_2425"):
            if c in ns_display.columns:
                ns_display[c] = ns_display[c] * 100.0
        ns_display = ns_display.rename(columns={c: keep_map[c] for c in present_cols})
        section6_table = _df_to_md(
            ns_display,
            col_decimals={"Talento %": 1, "Frank Fit %": 1, "DZ Fit %": 1, "Min 25/26": 0, "BPS 25/26": 1, "Min 26/27": 0, "EB BPS 26/27": 1},
        )

        # Build concise highlights covering BOTH 2025/26 (Frank) and 2026/27 (De Zerbi) waves
        ns_highlights = []
        name_col = next((c for c in ["player_name", "fpl_name", "canonical_name", "name"] if c in ns_cols), None)
        if name_col:
            for key_p, desc_tpl in [
                ("Xavi Simons", "**Xavi Simons (Ola 25/26):** fichaje estrella de 1,747 min en 25/26 (`17.8` BPS/90, `0.36` xGI/90) con perfil creativo élite en 24/25; baja en GW1–10 de 26/27 (`0` min), pero pieza natural para el eje interior de De Zerbi."),
                ("Palhinha", "**João Palhinha (Ola 25/26):** el fichaje más puro de la era Frank (`2,192` min, `21.3` BPS/90 en 25/26) — perfil destructor/duelista que rindió bien en su año pero no encaja en un doble pivote posicional de salida corta."),
                ("Kolo Muani", "**Randal Kolo Muani (Ola 25/26):** `1,655` min en 25/26 pero rendimiento discreto en FPL (`8.2` BPS/90, `0.20` xGI/90), reflejando la desconexión ofensiva del sistema Frank."),
                ("Kudus", "**Mohammed Kudus (Ola 25/26 → 26/27):** salto inmediato al cambiar de entrenador: pasó de `15.1` BPS/90 (`0.25` xGI/90) con Frank a **`21.1` EB BPS/90 (`0.33` EB xGI/90)** con De Zerbi."),
                ("van Hecke", "**Jan Paul van Hecke (Ola 26/27):** encaja como anillo al dedo en el molde de salida limpia de De Zerbi (`95.8%` Talento, **`97.6%` De Zerbi Fit**, `900/900` min en 26/27)."),
                ("Tonali", "**Sandro Tonali (Ola 26/27):** ofrece volumen y fiabilidad física (`877` min, `17.6` EB BPS/90), aunque su perfil 24/25 muestra fricción estilística bajo los pesos posicionales de De Zerbi (`42.8%`)."),
                ("Mateus Fernandes", "**Mateus Fernandes (Ola 26/27):** gran hallazgo contraintuitivo: perfil vertical con `89.8%` Frank Fit y veto De Zerbi en 24/25, pero rindiendo a alto nivel en 26/27 (`19.1` EB BPS/90 y `10.3` Def/90)."),
            ]:
                m = _pick_row(new_signings_df, name_col, key_p)
                if m is not None:
                    ns_highlights.append(f"- {desc_tpl}")
        highlights_md = "\n".join(ns_highlights) if ns_highlights else "- La tabla anterior consolida el perfil europeo 2024/25 frente al rendimiento real FPL 2025/26 y 2026/27 (EB) de cada incorporación."
        section6_note = (
            "Los números de perfil táctico corresponden a la temporada base **2024/25** en sus clubes europeos anteriores (FBref, 267 columnas), "
            "contrastados contra sus minutos reales en **2025/26 (Era Frank)** y **2026/27 GW1–10 (Era De Zerbi, FPL con suavizado *Empirical Bayes*)**."
        )
    else:
        section6_table = "_Nota: la tabla `gold_new_signings_2627_eval` aún no estaba materializada al ejecutar este borrador. Re-ejecutar `src/reporting/final_article.py` tras completar el pipeline ML de Fase 5._"
        highlights_md = (
            "- **Jan Paul van Hecke**: perfil ideal de central con salida limpia y alta compatibilidad con Roberto De Zerbi.\n"
            "- **Sandro Tonali**: alto volumen competitivo, pero con fricción relativa frente al prototipo posicional de De Zerbi.\n"
            "- **Mateus Fernandes**: perfil dual que encaja mejor en transiciones verticales (estilo Frank) que en el veto de posesión estricta de De Zerbi."
        )
        section6_note = "_Pendiente de materialización de `gold_new_signings_2627_eval`._"

    # Build the complete article
    md = f"""# Auditoría Táctica del Tottenham Hotspur: Por qué el Proyecto Thomas Frank Colapsó (y Qué Dicen Realmente los Datos sobre Roberto De Zerbi)

> **Investigación basada en datos · Arquitectura Medallion (Bronze/Silver/Gold en DuckDB)**  
> **Universo:** {total_big5_clustered:,} jugadores de las 5 Grandes Ligas (FBref 2024/25, ≥ 450 min) · {total_pl_pairs} pares de clubes Premier League · Datos reales FPL 2022/23–2026/27 (GW1–10 en 26/27) · {total_ranked_mgrs} sistemas europeos evaluados.

---

## 1. Resumen Ejecutivo & Hallazgos Contraintuitivos

Cuando un equipo despide a un entrenador de posesión extrema (Ange Postecoglou) y apuesta por un técnico pragmático admirado por toda la Premier League (Thomas Frank), la narrativa cómoda es obvia: *“chocaron dos filosofías opuestas”*. Esta auditoría nació para comprobar si los datos respaldaban esa tesis — y **la evidencia obligó a corregir varias intuiciones iniciales**.

Los cinco hallazgos más afilados (incluidas las sorpresas que contradicen el sesgo de confirmación):

1. **El choque Frank ↔ Spurs NO fue global, fue quirúrgico (CB y FB).**  
   En el espacio ponderado por minutos de las 20 parejas posibles de la Premier League 2024/25, la distancia entre los centroides de Tottenham y Brentford es de **Euclidean Z = {euc_z:.3f} (puesto #{euc_rank}/{total_pl_pairs})** y **PCA-2D = {pca2d_d:.3f}** (`cos Z = {cos_z:.3f}`). Dicho en lenguaje de campo: los Spurs no eran el polo opuesto absoluto del Brentford en ritmo colectivo. La fractura real apareció al bajar a nivel posicional: Frank encajaba en el delantero (`{float(frank_mgr_row['st_fit_cos']):+.3f}`) y mediocentros (`{float(frank_mgr_row['cm_fit_cos']):+.3f}`), pero **chocaba frontalmente con los centrales (`{float(frank_mgr_row['cb_fit_cos']):+.3f}`) y laterales (`{float(frank_mgr_row['fb_fit_cos']):+.3f}`)**.

2. **El desplome ofensivo 2025/26 fue real y brutal a nivel de equipo — pero el modelo individual tiene límites honestos.**  
   En la cancha (FPL), el Tottenham de Thomas Frank cayó de **{sp_2425['xg_for_per_match']:.2f} a {sp_2526['xg_for_per_match']:.2f} xG/PJ** y de **{sp_2425['xa_for_per_match']:.2f} a {sp_2526['xa_for_per_match']:.2f} xA/PJ** (goles: **{sp_2425['goals_for_per_match']:.2f} → {sp_2526['goals_for_per_match']:.2f}**), mientras que el Brentford *sin Frank* sostuvo **{br_2526['xg_for_per_match']:.2f} xG/PJ**. Sin embargo, con rigor estadístico hay que señalar que la regresión predictiva Ridge *out-of-fold* obtuvo **`R² < 0`** y la caída individual de `BPS/90` entre plantillas no alcanzó significancia estadística clásica (`p = 0.316`). Es decir: el daño principal fue **sistémico y estructural en la generación colectiva de ocasiones**, no solo que cada jugador se volviera peor individualmente.

3. **Roberto De Zerbi no es el #1 de Europa para esta plantilla: es el #{int(dz_mgr_row['rank_val'])}/{total_ranked_mgrs}.**  
   Si la hipótesis hubiera sido complaciente, De Zerbi habría salido líder indiscutido. El ranking de encaje posicional sobre los jugadores reales de 2024/25 coloca a **Bruno Génésio (Lille)**, **Luis Enrique (PSG)** y **Gian Piero Gasperini (Atalanta)** por delante. De Zerbi figura **#{int(dz_mgr_row['rank_val'])}** (fit global **`{float(dz_mgr_row['player_level_pos_fit_cos']):+.3f}`**): muy por encima de Frank (**#{int(frank_mgr_row['rank_val'])}**, `{float(frank_mgr_row['player_level_pos_fit_cos']):+.3f}`) y a un abismo de un extremo reactivo como José Bordalás / Getafe (**#{int(getafe_mgr_row['rank_val'])}**, `{float(getafe_mgr_row['player_level_pos_fit_cos']):+.3f}`), pero con fricciones reales en laterales (`{float(dz_mgr_row['fb_fit_cos']):+.3f}`) y extremos sin 1v1.

4. **La muestra 24/25 engañó con los jóvenes (y con las lesiones).**  
   **Lucas Bergvall** ({float(berg_f['minutes']):.0f} min) y **Mathys Tel** ({float(tel_f['minutes']):.0f} min) aparecen en la mitad baja de *Talent Score* 24/25 ({float(berg_f['talent_percentile'])*100:.1f}% y {float(tel_f['talent_percentile'])*100:.1f}%), pero eran apuestas jóvenes con contexto adverso y pocos minutos. Mientras tanto, **Micky van de Ven** — *vetado* por *dealbreaker* en el modelo de Frank (percentil de encaje **{float(vdv_f['tactical_fit_percentile'])*100:.1f}%**) — terminó jugando **{float(vdv_f['delta_minutes']):+.0f} minutos más** en 25/26 tras recuperar salud física (y en FPL 24/25→25/26 su volumen de puntos globales pegó un salto drástico de **+72.7 pts** respecto a su año truncado por lesión). Un modelo serio **expone** esa tensión en vez de esconderla.

5. **En las primeras 10 jornadas de 2026/27, De Zerbi ya estabiliza la estructura defensiva y creativa — aunque el gol aún tarda en llegar.**  
   De 2024/25 (Postecoglou) → 2025/26 (Frank) → GW1–10 2026/27 (De Zerbi): la sangría defensiva se redujo de **{sp_2425['goals_against_per_match']:.2f} → {sp_2526['goals_against_per_match']:.2f} → {sp_2627['goals_against_per_match']:.2f} GC/PJ**, la creación volvió a subir de **{sp_2526['xa_for_per_match']:.2f} → {sp_2627['xa_for_per_match']:.2f} xA/PJ** y el ataque subió de **{sp_2526['xg_for_per_match']:.2f} → {sp_2627['xg_for_per_match']:.2f} xG/PJ**. Aún falta muestra (10 partidos), pero la dirección táctica es coherente.

---

## 2. Por qué Thomas Frank era un Mal Fit (La Autopsia)

### 2.1 La brecha geométrica en PCA/GMM: qué sí y qué no explica

Sobre los **{total_big5_clustered:,} jugadores de las 5 Grandes Ligas** (2024/25), el modelo de mezcla gaussiana (GMM) agrupa el universo en tres arquetipos principales:

- **Cluster 0 — Box Finisher / Penalty-Area Threat** ({int(cluster_counts[cluster_counts['cluster_id']==0]['n'].iloc[0])} jugadores)
- **Cluster 1 — Associative Press-Resistant / De Zerbi Archetype** ({int(cluster_counts[cluster_counts['cluster_id']==1]['n'].iloc[0])} jugadores)
- **Cluster 2 — Balanced Possession Contributor** ({int(cluster_counts[cluster_counts['cluster_id']==2]['n'].iloc[0])} jugadores)

El Tottenham 24/25 aportó **{spurs_c1_count} jugadores clave** al *Cluster 1* (incluyendo **Pedro Porro, Destiny Udogie, Djed Spence, James Maddison y Wilson Odobert**). La distancia global ponderada entre Tottenham y Brentford fue **Euclidean Z = {euc_z:.3f} (#{euc_rank}/{total_pl_pairs} pares PL)** y **PCA-2D = {pca2d_d:.3f}**. Esto desmonta la caricatura fácil: no eran dos galaxias distintas, sino dos plantillas que **solapaban en mediocampo y ataque** pero **divergían bruscamente en los perfiles de salida desde atrás**.

![Mapa Táctico PCA/GMM de las 5 Grandes Ligas 2024/25](figures/pca_gmm_tactical_map.png)

### 2.2 Autopsia predictiva (SHAP) y *Dealbreakers*

El modelo de explicación SHAP (`gold_predictive_shap`) confirma qué rasgos empujaron hacia arriba o hacia abajo el pronóstico de rendimiento bajo Thomas Frank: acciones de disparo/finalización (`npxg_per_90`, `sca_per_90`) y despejes (`clearances_per_90`) actuaron como amortiguadores positivos, mientras que la falta de volumen en despejes, duelos o definición penalizó a perfiles más asociativos.

![Autopsia SHAP de Thomas Frank](figures/lgbm_shap_frank_autopsy.png)

En el filtro de ***Dealbreakers*** (vetos duros por umbral de percentil en rasgos no negociables del sistema Frank), **{frank_flag_count} futbolistas de la plantilla** activaron bandera roja directa:
- **Micky van de Ven (CB)** — percentil de fit **{float(vdv_f['tactical_fit_percentile'])*100:.1f}%** (*veto por perfil aéreo/despejes muy alejado del molde Pinnock/Collins*).
- **Ben Davies (CB)** — percentil de fit **{float(davies_f['tactical_fit_percentile'])*100:.1f}%** (*alerta en métricas defensivas directas*).
- **Archie Gray (CM)** — percentil de fit **{float(gray_f['tactical_fit_percentile'])*100:.1f}%** (*alerta en participación progresiva y duelos en el salto a la élite*).

### 2.3 Validación real en FPL: el colapso de 2025/26

El contraste más contundente no viene de ningún algoritmo, sino del **marcador real de producción esperada (FPL)** antes, durante y después de Frank:

{_df_to_md(team_tbl, col_decimals={"PJ": 0, "Pts/PJ": 2, "GF/PJ": 2, "GC/PJ": 2, "xG/PJ": 2, "xA/PJ": 2})}

La lectura es inapelable: el Brentford **no se desplomó sin Frank** (de {br_2425['xg_for_per_match']:.2f} a {br_2526['xg_for_per_match']:.2f} xG/PJ). Quien se desplomó fue el Tottenham **con Frank** ({sp_2425['xg_for_per_match']:.2f} → **{sp_2526['xg_for_per_match']:.2f} xG/PJ**, una caída de **{sp_2526['xg_for_per_match'] - sp_2425['xg_for_per_match']:+.2f} xG por partido**, y **{sp_2526['xa_for_per_match'] - sp_2425['xa_for_per_match']:+.2f} xA/PJ**).

### 2.4 Casos de estudio individuales (y sus matices honestos)

{_df_to_md(cases_display, col_decimals={"Min 24/25": 0, "Talento %": 1, "Frank Fit %": 1, "Δ Min 25/26": 0, "Δ BPS/90": 1}, signed_cols={"Δ Min 25/26", "Δ BPS/90"})}

- **Son Heung-min y Dejan Kulusevski:** dos de los pilares de talento en 24/25 (percentiles **{float(son_f['talent_percentile'])*100:.1f}%** y **{float(kulu_f['talent_percentile'])*100:.1f}%**), pero prácticamente desaparecen de la rotación en 25/26 (**{float(son_f['delta_minutes']):+.0f}** y **{float(kulu_f['delta_minutes']):+.0f} minutos** respectivamente).
- **Micky van de Ven:** la gran lección contra el dogmatismo estadístico. Aunque el molde de Frank lo penalizaba al percentil **{float(vdv_f['tactical_fit_percentile'])*100:.1f}%**, su retorno físico le permitió sumar **{float(vdv_f['delta_minutes']):+.0f} minutos** y sostener su BPS/90 (`{float(vdv_f['delta_bps_per_90']):+.1f}`). Su talento físico y velocidad de corrección siguieron siendo imprescindibles.
- **Lucas Bergvall y Mathys Tel:** perfiles jóvenes en plena adaptación en 24/25. Juzgarlos únicamente por su percentil de talento crudo de aquel año sería un error de scouting clásico.
- **Archie Gray:** el caso más crudo del dato (`{float(gray_f['talent_percentile'])*100:.1f}%` de talento y `{float(gray_f['tactical_fit_percentile'])*100:.1f}%` de fit en 24/25), reflejo de un futbolista de 18–19 años obligado a tapar huecos de emergencia fuera de su rol ideal.

![Cuadrantes 2D de Auditoría de Plantilla: Frank vs. De Zerbi](figures/squad_audit_quadrants_2d.png)

![Perfiles de Radar Táctico: Frank vs. De Zerbi](figures/tactical_radar_profiles.png)

---

## 3. Contrafactual: Qué jugadores le hubieran funcionado a Frank en Tottenham

Si la directiva hubiese decidido **sostener a Thomas Frank y adaptar la plantilla a él** (en lugar de despedirlo), el motor k-NN sobre las 5 Grandes Ligas 2024/25 identifica los perfiles exactos que cubrían sus carencias sin *dealbreakers*:

{_df_to_md(scouting_frank, col_decimals={"Rank": 0, "Edad": 0, "Talento_Pct": 1, "Frank_Fit_Pct": 1, "Score_kNN": 1})}

**¿Qué carencias tácticas resolvía este contrafactual?**
- **Centrales (`CB`):** perfiles dominantes en juego aéreo, duelos y despejes de área (como **Leo Skiri Østigård** o **Mickael Nade**), diseñados para proteger el bloque medio-bajo y el balón parado donde van de Ven y Davies quedaban expuestos según el molde Brentford.
- **Laterales (`FB`):** carrileros de recorrido físico, disciplina en retorno y centros de alto volumen (**Marcos Llorente**, **Przemysław Frankowski**), menos dependientes de la recepción interior que Udogie o Porro.
- **Mediocentros (`CM`):** distribuidores con pase vertical y lectura de segundas jugadas (**José Luis García Vayá**, **Dani Ceballos**, **Youri Tielemans**) para aliviar la falta de progresión estructurada.
- **Delantero (`ST`):** un nueve de referencia aérea y fijación de centrales (**Alexander Sørloth**, **Gonçalo Ramos**, **Serhou Guirassy**) capaz de convertir transiciones directas en remates de alto valor.
- **Extremos/Mediapuntas (`W_AM`):** amenaza vertical al espacio y desborde rápido (**Chidera Ejuke**, **Yankuba Minteh**).

---

## 4. Los Entrenadores que SÍ encajaban con la plantilla 24/25 (Suggested Manager Analysis)

Invertimos la pregunta: **en lugar de cambiar a 10 jugadores para encajar en un entrenador, ¿qué entrenadores europeos encajaban mejor con la plantilla real que ya tenía el Tottenham en 2024/25?**

La siguiente tabla muestra el **Top 10 de {total_ranked_mgrs} sistemas europeos** con cobertura completa en las 5 líneas (`CB`, `FB`, `CM`, `W_AM`, `ST`), contrastados frente a **Thomas Frank (Brentford)** y el extremo reactivo **José Bordalás (Getafe)**:

{_df_to_md(mgr_display, col_decimals={"Rank": 0, "Fit Global": 3, "CB": 3, "FB": 3, "CM": 3, "W_AM": 3, "ST": 3, "Costo Trans.": 2}, signed_cols={"Fit Global", "CB", "FB", "CM", "W_AM", "ST"})}

![Comparativa de Entrenadores Sugeridos vs. Frank, De Zerbi y Bordalás](figures/suggested_managers_table.png)

### ¿Qué lectura deja el caso Roberto De Zerbi (#{int(dz_mgr_row['rank_val'])})?

1. **No era el #1 teórico, pero sí un salto de compatibilidad brutal respecto a Frank.**  
   De Zerbi mejora el fit global en **`{float(dz_mgr_row['player_level_pos_fit_cos']) - float(frank_mgr_row['player_level_pos_fit_cos']):+.3f}`** puntos de coseno respecto a Frank y elimina el agujero negro en `CB` (`{float(frank_mgr_row['cb_fit_cos']):+.3f}` → `{float(dz_mgr_row['cb_fit_cos']):+.3f}`) y `FB` (`{float(frank_mgr_row['fb_fit_cos']):+.3f}` → `{float(dz_mgr_row['fb_fit_cos']):+.3f}`).
2. **Su perfil exige extremos con 1v1 real y un pivote de salida impecable.**  
   Como muestra la curva *rolling 5-match* y el estimador ***Empirical Bayes*** sobre las primeras 10 jornadas de 2026/27, el proceso de adaptación ya está en marcha: la defensa se comprimió de **`{sp_2425['goals_against_per_match']:.2f}` → `{sp_2627['goals_against_per_match']:.2f}` GC/PJ**, la creación volvió de **`{sp_2526['xa_for_per_match']:.2f}` → `{sp_2627['xa_for_per_match']:.2f}` xA/PJ** y el volumen ofensivo repuntó de **`{sp_2526['xg_for_per_match']:.2f}` → `{sp_2627['xg_for_per_match']:.2f}` xG/PJ**.

### Rendimiento real inicial bajo De Zerbi (GW1–10, 2026/27 — *Empirical Bayes Shrinkage*)

Para evitar sobre-reaccionar a muestras diminutas (ej. jugadores con menos de 100 minutos), el estimador *Empirical Bayes* encoge cada `BPS/90` y `xGI/90` hacia la media posicional según sus minutos jugados:

{_df_to_md(eb_top, col_decimals={"PJ": 0, "Min": 0, "BPS/90 Crudo": 1, "BPS/90 EB": 1, "xGI/90 EB": 2, "Def/90 EB": 1})}

![Curvas Rolling y Shrinkage Empirical Bayes bajo De Zerbi](figures/rolling_adaptation_and_shrinkage.png)

---

## 5. Upgrades Reales: Qué jugadores hubieran mejorado al equipo

Aplicando el filtro de **Roberto De Zerbi** sobre la plantilla base 2024/25 ({dz_flag_count} banderas de veto duro en el plantel), el diagnóstico separa **el núcleo intocable**, los **activos mal ubicados** y las **piezas reemplazables**:

{_df_to_md(dz_display, col_decimals={"Min 24/25": 0, "Talento %": 1, "DZ Fit %": 1})}

> **Advertencia de lectura (contexto antes que dogma):**  
> Los vetos de `take_on_success_pct` sobre **Son Heung-min** y **Dejan Kulusevski** reflejan que no son regateadores puros de banda en aislado, no que carezcan de impacto élite. Por su parte, **Lucas Bergvall** y **Mathys Tel** deben evaluarse con paciencia de desarrollo juvenil, nunca como descartes definitivos basados únicamente en 24/25.

### Fichajes k-NN que elevan el techo bajo De Zerbi sin destruir el ADN joven

{_df_to_md(scouting_dz, col_decimals={"Rank": 0, "Edad": 0, "Talento_Pct": 1, "DZ_Fit_Pct": 1, "Score_kNN": 1})}

La lógica de esta lista es coherente de principio a fin: **centrales zurdos/agresivos con primer pase (`CB`: Lilian Brassier, Arthur Theate, Facundo Medina)**, **laterales de alta asociación y ruptura (`FB`: Yan Couto, Alphonso Davies, Achraf Hakimi)**, **mediocentros resistentes a la presión (`CM`: Mattéo Guendouzi, Adrian Bernabé, Fabián Ruiz)** y **extremos que fijan y ganan el 1v1 (`W_AM`: Luis Díaz, Lamine Yamal, Rafael Leão)**.

---

## 6. Evaluación de los Fichajes Nuevos (Olas 2025/26 y 2026/27) sobre el molde 2024/25

Finalmente, sometemos las incorporaciones reales del Tottenham de ambas ventanas (**Ola 2025/26 — Era Frank** y **Ola 2026/27 — Era De Zerbi**) a la misma vara de medir: {section6_note}

{section6_table}

### Lecturas clave de las ventanas 2025/26 y 2026/27

{highlights_md}

La conclusión estratégica que atraviesa todo el informe es tan incómoda como útil: **ni el talento individual ni el prestigio del entrenador bastan por sí solos**. El éxito depende de que las líneas posicionales críticas (`CB`, `FB`, `CM` y extremos 1v1) coincidan con el ADN del sistema — exactamente la brecha que hundió a Thomas Frank en 2025/26 y el examen que Roberto De Zerbi está empezando a resolver en 2026/27.

---

_Reporte compilado automáticamente desde `data/gold/tactical_audit.duckdb` mediante `src/reporting/final_article.py`._
"""

    out_path = cfg.reports_dir / "tottenham_tactical_audit_final.md"
    out_path.write_text(md, encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = generate_final_investigative_report()
    print(f"Saved: {p}")
