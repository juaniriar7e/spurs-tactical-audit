-- =============================================================================
-- sql/gold_metrics.sql
-- Capa Gold (DuckDB SQL-first, 100% guiada por tablas cfg_* desde YAML):
--   1. Z-scores posicionales y percentiles (Window Functions) en las 5 grandes ligas
--   2. Talent Score (Calidad Intrínseca, Eje Y) + Quality Floor (Top 25%)
--   3. Tactical Fit Score (Eje X: Weighted Z + Cosine Similarity) para Frank y De Zerbi
--   4. Reglas de Veto (Dealbreakers - Hard Constraints en SQL)
--   5. Evaluación partido a partido + Medias móviles de 5 partidos (Rolling 5-match)
-- =============================================================================

-- =============================================================================
-- 1. FILTRO DE MUESTRA DE TEMPORADA Y DESPIVOTE DE MÉTRICAS (5 GRANDES LIGAS)
-- =============================================================================
CREATE OR REPLACE TABLE gold_season_eligible AS
SELECT s.*
FROM silver_season_totals s
CROSS JOIN cfg_thresholds t
WHERE s.minutes >= t.min_minutes_season;

CREATE OR REPLACE TABLE gold_season_metric_long AS
WITH unpivoted AS (
    SELECT
        player_id,
        player_name,
        canonical_name,
        team,
        league,
        season,
        pos_group,
        age,
        minutes,
        era_manager,
        era_label,
        era_role,
        metric_name,
        metric_value
    -- Alcance dual: el contrato táctico completo solo se evalúa en temporadas 'full_contract'
    FROM (
        SELECT * FROM gold_season_eligible
        WHERE season IN (SELECT season FROM cfg_analysis_scope WHERE scope = 'full_contract')
    )
    UNPIVOT INCLUDE NULLS (
        metric_value FOR metric_name IN (
            pass_cmp_pct,
            short_pass_cmp_pct,
            short_pass_pct,
            long_pass_pct_of_total,
            tackles_won_pct,
            aerial_duels_won_pct,
            take_on_success_pct,
            mid_3rd_touches_pct,
            progressive_passes_per_100_touches,
            progressive_carries_per_100_touches,
            sca_per_100_touches,
            miscontrols_dispossessed_per_100_touches,
            npxg_per_100_touches,
            short_pass_att_per_100_touches,
            crosses_per_100_touches,
            npxg_per_shot,
            npxg_per_90,
            xg_buildup_per_90,
            xg_chain_per_90,
            passes_into_final_third_per_90,
            sca_per_90,
            progressive_passes_per_90,
            progressive_carries_per_90,
            progressive_passes_received_per_90,
            clearances_per_90,
            long_pass_att_per_90,
            def_3rd_tackles_per_90,
            att_3rd_tackles_per_90,
            defensive_actions_per_90,
            crosses_into_pa_per_90,
            sca_live_pass_per_90,
            sca_dead_ball_per_90,
            touches_att_pen_per_90
        )
    )
),
imputed AS (
    SELECT
        u.*,
        COALESCE(
            u.metric_value,
            AVG(u.metric_value) OVER (PARTITION BY u.season, u.pos_group, u.metric_name)
        ) AS metric_value_clean
    FROM unpivoted u
),
stats AS (
    SELECT
        i.*,
        AVG(i.metric_value_clean) OVER (PARTITION BY i.season, i.pos_group, i.metric_name) AS pos_mean,
        STDDEV_POP(i.metric_value_clean) OVER (PARTITION BY i.season, i.pos_group, i.metric_name) AS pos_std,
        -- NULL (métrica no publicada esa temporada) => percentil NULL: la regla de veto queda
        -- "no evaluable" en vez de disparar con percentil 0 para toda la posición.
        CASE WHEN i.metric_value_clean IS NULL THEN NULL ELSE PERCENT_RANK() OVER (
            PARTITION BY i.season, i.pos_group, i.metric_name, (i.metric_value_clean IS NULL)
            ORDER BY i.metric_value_clean ASC
        ) END AS metric_percentile
    FROM imputed i
)
SELECT
    player_id,
    player_name,
    canonical_name,
    team,
    league,
    season,
    pos_group,
    age,
    minutes,
    era_manager,
    era_label,
    era_role,
    metric_name,
    metric_value_clean AS metric_value,
    pos_mean,
    pos_std,
    (metric_value_clean - pos_mean) / NULLIF(pos_std, 0) AS z_score,
    GREATEST(-3.5, LEAST(3.5, COALESCE((metric_value_clean - pos_mean) / NULLIF(pos_std, 0), 0.0))) AS z_score_clipped,
    metric_percentile
FROM stats;

-- Benchmarks posicionales de las 5 grandes ligas (para normalizar match_logs a la misma escala)
CREATE OR REPLACE TABLE gold_positional_benchmarks AS
SELECT
    pos_group,
    metric_name,
    AVG(metric_value) AS ref_mean,
    STDDEV_POP(metric_value) AS ref_std
FROM gold_season_metric_long
GROUP BY 1, 2;

-- =============================================================================
-- 2. TALENT SCORE (CALIDAD INTRÍNSECA - EJE Y) + QUALITY FLOOR (TOP 25%)
-- =============================================================================
CREATE OR REPLACE TABLE gold_season_talent AS
WITH raw_talent AS (
    SELECT
        m.player_id,
        m.player_name,
        m.canonical_name,
        m.team,
        m.league,
        m.season,
        m.pos_group,
        m.age,
        m.minutes,
        m.era_manager,
        m.era_label,
        m.era_role,
        SUM(m.z_score_clipped * w.weight) / NULLIF(SUM(ABS(w.weight)), 0) AS talent_score
    FROM gold_season_metric_long m
    INNER JOIN cfg_talent_weights w
        ON m.pos_group = w.pos_group
       AND m.metric_name = w.metric_name
    GROUP BY 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12
),
ranked AS (
    SELECT
        r.*,
        PERCENT_RANK() OVER (
            PARTITION BY r.season, r.pos_group
            ORDER BY r.talent_score ASC
        ) AS talent_percentile
    FROM raw_talent r
)
SELECT
    r.*,
    CASE WHEN r.talent_percentile >= t.quality_floor_percentile THEN TRUE ELSE FALSE END AS passes_quality_floor
FROM ranked r
CROSS JOIN cfg_thresholds t;

-- =============================================================================
-- 3. TACTICAL FIT SCORE (EJE X: FRANK vs. DE ZERBI)
-- =============================================================================
CREATE OR REPLACE TABLE gold_season_tactical_fit AS
WITH fit_raw AS (
    SELECT
        m.player_id,
        m.player_name,
        m.team,
        m.league,
        m.season,
        m.pos_group,
        w.manager,
        SUM(m.z_score_clipped * w.weight) / NULLIF(SUM(ABS(w.weight)), 0) AS tactical_fit_z,
        -- Similitud de coseno directa entre vector Z del jugador y vector de pesos del entrenador
        SUM(m.z_score_clipped * w.weight) / NULLIF(
            SQRT(SUM(m.z_score_clipped * m.z_score_clipped)) * SQRT(SUM(w.weight * w.weight)),
            0
        ) AS tactical_fit_cosine
    FROM gold_season_metric_long m
    INNER JOIN cfg_tactical_weights w
        ON m.pos_group = w.pos_group
       AND m.metric_name = w.metric_name
    GROUP BY 1, 2, 3, 4, 5, 6, 7
)
SELECT
    f.*,
    PERCENT_RANK() OVER (
        PARTITION BY f.season, f.pos_group, f.manager
        ORDER BY f.tactical_fit_z ASC
    ) AS tactical_fit_percentile,
    -- Escala [0, 1] de la similitud de coseno para comparación directa con fit_quadrant_cutoff
    (COALESCE(f.tactical_fit_cosine, 0.0) + 1.0) / 2.0 AS tactical_fit_cosine_01
FROM fit_raw f;

-- =============================================================================
-- 4. REGLAS DE VETO (DEALBREAKERS - HARD CONSTRAINTS EN SQL)
-- =============================================================================
CREATE OR REPLACE TABLE gold_dealbreakers AS
SELECT
    m.player_id,
    m.player_name,
    m.team,
    m.league,
    m.season,
    m.pos_group,
    d.manager,
    d.metric_name,
    m.metric_value,
    m.metric_percentile,
    d.operator,
    d.percentile_threshold,
    d.reason
FROM gold_season_metric_long m
INNER JOIN cfg_dealbreakers d
    ON m.pos_group = d.pos_group
   AND m.metric_name = d.metric_name
WHERE (d.operator = '<' AND m.metric_percentile < d.percentile_threshold)
   OR (d.operator = '>' AND m.metric_percentile > d.percentile_threshold);

-- =============================================================================
-- 5. TABLA MAESTRA GOLD DE SQUAD AUDIT & SCOUTING (TEMPORADA)
-- =============================================================================
CREATE OR REPLACE TABLE gold_player_fit_scores AS
WITH veto_agg AS (
    SELECT
        player_id,
        team,
        season,
        manager,
        COUNT(*) AS veto_count,
        STRING_AGG(metric_name || ': ' || reason, ' | ' ORDER BY metric_name) AS veto_reasons
    FROM gold_dealbreakers
    GROUP BY 1, 2, 3, 4
)
SELECT
    tl.player_id,
    tl.player_name,
    tl.canonical_name,
    tl.team,
    tl.league,
    tl.season,
    tl.pos_group,
    tl.age,
    tl.minutes,
    tl.era_manager,
    tl.era_label,
    tl.era_role,
    tf.manager AS target_manager,
    tl.talent_score,
    tl.talent_percentile,
    tl.passes_quality_floor,
    tf.tactical_fit_z,
    tf.tactical_fit_cosine,
    tf.tactical_fit_cosine_01,
    tf.tactical_fit_percentile,
    COALESCE(v.veto_count, 0) > 0 AS is_vetoed,
    COALESCE(v.veto_count, 0) AS veto_count,
    COALESCE(v.veto_reasons, '') AS veto_reasons,
    CASE
        WHEN COALESCE(v.veto_count, 0) > 0 THEN 'VETOED_DEALBREAKER'
        WHEN tl.talent_percentile >= th.fit_quadrant_cutoff AND tf.tactical_fit_percentile >= th.fit_quadrant_cutoff
            THEN 'Q1_CORE_PERFECT_FIT'
        WHEN tl.talent_percentile >= th.fit_quadrant_cutoff AND tf.tactical_fit_percentile < th.fit_quadrant_cutoff
            THEN 'Q2_HIGH_TALENT_MISMATCH'
        WHEN tl.talent_percentile < th.fit_quadrant_cutoff AND tf.tactical_fit_percentile >= th.fit_quadrant_cutoff
            THEN 'Q4_SYSTEM_ROLE_PLAYER'
        ELSE 'Q3_SELL_DISQUALIFY'
    END AS audit_quadrant
FROM gold_season_talent tl
INNER JOIN gold_season_tactical_fit tf
    ON tl.player_id = tf.player_id
   AND tl.team = tf.team
   AND tl.season = tf.season
   AND tl.pos_group = tf.pos_group
LEFT JOIN veto_agg v
    ON tl.player_id = v.player_id
   AND tl.team = v.team
   AND tl.season = v.season
   AND tf.manager = v.manager
CROSS JOIN cfg_thresholds th;

-- =============================================================================
-- 6. MATCH-LEVEL SCORING & 5-MATCH ROLLING AVERAGES (SPURS & BRENTFORD)
-- =============================================================================
CREATE OR REPLACE TABLE gold_match_eligible AS
SELECT m.*
FROM silver_match_logs m
CROSS JOIN cfg_thresholds t
WHERE m.minutes >= t.min_minutes_match_log;

CREATE OR REPLACE TABLE gold_match_metric_long AS
WITH unpivoted AS (
    SELECT
        match_id,
        match_date,
        matchweek,
        player_id,
        player_name,
        team,
        opponent,
        venue,
        is_home,
        formation,
        season,
        pos_group,
        minutes,
        era_manager,
        era_label,
        era_role,
        match_xg_diff,
        match_performance_rating,
        metric_name,
        metric_value
    FROM gold_match_eligible
    UNPIVOT INCLUDE NULLS (
        metric_value FOR metric_name IN (
            pass_cmp_pct,
            short_pass_cmp_pct,
            short_pass_pct,
            long_pass_pct_of_total,
            tackles_won_pct,
            aerial_duels_won_pct,
            take_on_success_pct,
            mid_3rd_touches_pct,
            progressive_passes_per_100_touches,
            progressive_carries_per_100_touches,
            sca_per_100_touches,
            miscontrols_dispossessed_per_100_touches,
            npxg_per_100_touches,
            short_pass_att_per_100_touches,
            crosses_per_100_touches,
            npxg_per_shot,
            npxg_per_90,
            xg_buildup_per_90,
            xg_chain_per_90,
            passes_into_final_third_per_90,
            sca_per_90,
            progressive_passes_per_90,
            progressive_carries_per_90,
            progressive_passes_received_per_90,
            clearances_per_90,
            long_pass_att_per_90,
            def_3rd_tackles_per_90,
            att_3rd_tackles_per_90,
            defensive_actions_per_90,
            crosses_into_pa_per_90,
            sca_live_pass_per_90,
            sca_dead_ball_per_90,
            touches_att_pen_per_90
        )
    )
)
SELECT
    u.match_id,
    u.match_date,
    u.matchweek,
    u.player_id,
    u.player_name,
    u.team,
    u.opponent,
    u.venue,
    u.is_home,
    u.formation,
    u.season,
    u.pos_group,
    u.minutes,
    u.era_manager,
    u.era_label,
    u.era_role,
    u.match_xg_diff,
    u.match_performance_rating,
    u.metric_name,
    COALESCE(u.metric_value, b.ref_mean) AS metric_value,
    GREATEST(
        -3.5,
        LEAST(
            3.5,
            COALESCE((COALESCE(u.metric_value, b.ref_mean) - b.ref_mean) / NULLIF(b.ref_std, 0), 0.0)
        )
    ) AS z_score_clipped
FROM unpivoted u
LEFT JOIN gold_positional_benchmarks b
    ON u.pos_group = b.pos_group
   AND u.metric_name = b.metric_name;

CREATE OR REPLACE TABLE gold_match_scores AS
WITH match_talent AS (
    SELECT
        m.match_id,
        m.player_id,
        SUM(m.z_score_clipped * w.weight) / NULLIF(SUM(ABS(w.weight)), 0) AS talent_score_match
    FROM gold_match_metric_long m
    INNER JOIN cfg_talent_weights w
        ON m.pos_group = w.pos_group
       AND m.metric_name = w.metric_name
    GROUP BY 1, 2
),
match_fit AS (
    SELECT
        sub.match_id,
        sub.player_id,
        MAX(CASE WHEN sub.manager = 'thomas_frank' THEN sub.fit_z END) AS frank_fit_z_match,
        MAX(CASE WHEN sub.manager = 'roberto_de_zerbi' THEN sub.fit_z END) AS de_zerbi_fit_z_match
    FROM (
        SELECT
            m.match_id,
            m.player_id,
            w.manager,
            SUM(m.z_score_clipped * w.weight) / NULLIF(SUM(ABS(w.weight)), 0) AS fit_z
        FROM gold_match_metric_long m
        INNER JOIN cfg_tactical_weights w
            ON m.pos_group = w.pos_group
           AND m.metric_name = w.metric_name
        GROUP BY 1, 2, 3
    ) sub
    GROUP BY 1, 2
)
SELECT
    e.*,
    mt.talent_score_match,
    mf.frank_fit_z_match,
    mf.de_zerbi_fit_z_match
FROM gold_match_eligible e
LEFT JOIN match_talent mt
    ON e.match_id = mt.match_id AND e.player_id = mt.player_id
LEFT JOIN match_fit mf
    ON e.match_id = mf.match_id AND e.player_id = mf.player_id;

-- Medias móviles de 5 partidos (Player-level & Team-level para la curva de adaptación)
CREATE OR REPLACE TABLE gold_match_rolling AS
SELECT
    match_id,
    match_date,
    matchweek,
    player_id,
    player_name,
    team,
    opponent,
    venue,
    formation,
    season,
    pos_group,
    minutes,
    era_manager,
    era_label,
    era_role,
    talent_score_match,
    frank_fit_z_match,
    de_zerbi_fit_z_match,
    match_performance_rating,
    match_xg_diff,
    xg_buildup_per_90,
    short_pass_cmp_pct,
    progressive_passes_per_100_touches,
    progressive_carries_per_100_touches,
    ROW_NUMBER() OVER (PARTITION BY player_id, team, season ORDER BY match_date, match_id) AS player_match_seq,
    AVG(talent_score_match) OVER (
        PARTITION BY player_id, team, season
        ORDER BY match_date, match_id
        ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
    ) AS rolling_5_talent_score,
    AVG(frank_fit_z_match) OVER (
        PARTITION BY player_id, team, season
        ORDER BY match_date, match_id
        ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
    ) AS rolling_5_frank_fit,
    AVG(de_zerbi_fit_z_match) OVER (
        PARTITION BY player_id, team, season
        ORDER BY match_date, match_id
        ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
    ) AS rolling_5_de_zerbi_fit,
    AVG(match_performance_rating) OVER (
        PARTITION BY player_id, team, season
        ORDER BY match_date, match_id
        ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
    ) AS rolling_5_performance,
    AVG(xg_buildup_per_90) OVER (
        PARTITION BY player_id, team, season
        ORDER BY match_date, match_id
        ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
    ) AS rolling_5_xg_buildup,
    AVG(short_pass_cmp_pct) OVER (
        PARTITION BY player_id, team, season
        ORDER BY match_date, match_id
        ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
    ) AS rolling_5_short_pass_cmp_pct
FROM gold_match_scores;

-- Curva agregada de equipo (5-match rolling a nivel de club/era para Spurs)
CREATE OR REPLACE TABLE gold_team_match_rolling AS
WITH team_match AS (
    SELECT
        match_id,
        match_date,
        matchweek,
        team,
        opponent,
        venue,
        formation,
        season,
        era_manager,
        era_label,
        era_role,
        AVG(match_xg_diff) AS match_xg_diff,
        SUM(talent_score_match * minutes) / NULLIF(SUM(minutes), 0) AS team_talent_wavg,
        SUM(frank_fit_z_match * minutes) / NULLIF(SUM(minutes), 0) AS team_frank_fit_wavg,
        SUM(de_zerbi_fit_z_match * minutes) / NULLIF(SUM(minutes), 0) AS team_de_zerbi_fit_wavg,
        SUM(match_performance_rating * minutes) / NULLIF(SUM(minutes), 0) AS team_perf_wavg,
        SUM(xg_buildup_per_90 * minutes) / NULLIF(SUM(minutes), 0) AS team_xg_buildup_wavg,
        SUM(short_pass_cmp_pct * minutes) / NULLIF(SUM(minutes), 0) AS team_short_pass_cmp_wavg
    FROM gold_match_scores
    GROUP BY 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
)
SELECT
    tm.*,
    ROW_NUMBER() OVER (PARTITION BY team ORDER BY match_date, match_id) AS club_match_seq,
    ROW_NUMBER() OVER (PARTITION BY team, season ORDER BY match_date, match_id) AS season_match_seq,
    AVG(team_frank_fit_wavg) OVER (
        PARTITION BY team, season
        ORDER BY match_date, match_id
        ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
    ) AS rolling_5_team_frank_fit,
    AVG(team_de_zerbi_fit_wavg) OVER (
        PARTITION BY team, season
        ORDER BY match_date, match_id
        ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
    ) AS rolling_5_team_de_zerbi_fit,
    AVG(team_perf_wavg) OVER (
        PARTITION BY team, season
        ORDER BY match_date, match_id
        ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
    ) AS rolling_5_team_perf,
    AVG(match_xg_diff) OVER (
        PARTITION BY team, season
        ORDER BY match_date, match_id
        ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
    ) AS rolling_5_xg_diff
FROM team_match tm;
