-- =============================================================================
-- sql/silver_clean.sql
-- Capa Silver (DuckDB SQL-first):
--   1. Normalización de nombres y Entity Resolution FBref <-> Understat
--   2. Mapeo posicional a las 5 categorías del contrato (CB, FB, CM, W_AM, ST)
--   3. Cálculo de tasas per 90, per 100 touches y porcentajes de eficiencia
--   4. Unión de metadatos de eras tácticas (Postecoglou / Frank / De Zerbi)
-- =============================================================================

-- Macro reutilizable para normalizar nombres de jugadores (transliteración nórdica/turca/eslava + ASCII)
CREATE OR REPLACE MACRO norm_player_name(raw_name) AS (
    TRIM(
        REGEXP_REPLACE(
            REGEXP_REPLACE(
                STRIP_ACCENTS(
                    REPLACE(
                        REPLACE(
                            REPLACE(
                                REPLACE(
                                    REPLACE(
                                        REPLACE(
                                            LOWER(COALESCE(raw_name, '')),
                                            'ø', 'o'
                                        ),
                                        'ı', 'i'
                                    ),
                                    'ł', 'l'
                                ),
                                'đ', 'd'
                            ),
                            'ß', 'ss'
                        ),
                        'æ', 'ae'
                    )
                ),
                '[^a-z0-9 ]',
                ' ',
                'g'
            ),
            '\s+',
            ' ',
            'g'
        )
    )
);

-- =============================================================================
-- 1. SILVER SEASON TOTALS (5 Grandes Ligas Europeas: FBref + Understat)
-- =============================================================================
CREATE OR REPLACE TABLE silver_season_totals AS
WITH fbref_norm AS (
    SELECT
        f.* REPLACE (COALESCE(ta.canonical_team, f.team) AS team),
        COALESCE(ea.canonical_name, norm_player_name(f.player_name)) AS canonical_name,
        UPPER(TRIM(SPLIT_PART(COALESCE(f.pos_raw, 'CM'), ',', 1))) AS first_pos,
        UPPER(TRIM(SPLIT_PART(COALESCE(f.pos_raw, ''), ',', 2))) AS second_pos,
        COALESCE(pm.pos_group, 'CM') AS base_pos_group,
        po.pos_group AS override_pos_group
    FROM bronze_fbref_season_totals f
    LEFT JOIN cfg_entity_aliases ea
        ON norm_player_name(f.player_name) = ea.raw_name
    LEFT JOIN cfg_team_aliases ta
        ON LOWER(TRIM(f.team)) = ta.raw_team
    LEFT JOIN cfg_position_map pm
        ON UPPER(TRIM(SPLIT_PART(COALESCE(f.pos_raw, 'CM'), ',', 1))) = pm.raw_pos
    LEFT JOIN cfg_position_overrides po
        ON norm_player_name(f.player_name) = norm_player_name(po.override_name)
    -- Porteros fuera del análisis de campo
    WHERE UPPER(TRIM(SPLIT_PART(COALESCE(f.pos_raw, 'CM'), ',', 1))) NOT IN (SELECT pos FROM cfg_excluded_positions)
),
understat_norm AS (
    SELECT
        COALESCE(ea.canonical_name, norm_player_name(u.player_name)) AS canonical_name,
        u.team AS understat_team,
        u.season,
        SUM(COALESCE(u.npxg, 0.0)) AS npxg,
        SUM(COALESCE(u.xg, 0.0)) AS xg,
        SUM(COALESCE(u.xa, 0.0)) AS xa,
        SUM(COALESCE(u.xg_chain, 0.0)) AS xg_chain,
        SUM(COALESCE(u.xg_buildup, 0.0)) AS xg_buildup,
        SUM(COALESCE(u.shots, 0)) AS understat_shots
    FROM bronze_understat_season_totals u
    LEFT JOIN cfg_entity_aliases ea
        ON norm_player_name(u.player_name) = ea.raw_name
    GROUP BY 1, 2, 3
),
joined AS (
    SELECT
        f.player_id,
        f.player_name,
        f.canonical_name,
        f.team,
        f.league,
        f.season,
        f.pos_raw,
        f.first_pos,
        f.second_pos,
        f.base_pos_group,
        f.override_pos_group,
        CAST(f.age AS DOUBLE) AS age,
        CAST(f.minutes AS DOUBLE) AS minutes,
        CAST(f.touches AS DOUBLE) AS touches,
        CAST(f.touches_mid_3rd AS DOUBLE) AS touches_mid_3rd,
        CAST(f.touches_att_pen AS DOUBLE) AS touches_att_pen,
        CAST(f.pass_cmp AS DOUBLE) AS pass_cmp,
        CAST(f.pass_att AS DOUBLE) AS pass_att,
        CAST(f.short_pass_cmp AS DOUBLE) AS short_pass_cmp,
        CAST(f.short_pass_att AS DOUBLE) AS short_pass_att,
        CAST(f.short_pass_cmp_pct_raw AS DOUBLE) AS short_pass_cmp_pct_raw,
        CAST(f.long_pass_att AS DOUBLE) AS long_pass_att,
        CAST(f.long_pass_cmp AS DOUBLE) AS long_pass_cmp,
        CAST(f.progressive_passes AS DOUBLE) AS progressive_passes,
        CAST(f.progressive_carries AS DOUBLE) AS progressive_carries,
        CAST(f.progressive_passes_received AS DOUBLE) AS progressive_passes_received,
        CAST(f.passes_into_final_third AS DOUBLE) AS passes_into_final_third,
        CAST(f.tackles AS DOUBLE) AS tackles,
        CAST(f.tackles_won AS DOUBLE) AS tackles_won,
        CAST(f.tackles_def_3rd AS DOUBLE) AS tackles_def_3rd,
        CAST(f.tackles_att_3rd AS DOUBLE) AS tackles_att_3rd,
        CAST(f.interceptions AS DOUBLE) AS interceptions,
        CAST(f.blocks AS DOUBLE) AS blocks,
        CAST(f.clearances AS DOUBLE) AS clearances,
        CAST(f.aerial_duels_won AS DOUBLE) AS aerial_duels_won,
        CAST(f.aerial_duels_lost AS DOUBLE) AS aerial_duels_lost,
        CAST(f.take_ons_att AS DOUBLE) AS take_ons_att,
        CAST(f.take_ons_won AS DOUBLE) AS take_ons_won,
        CAST(f.miscontrols AS DOUBLE) AS miscontrols,
        CAST(f.dispossessed AS DOUBLE) AS dispossessed,
        CAST(f.sca AS DOUBLE) AS sca,
        CAST(f.sca_live_pass AS DOUBLE) AS sca_live_pass,
        CAST(f.sca_dead_ball AS DOUBLE) AS sca_dead_ball,
        CAST(f.crosses AS DOUBLE) AS crosses,
        CAST(f.crosses_into_pa AS DOUBLE) AS crosses_into_pa,
        CAST(f.shots AS DOUBLE) AS shots,
        COALESCE(u.npxg, f.fbref_npxg) AS npxg,
        COALESCE(u.xg, f.fbref_npxg) AS xg,
        u.xa AS xa,
        -- Sin match en Understat => NULL (no medido), nunca 0
        u.xg_chain AS xg_chain,
        u.xg_buildup AS xg_buildup,
        COALESCE(u.understat_shots, f.shots) AS understat_shots,
        CASE WHEN u.canonical_name IS NOT NULL THEN TRUE ELSE FALSE END AS understat_matched
    FROM fbref_norm f
    LEFT JOIN understat_norm u
        ON f.canonical_name = u.canonical_name
       AND f.season = u.season
       AND (
            LOWER(f.team) = LOWER(u.understat_team)
            OR LOWER(f.team) LIKE '%' || LOWER(u.understat_team) || '%'
            OR LOWER(u.understat_team) LIKE '%' || LOWER(f.team) || '%'
       )
),
metrics AS (
SELECT
    j.player_id,
    j.player_name,
    j.canonical_name,
    j.team,
    j.league,
    j.season,
    j.pos_raw,
    j.first_pos,
    j.second_pos,
    j.base_pos_group,
    j.override_pos_group,
    90.0 * j.take_ons_att / NULLIF(j.minutes, 0) AS _takeons_90,
    90.0 * j.crosses / NULLIF(j.minutes, 0) AS _crosses_90,
    j.age,
    j.minutes,
    j.touches,
    j.shots,
    j.npxg,
    j.xg_chain,
    j.xg_buildup,
    j.understat_matched,
    me.manager AS era_manager,
    me.era_label,
    me.role AS era_role,
    -- Métricas de eficiencia y porcentajes
    100.0 * j.pass_cmp / NULLIF(j.pass_att, 0) AS pass_cmp_pct,
    -- Conteos cortos si existen; si no, % publicado por el esquema histórico 21/22–23/24
    COALESCE(100.0 * j.short_pass_cmp / NULLIF(j.short_pass_att, 0), j.short_pass_cmp_pct_raw) AS short_pass_cmp_pct,
    100.0 * j.short_pass_att / NULLIF(j.pass_att, 0) AS short_pass_pct,
    100.0 * j.long_pass_att / NULLIF(j.pass_att, 0) AS long_pass_pct_of_total,
    100.0 * j.tackles_won / NULLIF(j.tackles, 0) AS tackles_won_pct,
    100.0 * j.aerial_duels_won / NULLIF(j.aerial_duels_won + j.aerial_duels_lost, 0) AS aerial_duels_won_pct,
    100.0 * j.take_ons_won / NULLIF(j.take_ons_att, 0) AS take_on_success_pct,
    100.0 * j.touches_mid_3rd / NULLIF(j.touches, 0) AS mid_3rd_touches_pct,
    -- Métricas per 100 touches (Calidad Intrínseca independiente de volumen)
    100.0 * j.progressive_passes / NULLIF(j.touches, 0) AS progressive_passes_per_100_touches,
    100.0 * j.progressive_carries / NULLIF(j.touches, 0) AS progressive_carries_per_100_touches,
    100.0 * j.sca / NULLIF(j.touches, 0) AS sca_per_100_touches,
    100.0 * (j.miscontrols + j.dispossessed) / NULLIF(j.touches, 0) AS miscontrols_dispossessed_per_100_touches,
    100.0 * j.npxg / NULLIF(j.touches, 0) AS npxg_per_100_touches,
    100.0 * j.short_pass_att / NULLIF(j.touches, 0) AS short_pass_att_per_100_touches,
    100.0 * j.crosses / NULLIF(j.touches, 0) AS crosses_per_100_touches,
    -- Métricas por tiro y per 90
    j.npxg / NULLIF(COALESCE(NULLIF(j.shots, 0), j.understat_shots), 0) AS npxg_per_shot,
    90.0 * j.npxg / NULLIF(j.minutes, 0) AS npxg_per_90,
    90.0 * j.xg_buildup / NULLIF(j.minutes, 0) AS xg_buildup_per_90,
    90.0 * j.xg_chain / NULLIF(j.minutes, 0) AS xg_chain_per_90,
    -- Proxies nativos FBref de xGBuildup / xGChain (Understat no disponible)
    90.0 * j.passes_into_final_third / NULLIF(j.minutes, 0) AS passes_into_final_third_per_90,
    90.0 * j.sca / NULLIF(j.minutes, 0) AS sca_per_90,
    90.0 * j.progressive_passes / NULLIF(j.minutes, 0) AS progressive_passes_per_90,
    90.0 * j.progressive_carries / NULLIF(j.minutes, 0) AS progressive_carries_per_90,
    90.0 * j.progressive_passes_received / NULLIF(j.minutes, 0) AS progressive_passes_received_per_90,
    90.0 * j.clearances / NULLIF(j.minutes, 0) AS clearances_per_90,
    90.0 * j.long_pass_att / NULLIF(j.minutes, 0) AS long_pass_att_per_90,
    90.0 * j.tackles_def_3rd / NULLIF(j.minutes, 0) AS def_3rd_tackles_per_90,
    90.0 * j.tackles_att_3rd / NULLIF(j.minutes, 0) AS att_3rd_tackles_per_90,
    90.0 * (j.tackles + j.interceptions + j.blocks + j.clearances) / NULLIF(j.minutes, 0) AS defensive_actions_per_90,
    90.0 * j.crosses_into_pa / NULLIF(j.minutes, 0) AS crosses_into_pa_per_90,
    90.0 * j.sca_live_pass / NULLIF(j.minutes, 0) AS sca_live_pass_per_90,
    90.0 * j.sca_dead_ball / NULLIF(j.minutes, 0) AS sca_dead_ball_per_90,
    90.0 * j.touches_att_pen / NULLIF(j.minutes, 0) AS touches_att_pen_per_90
FROM joined j
LEFT JOIN cfg_manager_eras me
    ON j.team = me.team AND j.season = me.season
WHERE j.minutes > 0
),
-- Width score por temporada y posición FBref cruda (DF / FW): separa CB vs FB y ST vs W_AM.
-- Promedia solo los componentes disponibles en esa temporada (NULL = no medido).
width AS (
    SELECT
        m.*,
        CASE WHEN m._takeons_90 IS NULL THEN NULL ELSE PERCENT_RANK() OVER (
            PARTITION BY m.season, m.first_pos, (m._takeons_90 IS NULL) ORDER BY m._takeons_90) END AS _pr_takeons,
        CASE WHEN m._crosses_90 IS NULL THEN NULL ELSE PERCENT_RANK() OVER (
            PARTITION BY m.season, m.first_pos, (m._crosses_90 IS NULL) ORDER BY m._crosses_90) END AS _pr_crosses,
        CASE WHEN m.aerial_duels_won_pct IS NULL THEN NULL ELSE 1.0 - PERCENT_RANK() OVER (
            PARTITION BY m.season, m.first_pos, (m.aerial_duels_won_pct IS NULL) ORDER BY m.aerial_duels_won_pct) END AS _pr_low_aerial
    FROM metrics m
),
refined AS (
    SELECT
        w.*,
        COALESCE(
            (COALESCE(w._pr_takeons, 0) + COALESCE(w._pr_crosses, 0) + COALESCE(w._pr_low_aerial, 0))
            / NULLIF(
                CAST(w._pr_takeons IS NOT NULL AS INT)
                + CAST(w._pr_crosses IS NOT NULL AS INT)
                + CAST(w._pr_low_aerial IS NOT NULL AS INT),
                0
            ),
            0.5
        ) AS width_score
    FROM width w
)
SELECT
    r.* EXCLUDE (_takeons_90, _crosses_90, _pr_takeons, _pr_crosses, _pr_low_aerial, base_pos_group, override_pos_group),
    CASE
        WHEN r.override_pos_group IS NOT NULL THEN r.override_pos_group
        WHEN r.first_pos = 'DF' AND r.second_pos IN ('MF', 'FW') THEN 'FB'
        WHEN r.first_pos = 'DF' THEN CASE WHEN r.width_score >= t.df_fb_width_pct THEN 'FB' ELSE 'CB' END
        WHEN r.first_pos = 'MF' AND r.second_pos = 'FW' THEN 'W_AM'
        WHEN r.first_pos = 'MF' THEN 'CM'
        WHEN r.first_pos = 'FW' AND r.second_pos IN ('MF', 'DF') THEN 'W_AM'
        WHEN r.first_pos = 'FW' THEN CASE WHEN r.width_score >= t.fw_wam_width_pct THEN 'W_AM' ELSE 'ST' END
        ELSE r.base_pos_group
    END AS pos_group,
    CASE
        WHEN r.override_pos_group IS NOT NULL THEN 'manual_override'
        WHEN r.first_pos IN ('DF', 'MF', 'FW') THEN 'fbref_width_heuristic'
        ELSE 'position_map'
    END AS pos_group_source
FROM refined r
CROSS JOIN cfg_thresholds t;

-- =============================================================================
-- 2. SILVER MATCH LOGS (Tottenham 24/25-26/27 & Brentford 21/22-24/25)
-- =============================================================================
CREATE OR REPLACE TABLE silver_match_logs AS
WITH fbref_ml AS (
    SELECT
        f.* REPLACE (COALESCE(ta.canonical_team, f.team) AS team),
        COALESCE(ea.canonical_name, norm_player_name(f.player_name)) AS canonical_name,
        COALESCE(po.pos_group, pm.pos_group, 'CM') AS pos_group
    FROM bronze_fbref_match_logs f
    LEFT JOIN cfg_entity_aliases ea
        ON norm_player_name(f.player_name) = ea.raw_name
    LEFT JOIN cfg_team_aliases ta
        ON LOWER(TRIM(f.team)) = ta.raw_team
    LEFT JOIN cfg_position_map pm
        ON UPPER(TRIM(SPLIT_PART(COALESCE(f.pos_raw, 'CM'), ',', 1))) = pm.raw_pos
    LEFT JOIN cfg_position_overrides po
        ON norm_player_name(f.player_name) = norm_player_name(po.override_name)
    WHERE UPPER(TRIM(SPLIT_PART(COALESCE(f.pos_raw, 'CM'), ',', 1))) NOT IN (SELECT pos FROM cfg_excluded_positions)
),
understat_ml AS (
    SELECT
        COALESCE(ea.canonical_name, norm_player_name(u.player_name)) AS canonical_name,
        u.team AS understat_team,
        CAST(u.match_date AS DATE) AS match_date,
        SUM(COALESCE(u.npxg, 0.0)) AS npxg,
        SUM(COALESCE(u.xg, 0.0)) AS xg,
        SUM(COALESCE(u.xa, 0.0)) AS xa,
        SUM(COALESCE(u.xg_chain, 0.0)) AS xg_chain,
        SUM(COALESCE(u.xg_buildup, 0.0)) AS xg_buildup,
        SUM(COALESCE(u.shots, 0)) AS understat_shots
    FROM bronze_understat_match_logs u
    LEFT JOIN cfg_entity_aliases ea
        ON norm_player_name(u.player_name) = ea.raw_name
    GROUP BY 1, 2, 3
),
joined_ml AS (
    SELECT
        f.match_id,
        CAST(f.match_date AS DATE) AS match_date,
        f.matchweek,
        f.player_id,
        f.player_name,
        f.canonical_name,
        f.team,
        f.opponent,
        f.venue,
        f.formation,
        f.league,
        f.season,
        f.pos_raw,
        f.pos_group,
        CAST(f.age AS DOUBLE) AS age,
        CAST(f.minutes AS DOUBLE) AS minutes,
        CAST(f.team_xg AS DOUBLE) AS team_xg,
        CAST(f.opp_xg AS DOUBLE) AS opp_xg,
        CAST(f.team_goals AS DOUBLE) AS team_goals,
        CAST(f.opp_goals AS DOUBLE) AS opp_goals,
        CAST(f.touches AS DOUBLE) AS touches,
        CAST(f.touches_mid_3rd AS DOUBLE) AS touches_mid_3rd,
        CAST(f.touches_att_pen AS DOUBLE) AS touches_att_pen,
        CAST(f.pass_cmp AS DOUBLE) AS pass_cmp,
        CAST(f.pass_att AS DOUBLE) AS pass_att,
        CAST(f.short_pass_cmp AS DOUBLE) AS short_pass_cmp,
        CAST(f.short_pass_att AS DOUBLE) AS short_pass_att,
        CAST(f.short_pass_cmp_pct_raw AS DOUBLE) AS short_pass_cmp_pct_raw,
        CAST(f.long_pass_att AS DOUBLE) AS long_pass_att,
        CAST(f.long_pass_cmp AS DOUBLE) AS long_pass_cmp,
        CAST(f.progressive_passes AS DOUBLE) AS progressive_passes,
        CAST(f.progressive_carries AS DOUBLE) AS progressive_carries,
        CAST(f.progressive_passes_received AS DOUBLE) AS progressive_passes_received,
        CAST(f.passes_into_final_third AS DOUBLE) AS passes_into_final_third,
        CAST(f.tackles AS DOUBLE) AS tackles,
        CAST(f.tackles_won AS DOUBLE) AS tackles_won,
        CAST(f.tackles_def_3rd AS DOUBLE) AS tackles_def_3rd,
        CAST(f.tackles_att_3rd AS DOUBLE) AS tackles_att_3rd,
        CAST(f.interceptions AS DOUBLE) AS interceptions,
        CAST(f.blocks AS DOUBLE) AS blocks,
        CAST(f.clearances AS DOUBLE) AS clearances,
        CAST(f.aerial_duels_won AS DOUBLE) AS aerial_duels_won,
        CAST(f.aerial_duels_lost AS DOUBLE) AS aerial_duels_lost,
        CAST(f.take_ons_att AS DOUBLE) AS take_ons_att,
        CAST(f.take_ons_won AS DOUBLE) AS take_ons_won,
        CAST(f.miscontrols AS DOUBLE) AS miscontrols,
        CAST(f.dispossessed AS DOUBLE) AS dispossessed,
        CAST(f.sca AS DOUBLE) AS sca,
        CAST(f.sca_live_pass AS DOUBLE) AS sca_live_pass,
        CAST(f.sca_dead_ball AS DOUBLE) AS sca_dead_ball,
        CAST(f.crosses AS DOUBLE) AS crosses,
        CAST(f.crosses_into_pa AS DOUBLE) AS crosses_into_pa,
        CAST(f.shots AS DOUBLE) AS shots,
        CAST(f.match_performance_rating AS DOUBLE) AS match_performance_rating,
        COALESCE(u.npxg, f.fbref_npxg, 0.0) AS npxg,
        COALESCE(u.xg, f.fbref_npxg, 0.0) AS xg,
        COALESCE(u.xa, 0.0) AS xa,
        COALESCE(u.xg_chain, 0.0) AS xg_chain,
        COALESCE(u.xg_buildup, 0.0) AS xg_buildup,
        COALESCE(u.understat_shots, f.shots, 0.0) AS understat_shots,
        CASE WHEN u.canonical_name IS NOT NULL THEN TRUE ELSE FALSE END AS understat_matched
    FROM fbref_ml f
    LEFT JOIN understat_ml u
        ON f.canonical_name = u.canonical_name
       AND CAST(f.match_date AS DATE) = u.match_date
       AND (
            LOWER(f.team) = LOWER(u.understat_team)
            OR LOWER(f.team) LIKE '%' || LOWER(u.understat_team) || '%'
            OR LOWER(u.understat_team) LIKE '%' || LOWER(f.team) || '%'
       )
)
SELECT
    j.match_id,
    j.match_date,
    j.matchweek,
    j.player_id,
    j.player_name,
    j.canonical_name,
    j.team,
    j.opponent,
    j.venue,
    CASE WHEN LOWER(j.venue) = 'home' THEN 1 ELSE 0 END AS is_home,
    j.formation,
    j.league,
    j.season,
    j.pos_raw,
    j.pos_group,
    j.age,
    j.minutes,
    j.team_xg,
    j.opp_xg,
    (j.team_xg - j.opp_xg) AS match_xg_diff,
    j.team_goals,
    j.opp_goals,
    j.touches,
    j.shots,
    j.npxg,
    j.xg_chain,
    j.xg_buildup,
    j.match_performance_rating,
    j.understat_matched,
    me.manager AS era_manager,
    me.era_label,
    me.role AS era_role,
    -- Porcentajes y tasas per 100 touches / per 90
    100.0 * j.pass_cmp / NULLIF(j.pass_att, 0) AS pass_cmp_pct,
    -- Conteos cortos si existen; si no, % publicado por el esquema histórico 21/22–23/24
    COALESCE(100.0 * j.short_pass_cmp / NULLIF(j.short_pass_att, 0), j.short_pass_cmp_pct_raw) AS short_pass_cmp_pct,
    100.0 * j.short_pass_att / NULLIF(j.pass_att, 0) AS short_pass_pct,
    100.0 * j.long_pass_att / NULLIF(j.pass_att, 0) AS long_pass_pct_of_total,
    100.0 * j.tackles_won / NULLIF(j.tackles, 0) AS tackles_won_pct,
    100.0 * j.aerial_duels_won / NULLIF(j.aerial_duels_won + j.aerial_duels_lost, 0) AS aerial_duels_won_pct,
    100.0 * j.take_ons_won / NULLIF(j.take_ons_att, 0) AS take_on_success_pct,
    100.0 * j.touches_mid_3rd / NULLIF(j.touches, 0) AS mid_3rd_touches_pct,
    100.0 * j.progressive_passes / NULLIF(j.touches, 0) AS progressive_passes_per_100_touches,
    100.0 * j.progressive_carries / NULLIF(j.touches, 0) AS progressive_carries_per_100_touches,
    100.0 * j.sca / NULLIF(j.touches, 0) AS sca_per_100_touches,
    100.0 * (j.miscontrols + j.dispossessed) / NULLIF(j.touches, 0) AS miscontrols_dispossessed_per_100_touches,
    100.0 * j.npxg / NULLIF(j.touches, 0) AS npxg_per_100_touches,
    100.0 * j.short_pass_att / NULLIF(j.touches, 0) AS short_pass_att_per_100_touches,
    100.0 * j.crosses / NULLIF(j.touches, 0) AS crosses_per_100_touches,
    j.npxg / NULLIF(COALESCE(NULLIF(j.shots, 0), j.understat_shots), 0) AS npxg_per_shot,
    90.0 * j.npxg / NULLIF(j.minutes, 0) AS npxg_per_90,
    90.0 * j.xg_buildup / NULLIF(j.minutes, 0) AS xg_buildup_per_90,
    90.0 * j.xg_chain / NULLIF(j.minutes, 0) AS xg_chain_per_90,
    -- Proxies nativos FBref de xGBuildup / xGChain (Understat no disponible)
    90.0 * j.passes_into_final_third / NULLIF(j.minutes, 0) AS passes_into_final_third_per_90,
    90.0 * j.sca / NULLIF(j.minutes, 0) AS sca_per_90,
    90.0 * j.progressive_passes / NULLIF(j.minutes, 0) AS progressive_passes_per_90,
    90.0 * j.progressive_carries / NULLIF(j.minutes, 0) AS progressive_carries_per_90,
    90.0 * j.progressive_passes_received / NULLIF(j.minutes, 0) AS progressive_passes_received_per_90,
    90.0 * j.clearances / NULLIF(j.minutes, 0) AS clearances_per_90,
    90.0 * j.long_pass_att / NULLIF(j.minutes, 0) AS long_pass_att_per_90,
    90.0 * j.tackles_def_3rd / NULLIF(j.minutes, 0) AS def_3rd_tackles_per_90,
    90.0 * j.tackles_att_3rd / NULLIF(j.minutes, 0) AS att_3rd_tackles_per_90,
    90.0 * (j.tackles + j.interceptions + j.blocks + j.clearances) / NULLIF(j.minutes, 0) AS defensive_actions_per_90,
    90.0 * j.crosses_into_pa / NULLIF(j.minutes, 0) AS crosses_into_pa_per_90,
    90.0 * j.sca_live_pass / NULLIF(j.minutes, 0) AS sca_live_pass_per_90,
    90.0 * j.sca_dead_ball / NULLIF(j.minutes, 0) AS sca_dead_ball_per_90,
    90.0 * j.touches_att_pen / NULLIF(j.minutes, 0) AS touches_att_pen_per_90
FROM joined_ml j
LEFT JOIN cfg_manager_eras me
    ON j.team = me.team AND j.season = me.season
WHERE j.minutes > 0;
