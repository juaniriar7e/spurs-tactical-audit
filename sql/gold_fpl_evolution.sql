-- =============================================================================
-- sql/gold_fpl_evolution.sql
-- Contrato de Validación y Evolución (alcance dual, 25/26–26/27 + histórico FPL 22/23–24/25)
--   Fuente partido a partido: bronze_fpl_match_logs (vaastav/Fantasy-Premier-League)
--   Fuente temporada básica:  bronze_fbref_season_totals (Kaggle: Sh, TklW, Int, Crs)
--   1. silver_fpl_match_logs       : limpieza + era de entrenador + tasas per 90
--   2. gold_fpl_match_rolling      : medias móviles de 5 partidos (>= min_minutes_match_log)
--   3. gold_fpl_player_season      : agregados por jugador-temporada + disponibilidad
--   4. gold_fpl_team_season        : agregados de equipo por temporada / era
--   5. gold_evolution_kaggle_basic : métricas básicas FBref per 90 (Spurs/Brentford, evolution)
-- Métricas no publicadas por FPL en una temporada (tackles/CBI/recoveries < 25/26) quedan NULL.
-- =============================================================================

-- 1. SILVER --------------------------------------------------------------------
CREATE OR REPLACE TABLE silver_fpl_match_logs AS
WITH base AS (
    SELECT
        b.*,
        CASE b.fpl_position
            WHEN 'GK' THEN 'GK' WHEN 'GKP' THEN 'GK'
            WHEN 'DEF' THEN 'DEF' WHEN 'MID' THEN 'MID' WHEN 'FWD' THEN 'FWD'
            ELSE b.fpl_position
        END AS fpl_pos_group,
        CAST(b.match_date AS DATE) AS match_dt
    FROM bronze_fpl_match_logs b
)
SELECT
    b.season,
    b.team,
    sc.scope AS analysis_scope,
    me.manager AS era_manager,
    me.era_label,
    me.role AS era_role,
    b.fpl_element,
    b.player_name,
    b.fpl_pos_group,
    b.gw,
    b.fixture,
    b.match_dt AS match_date,
    b.kickoff_time,
    b.opponent,
    b.venue,
    b.team_goals,
    b.opp_goals,
    CASE WHEN b.team_goals > b.opp_goals THEN 'W' WHEN b.team_goals < b.opp_goals THEN 'L' ELSE 'D' END AS result,
    b.minutes,
    b.starts,
    (b.minutes > 0) AS appeared,
    b.goals_scored,
    b.assists,
    b.expected_goals,
    b.expected_assists,
    b.expected_goal_involvements,
    b.expected_goals_conceded,
    b.bps,
    b.bonus,
    b.total_points,
    b.influence,
    b.creativity,
    b.threat,
    b.ict_index,
    b.tackles,
    b.clearances_blocks_interceptions,
    b.recoveries,
    b.defensive_contribution,
    90.0 * b.expected_goals / NULLIF(b.minutes, 0) AS xg_per_90,
    90.0 * b.expected_assists / NULLIF(b.minutes, 0) AS xa_per_90,
    90.0 * b.expected_goal_involvements / NULLIF(b.minutes, 0) AS xgi_per_90,
    90.0 * b.bps / NULLIF(b.minutes, 0) AS bps_per_90,
    90.0 * b.tackles / NULLIF(b.minutes, 0) AS tackles_per_90,
    90.0 * b.clearances_blocks_interceptions / NULLIF(b.minutes, 0) AS cbi_per_90,
    90.0 * b.recoveries / NULLIF(b.minutes, 0) AS recoveries_per_90,
    90.0 * b.defensive_contribution / NULLIF(b.minutes, 0) AS defensive_contribution_per_90
FROM base b
LEFT JOIN cfg_manager_eras me
    ON b.team = me.team AND b.season = me.season
LEFT JOIN cfg_analysis_scope sc
    ON b.season = sc.season;

-- 2. GOLD: MEDIAS MÓVILES DE 5 PARTIDOS ---------------------------------------
CREATE OR REPLACE TABLE gold_fpl_match_rolling AS
WITH eligible AS (
    SELECT s.*
    FROM silver_fpl_match_logs s
    CROSS JOIN cfg_thresholds t
    WHERE s.minutes >= t.min_minutes_match_log
),
seq AS (
    SELECT
        e.*,
        ROW_NUMBER() OVER (PARTITION BY e.fpl_element, e.team, e.season ORDER BY e.kickoff_time) AS match_seq
    FROM eligible e
)
SELECT
    s.season, s.team, s.analysis_scope, s.era_manager, s.era_label, s.era_role,
    s.fpl_element, s.player_name, s.fpl_pos_group,
    s.gw, s.fixture, s.match_date, s.opponent, s.venue, s.result, s.minutes,
    s.match_seq,
    COUNT(*) OVER w AS window_matches,
    AVG(s.xg_per_90) OVER w AS rolling_5_xg_per_90,
    AVG(s.xa_per_90) OVER w AS rolling_5_xa_per_90,
    AVG(s.xgi_per_90) OVER w AS rolling_5_xgi_per_90,
    AVG(s.bps) OVER w AS rolling_5_bps,
    AVG(s.bps_per_90) OVER w AS rolling_5_bps_per_90,
    AVG(s.tackles_per_90) OVER w AS rolling_5_tackles_per_90,
    AVG(s.cbi_per_90) OVER w AS rolling_5_cbi_per_90,
    AVG(s.recoveries_per_90) OVER w AS rolling_5_recoveries_per_90,
    AVG(s.defensive_contribution_per_90) OVER w AS rolling_5_defensive_contribution_per_90
FROM seq s
WINDOW w AS (
    PARTITION BY s.fpl_element, s.team, s.season
    ORDER BY s.match_seq
    ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
);

-- 3. GOLD: JUGADOR-TEMPORADA + DISPONIBILIDAD ---------------------------------
CREATE OR REPLACE TABLE gold_fpl_player_season AS
WITH team_matches AS (
    SELECT season, team, COUNT(DISTINCT fixture) AS team_matches
    FROM silver_fpl_match_logs
    GROUP BY 1, 2
)
SELECT
    s.season, s.team, s.analysis_scope, s.era_manager, s.era_label, s.era_role,
    s.fpl_element, s.player_name,
    MODE(s.fpl_pos_group) AS fpl_pos_group,
    tm.team_matches,
    SUM(CASE WHEN s.appeared THEN 1 ELSE 0 END) AS appearances,
    SUM(s.starts) AS starts,
    SUM(s.minutes) AS minutes,
    SUM(s.minutes) / NULLIF(90.0 * tm.team_matches, 0) AS minutes_share,
    SUM(s.goals_scored) AS goals,
    SUM(s.assists) AS assists,
    90.0 * SUM(s.expected_goals) / NULLIF(SUM(s.minutes), 0) AS xg_per_90,
    90.0 * SUM(s.expected_assists) / NULLIF(SUM(s.minutes), 0) AS xa_per_90,
    90.0 * SUM(s.expected_goal_involvements) / NULLIF(SUM(s.minutes), 0) AS xgi_per_90,
    AVG(CASE WHEN s.appeared THEN s.bps END) AS bps_per_appearance,
    90.0 * SUM(s.bps) / NULLIF(SUM(s.minutes), 0) AS bps_per_90,
    90.0 * SUM(s.tackles) / NULLIF(SUM(CASE WHEN s.tackles IS NOT NULL THEN s.minutes END), 0) AS tackles_per_90,
    90.0 * SUM(s.clearances_blocks_interceptions)
        / NULLIF(SUM(CASE WHEN s.clearances_blocks_interceptions IS NOT NULL THEN s.minutes END), 0) AS cbi_per_90,
    90.0 * SUM(s.recoveries) / NULLIF(SUM(CASE WHEN s.recoveries IS NOT NULL THEN s.minutes END), 0) AS recoveries_per_90,
    90.0 * SUM(s.defensive_contribution)
        / NULLIF(SUM(CASE WHEN s.defensive_contribution IS NOT NULL THEN s.minutes END), 0) AS defensive_contribution_per_90
FROM silver_fpl_match_logs s
JOIN team_matches tm ON s.season = tm.season AND s.team = tm.team
GROUP BY 1, 2, 3, 4, 5, 6, 7, 8, tm.team_matches;

-- 4. GOLD: EQUIPO-TEMPORADA (validación de la caída por era) ------------------
CREATE OR REPLACE TABLE gold_fpl_team_season AS
WITH per_fixture AS (
    SELECT
        season, team, analysis_scope, era_manager, era_label, era_role, fixture,
        MAX(team_goals) AS gf,
        MAX(opp_goals) AS ga,
        MAX(result) AS result,
        SUM(expected_goals) AS team_xg_from_players,
        SUM(expected_assists) AS team_xa_from_players
    FROM silver_fpl_match_logs
    GROUP BY 1, 2, 3, 4, 5, 6, 7
)
SELECT
    season, team, analysis_scope, era_manager, era_label, era_role,
    COUNT(*) AS matches,
    SUM(CASE result WHEN 'W' THEN 3 WHEN 'D' THEN 1 ELSE 0 END) * 1.0 / COUNT(*) AS points_per_match,
    AVG(gf) AS goals_for_per_match,
    AVG(ga) AS goals_against_per_match,
    AVG(team_xg_from_players) AS xg_for_per_match,
    AVG(team_xa_from_players) AS xa_for_per_match
FROM per_fixture
GROUP BY 1, 2, 3, 4, 5, 6;

-- 5. GOLD: MÉTRICAS BÁSICAS KAGGLE (Spurs/Brentford, temporadas evolution) ----
CREATE OR REPLACE TABLE gold_evolution_kaggle_basic AS
WITH fb AS (
    SELECT b.*, COALESCE(ta.canonical_team, b.team) AS team_canonical
    FROM bronze_fbref_season_totals b
    LEFT JOIN cfg_team_aliases ta ON LOWER(TRIM(b.team)) = ta.raw_team
)
SELECT
    f.player_id,
    f.player_name,
    f.team_canonical AS team,
    f.season,
    f.pos_raw,
    me.manager AS era_manager,
    me.era_label,
    f.minutes,
    90.0 * f.shots / NULLIF(f.minutes, 0) AS shots_per_90,
    90.0 * f.tackles_won / NULLIF(f.minutes, 0) AS tackles_won_per_90,
    90.0 * f.interceptions / NULLIF(f.minutes, 0) AS interceptions_per_90,
    90.0 * f.crosses / NULLIF(f.minutes, 0) AS crosses_per_90
FROM fb f
CROSS JOIN cfg_thresholds t
LEFT JOIN cfg_manager_eras me
    ON f.team_canonical = me.team AND f.season = me.season
WHERE f.team_canonical IN (SELECT DISTINCT team FROM cfg_manager_eras)
  AND f.season IN (SELECT season FROM cfg_analysis_scope WHERE scope = 'evolution')
  AND f.minutes >= t.min_minutes_match_log;
