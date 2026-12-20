# Addendum de Evolución 2025/26–2026/27 (Fase 6)

> **Tottenham Hotspur Tactical Audit** — Extensión en vivo sobre datos materializados en DuckDB (`data/gold/tactical_audit.duckdb`, lectura `read_only=True`).  
> Corte actual: **2025/26 completo (GW1–38, Thomas Frank)** y **2026/27 GW1–10 (Roberto De Zerbi)**.

---

## Resumen Ejecutivo: Los 4 Hallazgos de la Fase 6

1. **Tracker en Vivo de De Zerbi (26/27 GW1–10 vs. Frank 25/26 GW1–38):**  
   El proceso ofensivo ya muestra una señal estructural positiva aunque el marcador aún no la refleje por completo: el xG por partido sube de **1.09** a **1.24** (**+0.15**), el xA sube de **0.73** a **0.96** (**+0.23**), los goles encajados caen de **1.50** a **1.10** y los puntos pasan de **1.08** a **1.20 Pts/PJ** (con déficit de definición: 1.00 GF vs. 1.24 xG).

2. **Consistencia Individual (BPS) y Context Splits (`Home/Away`, `Big 6/Resto`):**  
   En 25/26, la consistencia élite fue puramente defensiva/pivote (**Palhinha**, **Bentancur**, **Sarr**, **Gallagher**). En 26/27 emergen perfiles de posesión y creación con alta mediana y bajísima dispersión (**Sandro Tonali**: mediana 17.5, IQR 3.5; **Savinho**: mediana 20.0, IQR 6.5; **Mateus Fernandes**: mediana 16.0, IQR 4.0).  
   En splits, **De Zerbi dispara la producción local** (**1.54 xG/PJ y 1.33 xA/PJ en Home**, frente a 1.15 y 0.79 con Frank) y compite mejor en el Big 6 (**2.00 Pts/PJ en n=2**, muestra temprana vs. 0.60 en n=10 con Frank).

3. **Aislamiento del Factor Lesiones (Spurs 2025/26):**  
   Las lesiones **costaron puntos, pero NO explican el colapso ofensivo**. La correlación entre disponibilidad del núcleo retenido y xG es prácticamente nula (**r = +0.06, p = 0.71**; Core XI total vs. xG: **r = +0.01, p = 0.97**). En cambio, la disponibilidad sí impacta el resultado: los partidos por encima de la mediana (48.4%) promediaron **1.30 Pts/PJ** frente a **0.83 Pts/PJ** en baja disponibilidad (Core XI vs. Pts: **r = +0.32, p = 0.05**).

4. **Validación Europea del Scouting k-NN (24/25 → 25/26–26/27):**  
   De los 30 objetivos propuestos para **De Zerbi**, **20 se validaron**, 6 sufrieron regresión y 4 salieron de ligas Big-5 o no alcanzaron el mínimo de minutos (**76.9%** de tasa de validación sobre 26 activos). Para **Frank**, **18 validados**, 5 en regresión y 7 fuera/sin minutos (**78.3%** sobre 23 activos). Destaca la validación real en cancha de **Jan Paul van Hecke** (CB #6 recomendado para De Zerbi), hoy titular en Tottenham en 2026/27.

---

## 1. Consistencia BPS y Context Splits

![Consistencia Individual BPS y Context Splits](figures/consistency_and_context_splits.png)

### Tabla: `gold_fpl_context_splits` (8 filas)

| season | era_manager | split_type | split_value | n_matches | pts_per_match | gf_per_match | ga_per_match | xg_per_match | xa_per_match | xg_diff_hint |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2025-2026 | thomas_frank | opponent_tier | Big 6 | 10 | 0.600 | 1.100 | 2.000 | 0.849 | 0.484 | -0.900 |
| 2025-2026 | thomas_frank | opponent_tier | Resto de la Liga | 28 | 1.250 | 1.321 | 1.321 | 1.177 | 0.818 | 0.000 |
| 2025-2026 | thomas_frank | venue | Away | 19 | 1.368 | 1.368 | 1.368 | 1.030 | 0.674 | 0.000 |
| 2025-2026 | thomas_frank | venue | Home | 19 | 0.789 | 1.158 | 1.632 | 1.152 | 0.786 | -0.474 |
| 2026-2027 | roberto_de_zerbi | opponent_tier | Big 6 | 2 | 2.000 | 1.500 | 0.500 | 1.180 | 0.645 | 1.000 |
| 2026-2027 | roberto_de_zerbi | opponent_tier | Resto de la Liga | 8 | 1.000 | 0.875 | 1.250 | 1.260 | 1.036 | -0.375 |
| 2026-2027 | roberto_de_zerbi | venue | Away | 5 | 1.000 | 0.600 | 1.000 | 0.946 | 0.582 | -0.400 |
| 2026-2027 | roberto_de_zerbi | venue | Home | 5 | 1.400 | 1.400 | 1.200 | 1.542 | 1.334 | 0.200 |

### Tabla: `gold_fpl_player_consistency` (33 filas)

| season | era_manager | player_name | fpl_pos_group | matches_45plus | total_minutes | median_bps | iqr_bps | mean_bps | std_bps | cv_bps | median_bps_per_90 | iqr_bps_per_90 | median_xgi | iqr_xgi | median_xgi_per_90 | median_def_actions | consistency_tier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2025-2026 | thomas_frank | João Maria Lobo Alves Palhares Costa Palhinha Gonçalves | MID | 24 | 1982.00 | 18.00 | 11.75 | 18.71 | 10.52 | 0.56 | 18.00 | 10.28 | 0.06 | 0.12 | 0.08 | 11.50 | Consistente Élite |
| 2025-2026 | thomas_frank | Richarlison de Andrade | FWD | 21 | 1715.00 | 17.00 | 27.00 | 19.67 | 16.89 | 0.86 | 17.00 | 27.00 | 0.26 | 0.54 | 0.26 | 5.00 | Volátil / Boom-or-Bust |
| 2025-2026 | thomas_frank | Rodrigo Bentancur | MID | 23 | 1820.00 | 15.00 | 5.50 | 15.35 | 7.12 | 0.46 | 17.07 | 7.34 | 0.03 | 0.07 | 0.03 | 12.00 | Consistente Élite |
| 2025-2026 | thomas_frank | Pape Matar Sarr | MID | 14 | 1196.00 | 14.50 | 9.75 | 16.79 | 9.28 | 0.55 | 14.83 | 8.00 | 0.07 | 0.07 | 0.08 | 10.00 | Consistente Élite |
| 2025-2026 | thomas_frank | Pedro Porro Sauceda | DEF | 32 | 2754.00 | 14.00 | 18.75 | 15.47 | 11.86 | 0.77 | 15.00 | 18.00 | 0.14 | 0.20 | 0.16 | 10.50 | Volátil / Boom-or-Bust |
| 2025-2026 | thomas_frank | Conor Gallagher | MID | 15 | 1177.00 | 13.00 | 6.00 | 13.93 | 7.97 | 0.57 | 14.44 | 6.30 | 0.08 | 0.20 | 0.10 | 8.00 | Consistente Élite |
| 2025-2026 | thomas_frank | Xavi Simons | MID | 20 | 1565.00 | 12.50 | 12.50 | 15.45 | 12.63 | 0.82 | 13.76 | 9.74 | 0.16 | 0.26 | 0.21 | 6.50 | Volátil / Boom-or-Bust |
| 2025-2026 | thomas_frank | Cristian Romero | DEF | 21 | 1811.00 | 11.00 | 22.00 | 14.81 | 13.64 | 0.92 | 12.00 | 22.00 | 0.05 | 0.20 | 0.06 | 12.00 | Volátil / Boom-or-Bust |
| 2025-2026 | thomas_frank | Djed Spence | DEF | 24 | 1983.00 | 10.50 | 17.75 | 10.88 | 12.46 | 1.15 | 12.58 | 17.68 | 0.03 | 0.11 | 0.03 | 9.50 | Volátil / Boom-or-Bust |
| 2025-2026 | thomas_frank | Guglielmo Vicario | GK | 31 | 2790.00 | 10.00 | 20.00 | 13.29 | 11.93 | 0.90 | 10.00 | 20.00 | 0.00 | 0.00 | 0.00 | 9.00 | Volátil / Boom-or-Bust |
| 2025-2026 | thomas_frank | Dominic Solanke-Mitchell | FWD | 10 | 871.00 | 9.50 | 6.00 | 15.30 | 15.98 | 1.04 | 9.50 | 6.00 | 0.24 | 0.41 | 0.24 | 5.50 | Estable de Rol |
| 2025-2026 | thomas_frank | Archie Gray | MID | 18 | 1410.00 | 9.00 | 5.50 | 12.06 | 9.45 | 0.78 | 10.32 | 7.20 | 0.04 | 0.22 | 0.05 | 8.00 | Estable de Rol |
| 2025-2026 | thomas_frank | Mohammed Kudus | MID | 18 | 1517.00 | 9.00 | 18.00 | 14.17 | 11.60 | 0.82 | 9.40 | 20.25 | 0.21 | 0.23 | 0.21 | 8.00 | Irregular Bajo |
| 2025-2026 | thomas_frank | Micky van de Ven | DEF | 34 | 3004.00 | 8.50 | 20.75 | 13.21 | 14.44 | 1.09 | 8.50 | 20.75 | 0.01 | 0.09 | 0.01 | 10.00 | Irregular Bajo |
| 2025-2026 | thomas_frank | Lucas Bergvall | MID | 11 | 768.00 | 8.00 | 9.00 | 9.82 | 11.92 | 1.21 | 9.20 | 11.18 | 0.07 | 0.18 | 0.08 | 4.00 | Estable de Rol |
| 2025-2026 | thomas_frank | Mathys Tel | MID | 15 | 1113.00 | 8.00 | 11.50 | 12.73 | 12.03 | 0.94 | 11.80 | 14.78 | 0.20 | 0.19 | 0.24 | 6.00 | Estable de Rol |
| 2025-2026 | thomas_frank | Kevin Danso | DEF | 17 | 1441.00 | 7.00 | 15.00 | 12.06 | 10.74 | 0.89 | 7.00 | 15.00 | 0.02 | 0.06 | 0.02 | 12.00 | Irregular Bajo |
| 2025-2026 | thomas_frank | Destiny Udogie | DEF | 16 | 1257.00 | 6.00 | 10.50 | 5.81 | 9.14 | 1.57 | 6.00 | 12.49 | 0.04 | 0.07 | 0.04 | 8.00 | Estable de Rol |
| 2025-2026 | thomas_frank | Randal Kolo Muani | FWD | 21 | 1470.00 | 5.00 | 6.00 | 5.57 | 7.12 | 1.28 | 6.00 | 6.33 | 0.12 | 0.20 | 0.15 | 4.00 | Estable de Rol |
| 2026-2027 | roberto_de_zerbi | Mohammed Kudus | MID | 6 | 456.00 | 20.50 | 10.75 | 20.33 | 8.50 | 0.42 | 22.30 | 14.93 | 0.20 | 0.19 | 0.27 | 8.00 | Volátil / Boom-or-Bust |
| 2026-2027 | roberto_de_zerbi | Sávio Moreira de Oliveira | MID | 4 | 330.00 | 20.00 | 6.50 | 21.00 | 6.06 | 0.29 | 22.25 | 3.12 | 0.37 | 0.06 | 0.41 | 5.00 | Consistente Élite |
| 2026-2027 | roberto_de_zerbi | Sandro Tonali | MID | 10 | 877.00 | 17.50 | 3.50 | 17.50 | 6.08 | 0.35 | 18.73 | 3.63 | 0.12 | 0.21 | 0.12 | 10.50 | Consistente Élite |
| 2026-2027 | roberto_de_zerbi | Mathys Tel | MID | 5 | 405.00 | 17.00 | 12.00 | 19.60 | 11.04 | 0.56 | 17.00 | 10.23 | 0.17 | 0.09 | 0.21 | 4.00 | Volátil / Boom-or-Bust |
| 2026-2027 | roberto_de_zerbi | Mateus Fernandes | MID | 7 | 486.00 | 16.00 | 4.00 | 16.00 | 6.95 | 0.43 | 21.77 | 3.75 | 0.14 | 0.10 | 0.18 | 8.00 | Consistente Élite |
| 2026-2027 | roberto_de_zerbi | Micky van de Ven | DEF | 8 | 720.00 | 16.00 | 20.75 | 17.38 | 11.39 | 0.66 | 16.00 | 20.75 | 0.03 | 0.08 | 0.03 | 10.50 | Volátil / Boom-or-Bust |
| 2026-2027 | roberto_de_zerbi | Pedro Porro Sauceda | DEF | 4 | 289.00 | 15.50 | 13.50 | 15.00 | 11.63 | 0.78 | 25.00 | 11.28 | 0.17 | 0.22 | 0.26 | 5.00 | Volátil / Boom-or-Bust |
| 2026-2027 | roberto_de_zerbi | Antonín Kinský | GK | 10 | 900.00 | 15.50 | 16.00 | 16.80 | 10.22 | 0.61 | 15.50 | 16.00 | 0.00 | 0.00 | 0.00 | 9.00 | Volátil / Boom-or-Bust |
| 2026-2027 | roberto_de_zerbi | Jan Paul van Hecke | DEF | 10 | 900.00 | 15.50 | 18.25 | 18.30 | 11.52 | 0.63 | 15.50 | 18.25 | 0.10 | 0.14 | 0.10 | 12.00 | Volátil / Boom-or-Bust |
| 2026-2027 | roberto_de_zerbi | Rodrigo Bentancur | MID | 5 | 370.00 | 15.00 | 1.00 | 13.80 | 3.42 | 0.25 | 16.27 | 1.00 | 0.03 | 0.02 | 0.03 | 11.00 | Estable de Rol |
| 2026-2027 | roberto_de_zerbi | Andrew Robertson | DEF | 8 | 635.00 | 14.00 | 17.25 | 18.12 | 10.25 | 0.57 | 14.78 | 19.89 | 0.14 | 0.11 | 0.14 | 5.50 | Irregular Bajo |
| 2026-2027 | roberto_de_zerbi | Archie Gray | MID | 9 | 712.00 | 13.00 | 2.00 | 15.00 | 5.96 | 0.40 | 13.93 | 3.00 | 0.09 | 0.11 | 0.09 | 5.00 | Estable de Rol |
| 2026-2027 | roberto_de_zerbi | Dominic Solanke-Mitchell | FWD | 6 | 419.00 | 11.00 | 4.00 | 12.67 | 8.21 | 0.65 | 15.23 | 13.30 | 0.22 | 0.34 | 0.24 | 5.00 | Estable de Rol |
| 2026-2027 | roberto_de_zerbi | Omar Marmoush | FWD | 8 | 629.00 | 9.00 | 7.00 | 13.12 | 11.17 | 0.85 | 11.66 | 7.61 | 0.17 | 0.17 | 0.21 | 4.00 | Estable de Rol |

---

## 2. Aislamiento del Factor Lesiones (2025/26)

![Disponibilidad Core XI vs xG en Tottenham 2025/26](figures/availability_vs_xg_2526.png)

### Tabla: `gold_fpl_availability_impact` (38 jornadas)

| gw | match_date | opponent | venue | team_goals | opp_goals | result | team_pts | team_xg | team_xa | core_xi_availability_pct | retained_core_availability_pct | missing_retained_core_players |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2025-08-16 00:00:00 | Burnley | Home | 3.00 | 0.00 | W | 3 | 2.33 | 1.30 | 48.18 | 53.00 | Udogie, Kulusevski, Bentancur, Solanke, Davies |
| 2 | 2025-08-23 00:00:00 | Man City | Away | 2.00 | 0.00 | W | 3 | 1.12 | 0.45 | 54.44 | 59.89 | Udogie, Kulusevski, Solanke, Davies |
| 3 | 2025-08-30 00:00:00 | Bournemouth | Home | 0.00 | 1.00 | L | 0 | 0.19 | 0.28 | 50.71 | 55.78 | Udogie, Kulusevski, Solanke, Davies |
| 4 | 2025-09-13 00:00:00 | West Ham | Away | 3.00 | 0.00 | W | 3 | 1.30 | 0.90 | 36.16 | 39.78 | Udogie, Kulusevski, Bentancur, Johnson, Solanke, Davies |
| 5 | 2025-09-20 00:00:00 | Brighton | Away | 2.00 | 2.00 | D | 1 | 1.23 | 0.88 | 44.14 | 48.56 | Kulusevski, Spence, Johnson, Solanke, Davies |
| 6 | 2025-09-27 00:00:00 | Wolves | Home | 1.00 | 1.00 | D | 1 | 0.87 | 0.81 | 44.55 | 49.00 | Porro, Kulusevski, Johnson, Solanke, Davies |
| 7 | 2025-10-04 00:00:00 | Leeds | Away | 2.00 | 1.00 | W | 3 | 0.54 | 0.46 | 45.56 | 50.11 | Kulusevski, Spence, Johnson, Solanke, Davies |
| 8 | 2025-10-19 00:00:00 | Aston Villa | Home | 1.00 | 2.00 | L | 0 | 0.74 | 0.68 | 35.76 | 39.33 | Udogie, Kulusevski, Romero, Johnson, Solanke, Davies |
| 9 | 2025-10-26 00:00:00 | Everton | Away | 3.00 | 0.00 | W | 3 | 2.08 | 0.76 | 45.45 | 50.00 | Udogie, Kulusevski, Romero, Solanke, Davies |
| 10 | 2025-11-01 00:00:00 | Chelsea | Home | 0.00 | 1.00 | L | 0 | 0.10 | 0.24 | 37.88 | 41.67 | Udogie, Kulusevski, Romero, Johnson, Solanke, Davies |
| 11 | 2025-11-08 00:00:00 | Man Utd | Home | 2.00 | 2.00 | D | 1 | 0.93 | 0.53 | 46.16 | 50.78 | Udogie, Kulusevski, Bentancur, Solanke, Davies |
| 12 | 2025-11-23 00:00:00 | Arsenal | Away | 1.00 | 4.00 | L | 0 | 0.08 | 0.04 | 44.04 | 48.44 | Porro, Kulusevski, Johnson, Solanke, Davies |
| 13 | 2025-11-29 00:00:00 | Fulham | Home | 1.00 | 2.00 | L | 0 | 0.86 | 0.86 | 29.70 | 32.67 | Kulusevski, Romero, Spence, Bentancur, Johnson, Solanke, Davies |
| 14 | 2025-12-02 00:00:00 | Newcastle | Away | 2.00 | 2.00 | D | 1 | 0.74 | 0.91 | 44.04 | 48.44 | Kulusevski, Spence, Solanke, Ven, Davies |
| 15 | 2025-12-06 00:00:00 | Brentford | Home | 2.00 | 0.00 | W | 3 | 2.17 | 1.25 | 41.82 | 46.00 | Udogie, Kulusevski, Johnson, Solanke, Davies |
| 16 | 2025-12-14 00:00:00 | Nott'm Forest | Away | 0.00 | 3.00 | L | 0 | 0.33 | 0.60 | 43.13 | 47.44 | Udogie, Kulusevski, Johnson, Solanke, Davies |
| 17 | 2025-12-20 00:00:00 | Liverpool | Home | 1.00 | 2.00 | L | 0 | 1.06 | 0.39 | 48.69 | 53.56 | Udogie, Kulusevski, Johnson, Solanke, Davies |
| 18 | 2025-12-28 00:00:00 | Crystal Palace | Away | 1.00 | 0.00 | W | 3 | 0.83 | 0.58 | 36.87 | 40.56 | Udogie, Kulusevski, Romero, Johnson, Solanke, Davies |
| 19 | 2026-01-01 00:00:00 | Brentford | Away | 0.00 | 0.00 | D | 1 | 1.00 | 0.60 | 45.45 | 50.00 | Udogie, Kulusevski, Johnson, Solanke, Davies |
| 20 | 2026-01-04 00:00:00 | Sunderland | Home | 1.00 | 1.00 | D | 1 | 1.19 | 0.85 | 45.35 | 55.43 | Udogie, Kulusevski, Spence, Solanke |
| 21 | 2026-01-07 00:00:00 | Bournemouth | Away | 2.00 | 3.00 | L | 0 | 1.24 | 1.02 | 44.95 | 54.94 | Udogie, Kulusevski, Solanke, Davies |
| 22 | 2026-01-17 00:00:00 | West Ham | Home | 1.00 | 2.00 | L | 0 | 1.49 | 1.43 | 39.09 | 47.78 | Udogie, Kulusevski, Bentancur, Solanke, Davies |
| 23 | 2026-01-24 00:00:00 | Burnley | Away | 2.00 | 2.00 | D | 1 | 2.06 | 1.77 | 45.45 | 55.56 | Kulusevski, Bentancur, Davies |
| 24 | 2026-02-01 00:00:00 | Man City | Home | 2.00 | 2.00 | D | 1 | 1.05 | 0.89 | 22.63 | 27.65 | Porro, Kulusevski, Spence, Bentancur, Ven, Davies |
| 25 | 2026-02-07 00:00:00 | Man Utd | Away | 0.00 | 2.00 | L | 0 | 0.49 | 0.54 | 25.35 | 30.99 | Porro, Kulusevski, Romero, Spence, Bentancur, Davies |
| 26 | 2026-02-10 00:00:00 | Newcastle | Home | 1.00 | 2.00 | L | 0 | 1.85 | 1.34 | 27.27 | 33.33 | Porro, Udogie, Kulusevski, Romero, Bentancur, Davies |
| 27 | 2026-02-22 00:00:00 | Arsenal | Home | 1.00 | 4.00 | L | 0 | 0.76 | 0.54 | 21.01 | 25.68 | Porro, Udogie, Kulusevski, Romero, Bentancur, Solanke, Davies |
| 28 | 2026-03-01 00:00:00 | Fulham | Away | 1.00 | 2.00 | L | 0 | 0.87 | 0.54 | 27.27 | 33.33 | Udogie, Kulusevski, Romero, Spence, Bentancur, Davies |
| 29 | 2026-03-05 00:00:00 | Crystal Palace | Home | 1.00 | 3.00 | L | 0 | 1.59 | 0.91 | 18.48 | 22.59 | Udogie, Kulusevski, Romero, Spence, Bentancur, Ven, Davies |
| 30 | 2026-03-15 00:00:00 | Liverpool | Away | 1.00 | 1.00 | D | 1 | 1.18 | 0.56 | 25.76 | 31.48 | Udogie, Kulusevski, Romero, Bentancur, Ven, Davies |
| 31 | 2026-03-22 00:00:00 | Nott'm Forest | Home | 0.00 | 3.00 | L | 0 | 1.15 | 0.66 | 40.91 | 50.00 | Kulusevski, Bentancur, Davies |
| 32 | 2026-04-12 00:00:00 | Sunderland | Away | 0.00 | 1.00 | L | 0 | 0.84 | 0.45 | 43.33 | 52.96 | Kulusevski, Spence, Bentancur, Davies |
| 33 | 2026-04-18 00:00:00 | Brighton | Home | 2.00 | 2.00 | D | 1 | 1.14 | 0.52 | 42.93 | 52.47 | Kulusevski, Romero, Spence, Davies |
| 34 | 2026-04-25 00:00:00 | Wolves | Away | 1.00 | 0.00 | W | 3 | 0.93 | 0.37 | 40.30 | 49.26 | Udogie, Kulusevski, Romero, Solanke, Davies |
| 35 | 2026-05-03 00:00:00 | Aston Villa | Away | 2.00 | 1.00 | W | 3 | 0.98 | 0.71 | 36.26 | 44.32 | Kulusevski, Romero, Spence, Solanke, Davies |
| 36 | 2026-05-11 00:00:00 | Leeds | Home | 1.00 | 1.00 | D | 1 | 1.27 | 0.92 | 35.25 | 43.09 | Kulusevski, Romero, Spence, Solanke, Davies |
| 37 | 2026-05-19 00:00:00 | Chelsea | Away | 1.00 | 2.00 | L | 0 | 1.72 | 0.66 | 36.26 | 44.32 | Kulusevski, Romero, Spence, Solanke, Davies |
| 38 | 2026-05-24 00:00:00 | Everton | Home | 1.00 | 0.00 | W | 3 | 1.15 | 0.54 | 44.44 | 54.32 | Kulusevski, Romero, Solanke, Davies |

---

## 3. Validación Europea k-NN y Radar Básico (25/26–26/27)

![Validación Europea k-NN 25/26-26/27](figures/knn_validation_2527_radar.png)

### Resumen de Cobertura: `gold_european_radar_basic` (3,278 filas)

| season | league | players | avg_minutes | avg_gls_90 | avg_def_90 | avg_sot_pct |
| --- | --- | --- | --- | --- | --- | --- |
| 2025-2026 | de Bundesliga | 305 | 1686.00 | 0.17 | 1.81 | 32.60 |
| 2025-2026 | eng Premier League | 356 | 1836.00 | 0.13 | 1.77 | 30.40 |
| 2025-2026 | es La Liga | 370 | 1735.00 | 0.13 | 1.79 | 30.00 |
| 2025-2026 | fr Ligue 1 | 315 | 1607.00 | 0.14 | 1.89 | 32.10 |
| 2025-2026 | it Serie A | 369 | 1731.00 | 0.12 | 1.61 | 30.50 |
| 2026-2027 | de Bundesliga | 272 | 723.00 | 0.17 | 2.04 | 29.70 |
| 2026-2027 | eng Premier League | 315 | 807.00 | 0.14 | 1.82 | 29.40 |
| 2026-2027 | es La Liga | 355 | 778.00 | 0.14 | 1.94 | 30.00 |
| 2026-2027 | fr Ligue 1 | 284 | 746.00 | 0.15 | 2.01 | 32.30 |
| 2026-2027 | it Serie A | 337 | 740.00 | 0.15 | 1.88 | 31.10 |

#### Top 12 Perfiles por Producción (Goles + Asistencias / 90) en 2025/26–2026/27 (`≥ 900 min`)

| season | player_name | squad | league | pos_coarse | minutes | gls_90 | ast_90 | ga_90 | sot_pct | def_90 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-2027 | Raphinha | Barcelona | es La Liga | FW | 1185 | 1.67 | 0.30 | 1.97 | 52.80 | 0.23 |
| 2026-2027 | Lamine Yamal | Barcelona | es La Liga | FW | 1232 | 0.88 | 0.80 | 1.68 | 32.10 | 1.24 |
| 2026-2027 | Donyell Malen | Roma | it Serie A | FW | 915 | 1.37 | 0.29 | 1.67 | 47.40 | 0.39 |
| 2025-2026 | Harry Kane | Bayern Munich | de Bundesliga | FW | 2377 | 1.36 | 0.19 | 1.55 | 56.30 | 0.80 |
| 2026-2027 | Fermin López | Barcelona | es La Liga | MF | 987 | 0.91 | 0.55 | 1.45 | 54.30 | 1.18 |
| 2025-2026 | Ousmane Dembélé | Paris Saint-Germain | fr Ligue 1 | FW | 1063 | 0.85 | 0.59 | 1.44 | 40.00 | 0.25 |
| 2025-2026 | Michael Olise | Bayern Munich | de Bundesliga | MF | 2316 | 0.58 | 0.74 | 1.32 | 49.00 | 0.97 |
| 2026-2027 | Adrien Rabiot | Milan | it Serie A | MF | 914 | 0.59 | 0.59 | 1.18 | 47.10 | 1.86 |
| 2026-2027 | Antonio Nusa | RB Leipzig | de Bundesliga | MF | 954 | 0.47 | 0.66 | 1.13 | 45.50 | 0.85 |
| 2026-2027 | Kylian Mbappé | Real Madrid | es La Liga | FW | 1431 | 0.94 | 0.19 | 1.13 | 51.80 | 0.38 |
| 2026-2027 | Marcus Thuram | Inter | it Serie A | FW | 966 | 0.84 | 0.28 | 1.12 | 38.30 | 0.75 |
| 2026-2027 | Lassine Sinayoko | Paris FC | fr Ligue 1 | FW | 1129 | 0.72 | 0.40 | 1.12 | 52.50 | 1.52 |

### Tabla: `gold_knn_validation_2527` (60 objetivos)

| target_manager | pos_group | rank | player_name | team_2425 | pfs_2425 | squad_2526 | min_2526 | gls_per_90_2526 | ast_per_90_2526 | def_intensity_2526 | sot_pct_2526 | squad_2627 | min_2627 | validation_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| roberto_de_zerbi | CB | 1 | Lilian Brassier | Rennes | 1.07 | Rennes | 2250.00 | 0.00 | 0.04 | 2.04 | 18.18 | Frankfurt | 1080.00 | Validado en 25/26–26/27 |
| roberto_de_zerbi | CB | 2 | Arthur Theate | Eint Frankfurt | 1.04 | Eintracht Frankfurt | 2141.00 | 0.04 | 0.00 | 2.31 | 46.67 | Bologna | 986.00 | Regresión / Baja Eficacia |
| roberto_de_zerbi | CB | 3 | Facundo Medina | Lens | 1.02 | Marseille | 1365.00 | 0.00 | 0.07 | 2.63 | 25.00 | Leverkusen | 810.00 | Validado en 25/26–26/27 |
| roberto_de_zerbi | CB | 4 | Nathan Aké | Manchester City | 1.01 | Manchester City | 695.00 | 0.00 | 0.00 | 1.43 | 14.29 | — | — | Validado en 25/26–26/27 |
| roberto_de_zerbi | CB | 5 | Waldemar Anton | Dortmund | 1.01 | Dortmund | 2880.00 | 0.06 | 0.00 | 2.34 | 37.50 | Dortmund | 995.00 | Validado en 25/26–26/27 |
| roberto_de_zerbi | CB | 6 | Jan Paul van Hecke | Brighton | 1.00 | Brighton | 3210.00 | 0.08 | 0.08 | 2.13 | 43.48 | Tottenham Hotspur | 1215.00 | Validado en 25/26–26/27 |
| roberto_de_zerbi | CM | 1 | Mattéo Guendouzi | Lazio | 0.93 | Lazio | 1428.00 | 0.13 | 0.06 | 1.19 | 50.00 | — | — | Regresión / Baja Eficacia |
| roberto_de_zerbi | CM | 2 | Adrian Bernabe | Parma | 0.92 | Parma | 2470.00 | 0.11 | 0.04 | 1.46 | 24.00 | Parma | 510.00 | Validado en 25/26–26/27 |
| roberto_de_zerbi | CM | 3 | Fabián Ruiz Peña | Paris S-G | 0.89 | Paris Saint-Germain | 1131.00 | 0.08 | 0.32 | 2.22 | 21.05 | Paris SG | 613.00 | Validado en 25/26–26/27 |
| roberto_de_zerbi | CM | 4 | Arthur Melo | Girona | 0.87 | — | — | — | — | — | — | — | — | Fuera de Big-5 / < Min |
| roberto_de_zerbi | CM | 5 | Seko Fofana | Rennes | 0.87 | Rennes | 655.00 | 0.14 | 0.00 | 0.68 | 33.33 | — | — | Validado en 25/26–26/27 |
| roberto_de_zerbi | CM | 6 | Nicolò Barella | Inter | 0.87 | Inter | 2517.00 | 0.11 | 0.29 | 1.43 | 14.29 | Inter | 1125.00 | Regresión / Baja Eficacia |
| roberto_de_zerbi | FB | 1 | Yan Couto | Dortmund | 1.08 | Dortmund | 997.00 | 0.18 | 0.18 | 2.16 | 44.44 | Como | 1126.00 | Validado en 25/26–26/27 |
| roberto_de_zerbi | FB | 2 | Alphonso Davies | Bayern Munich | 0.99 | — | — | — | — | — | — | Bayern Munich | 538.00 | Validado en 25/26–26/27 |
| roberto_de_zerbi | FB | 3 | Achraf Hakimi | Paris S-G | 0.98 | Paris Saint-Germain | 1375.00 | 0.13 | 0.13 | 1.57 | 33.33 | Paris SG | 837.00 | Validado en 25/26–26/27 |
| roberto_de_zerbi | FB | 4 | Konrad Laimer | Bayern Munich | 0.95 | Bayern Munich | 1994.00 | 0.14 | 0.41 | 1.89 | 47.06 | Bayern Munich | 607.00 | Validado en 25/26–26/27 |
| roberto_de_zerbi | FB | 5 | Jurriën Timber | Arsenal | 0.94 | Arsenal | 2454.00 | 0.11 | 0.18 | 2.16 | 28.00 | Arsenal | 637.00 | Validado en 25/26–26/27 |
| roberto_de_zerbi | FB | 6 | Przemysław Frankowski | Lens | 0.93 | Rennes | 1210.00 | 0.07 | 0.15 | 2.54 | 33.33 | Rennes | 762.00 | Validado en 25/26–26/27 |
| roberto_de_zerbi | ST | 1 | Mika Biereth | Monaco | 0.86 | Monaco | 1074.00 | 0.17 | 0.17 | 0.59 | 36.84 | — | — | Regresión / Baja Eficacia |
| roberto_de_zerbi | ST | 2 | Mateo Retegui | Atalanta | 0.85 | — | — | — | — | — | — | — | — | Fuera de Big-5 / < Min |
| roberto_de_zerbi | ST | 3 | Yoane Wissa | Brentford | 0.81 | — | — | — | — | — | — | Newcastle | 768.00 | Regresión / Baja Eficacia |
| roberto_de_zerbi | ST | 4 | Gonçalo Ramos | Paris S-G | 0.81 | Paris Saint-Germain | 1318.00 | 0.41 | 0.07 | 1.30 | 43.10 | Milan | 1296.00 | Regresión / Baja Eficacia |
| roberto_de_zerbi | ST | 5 | Tammy Abraham | Milan | 0.80 | — | — | — | — | — | — | — | — | Fuera de Big-5 / < Min |
| roberto_de_zerbi | ST | 6 | Myron Boadu | Bochum | 0.78 | — | — | — | — | — | — | — | — | Fuera de Big-5 / < Min |
| roberto_de_zerbi | W_AM | 1 | Luis Díaz | Liverpool | 0.92 | Bayern Munich | 2447.00 | 0.55 | 0.51 | 1.10 | 42.05 | Bayern Munich | 611.00 | Validado en 25/26–26/27 |
| roberto_de_zerbi | W_AM | 2 | Lamine Yamal | Barcelona | 0.92 | Barcelona | 2262.00 | 0.64 | 0.44 | 1.12 | 31.62 | Barcelona | 1232.00 | Validado en 25/26–26/27 |
| roberto_de_zerbi | W_AM | 3 | Rafael Leão | Milan | 0.91 | Milan | 1851.00 | 0.44 | 0.15 | 0.39 | 38.10 | — | — | Validado en 25/26–26/27 |
| roberto_de_zerbi | W_AM | 4 | Amad Diallo | Manchester Utd | 0.90 | Manchester Utd | 2341.00 | 0.08 | 0.12 | 1.46 | 43.40 | Manchester Utd | 475.00 | Validado en 25/26–26/27 |
| roberto_de_zerbi | W_AM | 5 | Maghnes Akliouche | Monaco | 0.89 | Monaco | 2400.00 | 0.22 | 0.22 | 1.65 | 39.58 | Paris SG | 686.00 | Validado en 25/26–26/27 |
| roberto_de_zerbi | W_AM | 6 | Vinicius Júnior | Real Madrid | 0.88 | Real Madrid | 2815.00 | 0.51 | 0.16 | 0.54 | 46.00 | Real Madrid | 955.00 | Validado en 25/26–26/27 |
| thomas_frank | CB | 1 | Leo Skiri Østigård | Rennes | 0.91 | Genoa | 2622.00 | 0.17 | 0.03 | 1.96 | 54.55 | — | — | Regresión / Baja Eficacia |
| thomas_frank | CB | 2 | Mickael Nade | Saint-Étienne | 0.89 | — | — | — | — | — | — | — | — | Fuera de Big-5 / < Min |
| thomas_frank | CB | 3 | Mohamed Abdelmoneim | Nice | 0.86 | — | — | — | — | — | — | — | — | Fuera de Big-5 / < Min |
| thomas_frank | CB | 4 | Yarek Gasiorowski | Valencia | 0.85 | — | — | — | — | — | — | — | — | Fuera de Big-5 / < Min |
| thomas_frank | CB | 5 | Mohammed Salisu | Monaco | 0.82 | Monaco | 1080.00 | 0.08 | 0.00 | 2.50 | 25.00 | — | — | Validado en 25/26–26/27 |
| thomas_frank | CB | 6 | Anthony Rouault | Rennes | 0.81 | Rennes | 1724.00 | 0.05 | 0.00 | 1.61 | 33.33 | Rennes | 900.00 | Regresión / Baja Eficacia |
| thomas_frank | CM | 1 | José Luis García Vayá | Valencia | 0.89 | Valencia | 2225.00 | 0.08 | 0.00 | 2.11 | 12.50 | Valencia | 1302.00 | Validado en 25/26–26/27 |
| thomas_frank | CM | 2 | Dani Ceballos | Real Madrid | 0.84 | — | — | — | — | — | — | Real Betis | 296.00 | Validado en 25/26–26/27 |
| thomas_frank | CM | 3 | Youri Tielemans | Aston Villa | 0.84 | Aston Villa | 1862.00 | 0.00 | 0.19 | 2.66 | 29.17 | Manchester Utd | 1025.00 | Validado en 25/26–26/27 |
| thomas_frank | CM | 4 | Nahuel Estévez | Parma | 0.83 | Parma | 1049.00 | 0.00 | 0.09 | 1.28 | 11.11 | — | — | Regresión / Baja Eficacia |
| thomas_frank | CM | 5 | Azor Matusiwa | Rennes | 0.83 | — | — | — | — | — | — | — | — | Fuera de Big-5 / < Min |
| thomas_frank | CM | 6 | Manuel Locatelli | Juventus | 0.81 | Juventus | 2994.00 | 0.03 | 0.06 | 3.12 | 26.09 | Juventus | 270.00 | Validado en 25/26–26/27 |
| thomas_frank | FB | 1 | Marcos Llorente | Atlético Madrid | 0.83 | Atlético Madrid | 2181.00 | 0.00 | 0.17 | 2.23 | 33.33 | Atlético Madrid | 1273.00 | Validado en 25/26–26/27 |
| thomas_frank | FB | 2 | Przemysław Frankowski | Lens | 0.82 | Rennes | 1210.00 | 0.07 | 0.15 | 2.54 | 33.33 | Rennes | 762.00 | Validado en 25/26–26/27 |
| thomas_frank | FB | 3 | Alessio Zerbin | Venezia | 0.81 | Cremonese | 1646.00 | 0.00 | 0.16 | 1.26 | 33.33 | Frosinone | 374.00 | Validado en 25/26–26/27 |
| thomas_frank | FB | 4 | Ki-Jana Hoever | Auxerre | 0.80 | — | — | — | — | — | — | — | — | Fuera de Big-5 / < Min |
| thomas_frank | FB | 5 | Maximilian Mittelstädt | Stuttgart | 0.79 | Stuttgart | 2186.00 | 0.25 | 0.16 | 3.17 | 51.61 | Stuttgart | 858.00 | Validado en 25/26–26/27 |
| thomas_frank | FB | 6 | Alexis Saelemaekers | Roma | 0.79 | Milan | 2788.00 | 0.10 | 0.10 | 2.19 | 25.58 | — | — | Validado en 25/26–26/27 |
| thomas_frank | ST | 1 | Alexander Sørloth | Atlético Madrid | 0.87 | Atlético Madrid | 1980.00 | 0.59 | 0.00 | 0.32 | 51.47 | — | — | Validado en 25/26–26/27 |
| thomas_frank | ST | 2 | Gonçalo Ramos | Paris S-G | 0.81 | Paris Saint-Germain | 1318.00 | 0.41 | 0.07 | 1.30 | 43.10 | Milan | 1296.00 | Regresión / Baja Eficacia |
| thomas_frank | ST | 3 | Serhou Guirassy | Dortmund | 0.80 | Dortmund | 2337.00 | 0.65 | 0.04 | 0.04 | 47.62 | Dortmund | 916.00 | Validado en 25/26–26/27 |
| thomas_frank | ST | 4 | Chuba Akpom | Lille | 0.79 | — | — | — | — | — | — | — | — | Fuera de Big-5 / < Min |
| thomas_frank | ST | 5 | Erling Haaland | Manchester City | 0.79 | Manchester City | 2953.00 | 0.82 | 0.24 | 0.34 | 46.83 | Manchester City | 1339.00 | Validado en 25/26–26/27 |
| thomas_frank | ST | 6 | Marcus Thuram | Inter | 0.79 | Inter | 1900.00 | 0.62 | 0.28 | 0.66 | 39.19 | Inter | 966.00 | Validado en 25/26–26/27 |
| thomas_frank | W_AM | 1 | Chidera Ejuke | Sevilla | 0.89 | Sevilla | 932.00 | 0.10 | 0.10 | 1.92 | 13.04 | Sevilla | 537.00 | Validado en 25/26–26/27 |
| thomas_frank | W_AM | 2 | Yankuba Minteh | Brighton | 0.88 | Brighton | 2391.00 | 0.11 | 0.15 | 1.95 | 26.83 | — | — | Regresión / Baja Eficacia |
| thomas_frank | W_AM | 3 | Jann-Fiete Arp | Holstein Kiel | 0.87 | — | — | — | — | — | — | — | — | Fuera de Big-5 / < Min |
| thomas_frank | W_AM | 4 | Takefusa Kubo | Real Sociedad | 0.86 | Real Sociedad | 1503.00 | 0.12 | 0.24 | 1.68 | 42.86 | Real Sociedad | 554.00 | Validado en 25/26–26/27 |
| thomas_frank | W_AM | 5 | Bukayo Saka | Arsenal | 0.86 | Arsenal | 2222.00 | 0.28 | 0.20 | 1.42 | 38.03 | Arsenal | 596.00 | Validado en 25/26–26/27 |
| thomas_frank | W_AM | 6 | Raphinha | Barcelona | 0.85 | Barcelona | 1380.00 | 0.85 | 0.20 | 0.78 | 36.92 | Barcelona | 1185.00 | Validado en 25/26–26/27 |

---

## 4. Actualización Semanal del Tracker de De Zerbi

Después de cada jornada de Premier League, ejecuta el pipeline incremental para re-ingerir datos FPL, actualizar las tablas Gold de Fase 6 y regenerar este addendum y sus figuras:

```bash
# Desde /home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit
.venv/bin/spurs-audit update-dezerbi

# Regenerar figuras y addendum de Fase 6
.venv/bin/python -m src.reporting.evolution_addendum
```

> **Nota metodológica:** La muestra de Roberto De Zerbi (`n = 10 PJ`, especialmente `n = 2` frente al Big 6) es temprana y debe interpretarse como señal direccional hasta completar una vuelta entera (`n ≥ 19`).
