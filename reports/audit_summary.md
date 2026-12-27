# Auditoría Táctica de Plantilla — Tottenham Hotspur (2024/25 → 2026/27)

Informe ejecutivo generado automáticamente a partir de las tablas Gold en `data/gold/tactical_audit.duckdb`.
Evalúa la compatibilidad estructural de la plantilla de Tottenham Hotspur bajo **Thomas Frank** (autopsia 2025/26) y **Roberto De Zerbi** (adaptación 2026/27 GW1–10), junto con scouting Big-5 y compatibilidad de entrenadores.

## 1. Distancia Táctica entre Clubes (Centroides 2024/25)

Distancia euclidiana z ponderada **Spurs vs. Brentford** = `1.674` (Ranking **#35** de 190 pares Premier League; `18.4%` más distante que la mediana; similitud coseno = `0.651`).

| Team_A | Team_B | Euc_Z_Weighted | Rank |
| --- | --- | --- | --- |
| Leicester City | Manchester City | 5.67 | 190 |
| Ipswich Town | Manchester City | 5.36 | 189 |
| Everton | Manchester City | 5.05 | 188 |
| Leicester City | Liverpool | 4.96 | 187 |
| Manchester City | Nott'ham Forest | 4.90 | 186 |
| Crystal Palace | Manchester City | 4.78 | 185 |
| Ipswich Town | Liverpool | 4.54 | 184 |
| Manchester City | Wolves | 4.47 | 183 |

## 2. Auditoría de Plantilla — Thomas Frank (`2024-2025` Baseline)

Clasificación en cuatro veredictos (`Intocable`, `Activo Desperdiciado`, `Soldado de Sistema`, `Lastre Estructural`) y delta real de minutos FPL en `2025-2026`.

| Jugador | Pos | Mins | Talento_Pct | Frank_Fit_Pct | Flag | Veredicto | Delta_Min_2526 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pedro Porro | FB | 2610 | 92.20 | 89.20 | No | Intocable | 187 |
| Cristian Romero | CB | 1416 | 92.00 | 73.20 | No | Intocable | 453 |
| Destiny Udogie | FB | 1924 | 89.80 | 60.20 | No | Intocable | -588 |
| Son Heung-min | W_AM | 2110 | 87.90 | 62.60 | No | Intocable | -2106 |
| Dejan Kulusevski | W_AM | 2389 | 82.40 | 68.20 | No | Intocable | -2386 |
| Djed Spence | FB | 1792 | 80.40 | 69.90 | No | Intocable | 259 |
| Rodrigo Bentancur | CM | 1645 | 67.50 | 70.80 | No | Intocable | 240 |
| Micky van de Ven | CB | 1015 | 61.50 | 2.10 | Sí | Activo Desperdiciado | 2027 |
| Brennan Johnson | W_AM | 2177 | 55.00 | 49.60 | No | Activo Desperdiciado | -1569 |
| Ben Davies | CB | 1331 | 45.60 | 24.10 | Sí | Lastre Estructural | -1193 |
| Kevin Danso | CB | 842 | 45.10 | 68.70 | No | Soldado de Sistema | 647 |
| Dominic Solanke | ST | 2201 | 43.20 | 43.20 | No | Lastre Estructural | -1202 |
| Lucas Bergvall | CM | 1212 | 41.30 | 62.00 | No | Soldado de Sistema | -245 |
| James Maddison | W_AM | 1809 | 38.10 | 55.40 | No | Soldado de Sistema | -1765 |
| Radu Drăgușin | CB | 1252 | 37.40 | 18.80 | No | Lastre Estructural | -735 |
| Pape Matar Sarr | CM | 1913 | 35.60 | 39.20 | No | Lastre Estructural | -513 |
| Mathys Tel | W_AM | 911 | 27.60 | 57.90 | No | Soldado de Sistema | 426 |
| Wilson Odobert | W_AM | 850 | 21.50 | 43.10 | No | Lastre Estructural | 129 |
| Yves Bissouma | CM | 1408 | 21.40 | 80.30 | No | Soldado de Sistema | -796 |
| Archie Gray | CM | 1751 | 2.10 | 30.20 | Sí | Lastre Estructural | -279 |

## 3. Auditoría de Plantilla — Roberto De Zerbi (`2024-2025` Baseline)

| Jugador | Pos | Mins | Talento_Pct | DeZerbi_Fit_Pct | Flag | Veredicto | Motivo_Flag |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pedro Porro | FB | 2610 | 92.20 | 85.80 | No | Intocable |  |
| Cristian Romero | CB | 1416 | 92.00 | 87.30 | No | Intocable |  |
| Destiny Udogie | FB | 1924 | 89.80 | 94.60 | No | Intocable |  |
| Son Heung-min | W_AM | 2110 | 87.90 | 84.50 | Sí | Activo Desperdiciado | take_on_success_pct: Sin capacidad para fijar y superar rivales en 1v1 |
| Dejan Kulusevski | W_AM | 2389 | 82.40 | 86.60 | Sí | Activo Desperdiciado | take_on_success_pct: Sin capacidad para fijar y superar rivales en 1v1 |
| Djed Spence | FB | 1792 | 80.40 | 87.00 | No | Intocable |  |
| Rodrigo Bentancur | CM | 1645 | 67.50 | 70.80 | No | Intocable |  |
| Micky van de Ven | CB | 1015 | 61.50 | 74.80 | No | Intocable |  |
| Brennan Johnson | W_AM | 2177 | 55.00 | 45.00 | No | Activo Desperdiciado |  |
| Ben Davies | CB | 1331 | 45.60 | 62.10 | No | Soldado de Sistema |  |
| Kevin Danso | CB | 842 | 45.10 | 43.00 | No | Lastre Estructural |  |
| Dominic Solanke | ST | 2201 | 43.20 | 63.60 | No | Soldado de Sistema |  |
| Lucas Bergvall | CM | 1212 | 41.30 | 41.30 | No | Lastre Estructural |  |
| James Maddison | W_AM | 1809 | 38.10 | 60.50 | No | Soldado de Sistema |  |
| Radu Drăgușin | CB | 1252 | 37.40 | 45.40 | No | Lastre Estructural |  |
| Pape Matar Sarr | CM | 1913 | 35.60 | 45.80 | No | Lastre Estructural |  |
| Mathys Tel | W_AM | 911 | 27.60 | 18.20 | Sí | Lastre Estructural | take_on_success_pct: Sin capacidad para fijar y superar rivales en 1v1 |
| Wilson Odobert | W_AM | 850 | 21.50 | 60.30 | No | Soldado de Sistema |  |
| Yves Bissouma | CM | 1408 | 21.40 | 31.80 | No | Lastre Estructural |  |
| Archie Gray | CM | 1751 | 2.10 | 2.10 | Sí | Lastre Estructural | passes_into_final_third_per_90: Nula participación en la gestación posicional |

## 4. Adaptación 2026/27 GW1–10 — Empirical Bayes Shrinkage

Control de muestra pequeña sobre las primeras 10 jornadas de De Zerbi en FPL (`bps_per_90` crudo vs. estimación Empirical Bayes con intervalo de credibilidad del 95%).

| Jugador | Pos | PJ | Mins | BPS90_Raw | BPS90_EB | CI_Low | CI_High | Muestra_Peq |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Jan Paul van Hecke | DEF | 10 | 900 | 18.30 | 17.00 | 12.23 | 21.76 | No |
| Antonín Kinský | GK | 10 | 900 | 16.80 | 16.77 | 12.04 | 21.50 | No |
| Sandro Tonali | MID | 10 | 877 | 17.96 | 17.64 | 12.38 | 22.91 | No |
| Micky van de Ven | DEF | 9 | 736 | 17.36 | 16.34 | 11.32 | 21.36 | No |
| Archie Gray | MID | 9 | 712 | 17.06 | 17.08 | 11.46 | 22.70 | No |
| Andrew Robertson | DEF | 9 | 664 | 20.06 | 17.66 | 12.51 | 22.81 | No |
| Omar Marmoush | FWD | 9 | 653 | 15.02 | 16.58 | 10.66 | 22.50 | No |
| Mohammed Kudus | MID | 9 | 534 | 24.78 | 21.05 | 14.95 | 27.15 | Sí |
| Mateus Fernandes | MID | 10 | 513 | 21.05 | 19.09 | 12.93 | 25.26 | Sí |
| Dominic Solanke-Mitchell | FWD | 10 | 487 | 16.82 | 17.76 | 11.32 | 24.21 | Sí |
| Mathys Tel | MID | 8 | 477 | 20.00 | 18.51 | 12.23 | 24.79 | Sí |
| Rodrigo Bentancur | MID | 7 | 406 | 17.07 | 17.08 | 10.55 | 23.61 | Sí |
| Pedro Porro Sauceda | DEF | 6 | 332 | 18.43 | 16.28 | 10.39 | 22.17 | Sí |
| Sávio Moreira de Oliveira | MID | 4 | 330 | 22.91 | 19.40 | 12.56 | 26.24 | Sí |
| Conor Gallagher | MID | 8 | 316 | 21.36 | 18.74 | 11.84 | 25.64 | Sí |
| James Maddison | MID | 6 | 193 | 34.97 | 22.07 | 14.55 | 29.58 | Sí |
| Marcos Senesi Barón | DEF | 2 | 178 | 11.12 | 14.26 | 7.89 | 20.62 | Sí |
| Destiny Udogie | DEF | 5 | 172 | 14.65 | 15.04 | 8.65 | 21.43 | Sí |

## 5. Autopsia Predictiva (Brentford Ridge + SHAP)

Contribuciones SHAP individuales sobre las 12 métricas comunes entre Brentford y Tottenham 2024/25.

| Jugador | Pos | Pred_Frank | Driver_Positivo | SHAP_Pos | Driver_Negativo | SHAP_Neg |
| --- | --- | --- | --- | --- | --- | --- |
| Brennan Johnson | W_AM | 0.58 | npxg_per_90 | 0.02 | clearances_per_90 | -0.01 |
| James Maddison | W_AM | 0.58 | npxg_per_90 | 0.01 | progressive_passes_per_90 | -0.00 |
| Kevin Danso | CB | 0.57 | clearances_per_90 | 0.01 | npxg_per_shot | -0.01 |
| Rodrigo Bentancur | CM | 0.56 | clearances_per_90 | 0.00 | npxg_per_shot | -0.01 |
| Pape Matar Sarr | CM | 0.56 | npxg_per_90 | 0.02 | clearances_per_90 | -0.01 |
| Djed Spence | FB | 0.56 | take_on_success_pct | 0.01 | npxg_per_90 | -0.01 |
| Cristian Romero | CB | 0.55 | npxg_per_90 | 0.02 | take_on_success_pct | -0.01 |
| Ben Davies | CB | 0.55 | take_on_success_pct | 0.02 | npxg_per_90 | -0.01 |
| Dominic Solanke | ST | 0.55 | pass_cmp_pct | 0.00 | clearances_per_90 | -0.00 |
| Lucas Bergvall | CM | 0.55 | tackles_won_pct | 0.00 | npxg_per_90 | -0.01 |
| Son Heung-min | W_AM | 0.55 | sca_per_90 | 0.00 | take_on_success_pct | -0.00 |
| Yves Bissouma | CM | 0.54 | clearances_per_90 | 0.01 | npxg_per_90 | -0.01 |
| Wilson Odobert | W_AM | 0.54 | tackles_won_pct | 0.01 | npxg_per_90 | -0.01 |
| Archie Gray | CM | 0.54 | clearances_per_90 | 0.01 | npxg_per_90 | -0.02 |
| Micky van de Ven | CB | 0.54 | pass_cmp_pct | 0.00 | clearances_per_90 | -0.01 |
| Mathys Tel | W_AM | 0.54 | tackles_won_pct | 0.01 | take_on_success_pct | -0.01 |
| Pedro Porro | FB | 0.54 | sca_per_90 | 0.00 | npxg_per_shot | -0.01 |
| Destiny Udogie | FB | 0.53 | pass_cmp_pct | 0.00 | clearances_per_90 | -0.01 |
| Dejan Kulusevski | W_AM | 0.53 | sca_per_90 | 0.00 | clearances_per_90 | -0.01 |
| Radu Drăgușin | CB | 0.49 | pass_cmp_pct | 0.00 | take_on_success_pct | -0.02 |

## 6. Recomendaciones de Scouting Big-5 (`gold_scouting_recommendations`)

### Top 3 por Posición — Roberto De Zerbi
| Pos | Rank | Jugador | Club | Liga | Edad | Talento_Pct | Fit_Pct | Cosine | Perfect_Fit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CB | 1 | Lilian Brassier | Rennes | FRA-Ligue 1 | 24.00 | 98.40 | 95.00 | 1.00 | 106.70 |
| CB | 2 | Arthur Theate | Eint Frankfurt | GER-Bundesliga | 24.00 | 76.90 | 95.50 | 0.99 | 104.20 |
| CB | 3 | Facundo Medina | Lens | FRA-Ligue 1 | 25.00 | 85.70 | 95.20 | 0.98 | 101.70 |
| CM | 1 | Mattéo Guendouzi | Lazio | ITA-Serie A | 25.00 | 100.00 | 100.00 | 0.91 | 93.00 |
| CM | 2 | Adrian Bernabe | Parma | ITA-Serie A | 23.00 | 92.20 | 94.50 | 0.97 | 92.20 |
| CM | 3 | Fabián Ruiz Peña | Paris S-G | FRA-Ligue 1 | 28.00 | 97.40 | 96.00 | 0.85 | 88.90 |
| FB | 1 | Yan Couto | Dortmund | GER-Bundesliga | 22.00 | 96.70 | 98.20 | 1.00 | 107.60 |
| FB | 2 | Alphonso Davies | Bayern Munich | GER-Bundesliga | 23.00 | 97.30 | 97.30 | 0.96 | 99.20 |
| FB | 3 | Achraf Hakimi | Paris S-G | FRA-Ligue 1 | 25.00 | 97.60 | 98.50 | 0.96 | 98.40 |
| ST | 1 | Mika Biereth | Monaco | FRA-Ligue 1 | 21.00 | 96.60 | 97.70 | 0.80 | 85.80 |
| ST | 2 | Mateo Retegui | Atalanta | ITA-Serie A | 25.00 | 78.40 | 96.60 | 0.83 | 84.50 |
| ST | 3 | Yoane Wissa | Brentford | ENG-Premier League | 27.00 | 81.80 | 86.40 | 0.76 | 81.20 |
| W_AM | 1 | Luis Díaz | Liverpool | ENG-Premier League | 27.00 | 96.70 | 95.20 | 0.94 | 92.50 |
| W_AM | 2 | Lamine Yamal | Barcelona | ESP-La Liga | 17.00 | 93.30 | 98.50 | 0.91 | 91.60 |
| W_AM | 3 | Rafael Leão | Milan | ITA-Serie A | 25.00 | 96.00 | 94.60 | 0.92 | 91.00 |

### Top 3 por Posición — Thomas Frank
| Pos | Rank | Jugador | Club | Liga | Edad | Talento_Pct | Fit_Pct | Cosine | Perfect_Fit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CB | 1 | Leo Skiri Østigård | Rennes | FRA-Ligue 1 | 24.00 | 85.90 | 95.00 | 0.98 | 91.40 |
| CB | 2 | Mickael Nade | Saint-Étienne | FRA-Ligue 1 | 25.00 | 84.40 | 98.90 | 0.88 | 89.20 |
| CB | 3 | Mohamed Abdelmoneim | Nice | FRA-Ligue 1 | 25.00 | 91.50 | 83.80 | 0.88 | 85.90 |
| CM | 1 | José Luis García Vayá | Valencia | ESP-La Liga | 25.00 | 92.40 | 97.90 | 0.87 | 88.70 |
| CM | 2 | Dani Ceballos | Real Madrid | ESP-La Liga | 27.00 | 98.60 | 93.60 | 0.77 | 84.40 |
| CM | 3 | Youri Tielemans | Aston Villa | ENG-Premier League | 27.00 | 86.00 | 91.20 | 0.81 | 83.70 |
| FB | 1 | Marcos Llorente | Atlético Madrid | ESP-La Liga | 29.00 | 79.20 | 72.00 | 0.90 | 82.60 |
| FB | 2 | Przemysław Frankowski | Lens | FRA-Ligue 1 | 29.00 | 95.80 | 81.90 | 0.75 | 81.60 |
| FB | 3 | Alessio Zerbin | Venezia | ITA-Serie A | 25.00 | 79.80 | 91.90 | 0.77 | 81.40 |
| ST | 1 | Alexander Sørloth | Atlético Madrid | ESP-La Liga | 28.00 | 90.90 | 100.00 | 0.88 | 87.50 |
| ST | 2 | Gonçalo Ramos | Paris S-G | FRA-Ligue 1 | 23.00 | 97.70 | 98.90 | 0.76 | 80.70 |
| ST | 3 | Serhou Guirassy | Dortmund | GER-Bundesliga | 28.00 | 83.00 | 89.80 | 0.71 | 79.50 |
| W_AM | 1 | Chidera Ejuke | Sevilla | ESP-La Liga | 26.00 | 81.60 | 90.20 | 0.97 | 88.60 |
| W_AM | 2 | Yankuba Minteh | Brighton | ENG-Premier League | 20.00 | 75.10 | 95.60 | 0.90 | 87.60 |
| W_AM | 3 | Jann-Fiete Arp | Holstein Kiel | GER-Bundesliga | 24.00 | 87.70 | 79.10 | 0.96 | 86.90 |

## 7. Compatibilidad de Entrenadores (`gold_manager_recommendations`)

| Rank | DT_2425 | Club | Liga | Squad_Pos_Fit | CB | FB | CM | W_AM | ST |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Bruno Génésio | Lille | FRA-Ligue 1 | 0.19 | 0.00 | 0.35 | 0.29 | 0.19 | -0.30 |
| 2 | Luis Enrique | Paris S-G | FRA-Ligue 1 | 0.18 | 0.12 | 0.21 | -0.17 | 0.18 | -0.12 |
| 3 | Gian Piero Gasperini | Atalanta | ITA-Serie A | 0.18 | 0.08 | 0.20 | -0.17 | 0.19 | -0.03 |
| 4 | Vincent Kompany | Bayern Munich | GER-Bundesliga | 0.18 | 0.04 | 0.21 | -0.14 | 0.15 | 0.25 |
| 5 | Sebastian Hoeneß | Stuttgart | GER-Bundesliga | 0.17 | 0.10 | 0.20 | 0.08 | 0.11 | 0.16 |
| 6 | Marco Baroni | Lazio | ITA-Serie A | 0.17 | 0.03 | 0.27 | 0.10 | 0.02 | 0.06 |
| 7 | Antonio Conte | Napoli | ITA-Serie A | 0.16 | 0.02 | 0.20 | 0.19 | 0.12 | -0.06 |
| 8 | Míchel | Girona | ESP-La Liga | 0.16 | 0.16 | 0.17 | 0.19 | 0.18 | -0.24 |
| 9 | Roberto De Zerbi | Marseille | FRA-Ligue 1 | 0.15 | -0.02 | -0.08 | -0.00 | 0.14 | 0.68 |
| 10 | Hansi Flick | Barcelona | ESP-La Liga | 0.15 | -0.02 | 0.09 | -0.12 | 0.15 | 0.29 |
| 33 | Thomas Frank | Brentford | ENG-Premier League | 0.01 | -0.14 | -0.21 | 0.21 | 0.10 | 0.25 |
| 69 | José Bordalás | Getafe | ESP-La Liga | -0.25 | -0.10 | -0.19 | -0.29 | -0.22 | -0.28 |

## Nota Metodológica

1. **Doble alcance temporal (`full_contract` vs. `evolution`):** La evaluación estructural completa (talento intrínseco por 100 toques, fit táctico por centroides y scouting Big-5) se ejecuta sobre el corte `full_contract` de la temporada **2024-2025** (100% de cobertura en las 26 métricas activas de Opta/FBref). La evolución longitudinal **2025-2026 → 2026-2027 GW1–10** utiliza exclusivamente registros partido a partido de **FPL** (`silver_fpl_match_logs`, `gold_de_zerbi_shrunk_scores`).
2. **Caso Mathys Tel (24/25 vs. 26/27):** En la muestra base **2024-2025** (911 minutos, cesión), **Mathys Tel** registra un `28.3%` de éxito en regates (`take_on_success_pct`), lo que activa alertas/bajo talento en el corte 24/25. Esto **no** refleja necesariamente su salto real en el 1v1 durante la campaña 2026/27, ya que **FBref retiró las estadísticas de posesión de Opta a partir de 2025/26+** y el pipeline evita imputar métricas inexistentes.
3. **Divergencia de perfiles — Mateus Fernandes vs. Jan Paul van Hecke:** El modelo diferencia explícitamente la aptitud por sistema táctico. **Mateus Fernandes** (Southampton 24/25) encaja en un **89.8% Frank Fit** gracias a su perfil de recorrido vertical y trabajo sin balón, mientras que **Jan Paul van Hecke** (Brighton 24/25) destaca con **97.6% De Zerbi Fit** por su volumen y precisión en salida asociativa bajo presión.

## Figuras Generadas

- `reports/figures/squad_audit_quadrants_2d.png`
- `reports/figures/rolling_adaptation_and_shrinkage.png`
- `reports/figures/tactical_radar_profiles.png`
- `reports/figures/lgbm_shap_frank_autopsy.png`

---

## 8. Actualización en Vivo — Spurs 2026/27 (FPL API, 26 Dic 2026)

Datos en vivo extraídos desde `live_fpl_2627_players` en `data/gold/tactical_audit.duckdb` (`team_name = 'Spurs'`, `minutes >= 200`, ordenados por `bps_per_90` descendente).

> **Destacado de la actualización — Luca Williams-Barnett:** 5 titularidades (`starts`), 413 minutos, 1 gol y 1 asistencia (`0.41 xGI/90`, `24.41 BPS/90`), posicionándose como el **2.º mejor registro de BPS/90** entre los jugadores de Tottenham con al menos 200 minutos disputados.

| Jugador | Pos | Starts | Min | G | A | xGI/90 | BPS/90 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| James Maddison | MID | 8 | 638 | 5 | 0 | 0.53 | 32.73 |
| Luca Williams-Barnett | MID | 5 | 413 | 1 | 1 | 0.41 | 24.41 |
| Sávio Moreira de Oliveira | MID | 4 | 355 | 0 | 0 | 0.39 | 22.06 |
| Mohammed Kudus | MID | 11 | 1092 | 1 | 4 | 0.27 | 21.92 |
| Andrew Robertson | DEF | 12 | 1012 | 0 | 4 | 0.24 | 21.17 |
| Lucas Bergvall | MID | 2 | 250 | 1 | 0 | 0.18 | 20.52 |
| Destiny Udogie | DEF | 5 | 451 | 0 | 0 | 0.17 | 20.35 |
| Mateus Fernandes | MID | 10 | 874 | 0 | 1 | 0.16 | 19.77 |
| Mathys Tel | MID | 7 | 581 | 1 | 0 | 0.22 | 19.67 |
| Conor Gallagher | MID | 5 | 471 | 1 | 0 | 0.34 | 19.49 |
| Jan Paul van Hecke | DEF | 16 | 1395 | 2 | 0 | 0.19 | 19.23 |
| Marcos Senesi Barón | DEF | 3 | 358 | 0 | 0 | 0.05 | 18.85 |
| Antonín Kinský | GK | 17 | 1530 | 0 | 0 | 0.00 | 18.47 |
| Archie Gray | MID | 11 | 974 | 1 | 0 | 0.13 | 17.83 |
| Pedro Porro Sauceda | DEF | 10 | 825 | 0 | 1 | 0.31 | 17.56 |

## 9. Vuelta 1 — Comparativa ML Clásico vs. PyTorch (`LightGBM` vs. `TacticalMLP`)

Evaluación estrictamente libre de fuga (`GroupKFold(n_splits=5)` agrupado por `player_id`, `StandardScaler` ajustado dentro de cada fold para el MLP) sobre `silver_fpl_match_logs` (Brentford, `era_role = 'train_frank'`, 1.268 filas, 51 jugadores únicos, target `bps_per_90`). Fuente: `reports/model_comparison_lgbm_vs_mlp.json`.

| Modelo | OOF $R^2$ | OOF RMSE | OOF Spearman $\rho$ |
| --- | --- | --- | --- |
| LightGBM | 0.7049 | 6.2443 | 0.7940 |
| PyTorch `TacticalMLP` | 0.7391 | 5.8716 | 0.7961 |

**Conclusión clave:** `TacticalMLP` supera a `LightGBM` en todas las métricas fuera de muestra (`R² = 0.7391` frente a `0.7049`, reducción de RMSE de `6.2443` a `5.8716` y leve mejora en correlación de rangos Spearman $\rho$ de `0.7940` a `0.7961`).

<!-- EXECUTIVE_REPORT_2027_START -->

---

## 10. Winter 2027 European Shortlist (9 Live Leagues)

Highlight: **Samu Aghehowa (FC Porto, `PPL`)** — 9 PJ, 4 goles, 1 asistencia (`0.44 G/PJ`).

| League | Player | Club | PJ | G | A | G/PJ |
| --- | --- | --- | --- | --- | --- | --- |
| BL1 | Patrik Schick | Bayer 04 Leverkusen | 14 | 14 | 2 | 1.00 |
| CL | Kylian Mbappé | Real Madrid CF | 6 | 8 | 2 | 1.33 |
| DED | Thom van Bergen | FC Groningen | 17 | 13 | 5 | 0.76 |
| ELC | William Lankshear | Middlesbrough FC | 7 | 16 | 0 | 2.29 |
| FL1 | Esteban Lepaul | Stade Rennais FC 1901 | 11 | 12 | 2 | 1.09 |
| PD | Raphinha | FC Barcelona | 17 | 24 | 4 | 1.41 |
| PL | Erling Haaland | Manchester City FC | 17 | 16 | 1 | 0.94 |
| PPL | Vangelis Pavlidis | Sport Lisboa e Benfica | 15 | 18 | 5 | 1.20 |
| SA | Donyell Malen | AS Roma | 15 | 14 | 3 | 0.93 |

![European Live Scorers Shortlist](figures/europe_2627_scorers_shortlist.png)

## 11. Loan Army & Academy Watch (2027/28)

| Perfil | Club | Muestra | Producción | Alerta / Hallazgo |
| --- | --- | --- | --- | --- |
| **Mikey Moore** | 1. FC Köln | 804 min (Bundesliga) | `0.45 G+A/90` | Alerta de intensidad defensiva (`7.4°` pct) |
| **Luca Williams-Barnett** | Tottenham Hotspur | 5 starts, 413 min | `1G/1A`, `0.41 xGI/90`, `24.41 BPS/90` | #2 en `BPS/90` del plantel (≥200 min) |

## 12. Spurs 2026/27 — Load vs. Efficiency Matrix

Medianas del plantel (`min >= 150`): `844` min | `19.36` BPS/90.

- **Core High-Load:** Mohammed Kudus (21.9), Andrew Robertson (21.2), Mateus Fernandes (19.8)
- **Underused High-Efficiency:** James Maddison (32.7), Luca Williams-Barnett (24.4), Sávio Moreira de Oliveira (22.1), Lucas Bergvall (20.5)
- **High-Load / Low-Output:** Dominic Solanke-Mitchell (14.8), Omar Marmoush (16.7), Micky van de Ven (17.3), Sandro Tonali (17.4)

![Spurs Load vs Efficiency Matrix](figures/spurs_2627_load_vs_efficiency.png)

## 13. Model Autopsy (`PyTorch TacticalMLP` vs. `LightGBM`)

- **PyTorch `TacticalMLP` (PRIMARY):** `R² = 0.7391` | `RMSE = 5.8716` | `Spearman ρ = 0.7961`
- **LightGBM (Baseline):** `R² = 0.7049` | `RMSE = 6.2443` | `Spearman ρ = 0.7940`
- **Error Audit:** Ambos modelos concentran sus mayores residuos absolutos en partidos atípicos de alto techo ofensivo (e.g. *Kevin Schade*, *Bryan Mbeumo*, *Yoane Wissa*), donde `TacticalMLP` reduce el error máximo en casi 10 puntos de `BPS/90` respecto a `LightGBM` (`47.75` vs `57.50`).

<!-- EXECUTIVE_REPORT_2027_END -->
