# Handoff Report — Fase 1 (Worker-Ingestion) — 2026-12-20

**Estado: NO VALIDADO.** La Fase 2 (Silver/Gold) no se lanzó.

## 1. Extracción
Los 4 zips de `~/Downloads/` ya estaban extraídos en `data/bronze/kaggle/`. Los bytes son idénticos, así que no se sobrescribió nada.

| Zip | CSVs |
| --- | --- |
| archive.zip | cleaned_2017-18 … cleaned_2023-24 (7) |
| archive(1).zip | players_data(-light)-2026_2027 |
| archive(2).zip | players_data(-light)-2025_2026 |
| archive(3).zip | players_data(-light)-2024_2025 |

Se ignoran: las variantes `_light` y las temporadas 2017-18 a 2020-21 (fuera de alcance).

## 2. Esquemas detectados
| Esquema | Archivos | Columnas | Tablas FBref |
| --- | --- | --- | --- |
| Histórico (agregado, nombres en inglés) | cleaned_2021-22 … 2023-24 | 65 | Resumen mixto: sin touches por zona, sin SCA por tipo, pases cortos/largos solo como % |
| Sidorowicz 24/25 | players_data-2024_2025 | 267 | standard, shooting, passing, passing_types, gca, defense, possession, playing_time, misc, keeper(_adv) |
| Sidorowicz 25/26 y 26/27 | players_data-2025_2026, -2026_2027 | **102** | **Solo standard, keeper, shooting, playing_time, misc** |

## 3. Bronze generado (`data/bronze/season_totals/fbref_season_totals.parquet`)
16,069 filas en 5 ligas: 21/22 = 2,689 · 22/23 = 2,687 · 23/24 = 2,623 · 24/25 = 2,854 · 25/26 = 2,839 · 26/27 = 2,377.
Entidades: `player_id`, nombre, equipo, liga, posición y minutos al 100 % en todas las temporadas.

## 4. Verificación crítica: 26/27 (y 25/26)
`players_data-2026_2027.csv` **no trae ninguna columna** de Passing, Passing Types, Possession, GCA ni Defense.
Las únicas columnas útiles son: `Min`, `90s`, `Sh`, `SoT`, `Gls`, `TklW`, `Int`, `Crs`, `Fls`, `Fld`, `Off`.
25/26 tiene exactamente el mismo encabezado.

Disponibilidad de las métricas del contrato (`config/metrics_weights.yaml`):

| Métrica del contrato | 21/22–23/24 | 24/25 | 25/26–26/27 |
| --- | --- | --- | --- |
| pass_cmp_pct, progressive_passes/carries_per_90 | ✅ | ✅ | ❌ |
| tackles_won_pct, aerial_duels_won_pct, take_on_success_pct, clearances_per_90 | ✅ | ✅ | ❌ |
| npxg_per_90, npxg_per_shot | ✅ | ✅ | ❌ |
| *_per_100_touches (prog. passes/carries, sca, npxg, crosses, miscontrols_dispossessed, short_pass_att) | ❌ (sin touches) | ✅ | ❌ |
| progressive_passes_received_per_90, touches_att_pen_per_90, mid_3rd_touches_pct | ❌ | ✅ | ❌ |
| def_3rd_tackles_per_90, att_3rd_tackles_per_90 | ❌ | ✅ | ❌ |
| sca_live_pass_per_90, sca_dead_ball_per_90, crosses_into_pa_per_90 | ❌ | ✅ | ❌ |
| short_pass_cmp_pct | ⚠️ derivable de "% Short pass completed" (aún no mapeado) | ❌ | ❌ |
| short_pass_pct, long_pass_att_per_90, long_pass_pct_of_total | ❌ | ❌ (Sidorowicz no incluye Short/Medium/Long) | ❌ |
| xg_buildup_per_90, xg_chain_per_90 (Understat) | ❌ | ❌ | ❌ |
| defensive_actions_per_90 | ✅ | ✅ | ⚠️ solo TklW + Int |

Dealbreakers afectados en todas las temporadas: De Zerbi CB `short_pass_cmp_pct` y De Zerbi CM `xg_buildup_per_90`.
En 25/26–26/27 no se puede evaluar ningún dealbreaker.

## 5. Understat
`understat.com` responde HTTP 200 pero sirve la página de mantenimiento ("We will come back soon") tanto en `/league/EPL/2024` como en `/team/Tottenham/2025`.
Resultado: 0 filas de xGBuildup/xGChain y 0 `match_logs`. La caché `_http_cache/understat/` está vacía.

## 6. Match logs Spurs / Brentford
`fbref_match_logs.parquet` = **0 filas**: los CSVs de Kaggle son totales de temporada y `data/bronze/raw_exports/` está vacío.
Sin match logs no se pueden calcular las medias móviles de 5 partidos, ni correr LightGBM/GroupKFold, ni el shrinkage por partido.

## 7. Higiene
- Se eliminó el Bronze sintético que quedaba en `season_totals/` y `match_logs/`. Era byte-idéntico a `_synthetic_backup/`, que sigue intacto.
- ⚠️ `pytest` (test_pipeline) reescribe `data/bronze/` con datos sintéticos. No correrlo hasta aislarlo en un directorio temporal.

---

# Actualización 2026-12-20 — Fase 1 cerrada (alcance dual) y Fase 2 ejecutada

## Fuentes descartadas
- **Exportaciones manuales de FBref 25/26 y 26/27** (passing, gca, defense, possession): las 8 tablas tienen el formato correcto, pero todas sus columnas avanzadas están al 0 % (solo `Ast`, `TklW` e `Int` traen datos). FBref ya no publica esas métricas. No se ingirieron.
- **Sofascore**: HTTP 403. **WhoScored**: timeout. **FotMob**: HTTP 403 `TURNSTILE_SILENT`. **Understat**: en mantenimiento.

## Alcance dual (`config/leagues_seasons.yaml → analysis_scope`)
| Alcance | Temporadas | Fuentes | Tablas Gold |
| --- | --- | --- | --- |
| `full_contract` | 21/22–24/25 | Kaggle FBref | Talent, Fit, Dealbreakers, Benchmarks |
| `evolution` | 25/26–26/27 | Kaggle básico + FPL (vaastav) | `gold_fpl_*`, `gold_evolution_kaggle_basic` |

FPL cubre de 22/23 a 26/27, así que también aporta el histórico de validación (Postecoglou 24/25 → Frank 25/26 → De Zerbi 26/27).

## Correcciones de calidad aplicadas
1. **Percentil NULL**: si una métrica no se publicó en una temporada, su percentil queda NULL. Antes, `PERCENT_RANK` daba percentil 0 y vetaba a la posición entera: todos los CB con De Zerbi en 24/25 y todos los CM con Frank en 21/22–23/24.
2. **xG de FPL 22/23**: en las GW1–15 el xG venía como 0.0 en lugar de no publicado (FPL lanzó el xG en la GW16). Ahora es NULL.
3. **Match logs de FBref con esquema antiguo**: se actualizan al esquema vigente rellenando con NULL, nunca con 0.
4. **Tablas sintéticas de la Fase 3 antigua**: se eliminaron de `tactical_audit.duckdb` (`gold_lgbm_*`, `gold_scouting_recommendations`, `gold_squad_audit_verdicts`, `gold_player_clusters`, `gold_de_zerbi_shrunk_scores`).

## Peso del perfil calculable con datos reales (|peso| con métrica disponible)
| Perfil | CB | FB | CM | W_AM | ST |
| --- | --- | --- | --- | --- | --- |
| Talent 21/22–23/24 | 0.80 | 0.30 | 0.35 | 0.30 | 0.40 |
| Talent 24/25 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Frank 21/22–23/24 | 0.50 | 0.20 | 0.25 | 0.25 | 0.75 |
| Frank 24/25 | 0.70 | 0.85 | 0.80 | 0.85 | 1.00 |
| De Zerbi 21/22–23/24 | 0.80 | 0.50 | 0.42 | 0.25 | 0.45 |
| De Zerbi 24/25 | 0.56 | 0.65 | 0.79 | 1.00 | 0.80 |

24/25 es la única temporada fiable para el contrato completo. En 21/22–23/24 faltan toques, tercios y tipos de SCA.

## Equipo por temporada (FPL, `gold_fpl_team_season`)
| Equipo | Temporada | Era | PJ | Pts/PJ | GF/PJ | GC/PJ | xG/PJ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Spurs | 24/25 | Postecoglou | 38 | 1.00 | 1.68 | 1.71 | 1.58 |
| Spurs | 25/26 | Frank | 38 | 1.08 | 1.26 | 1.50 | 1.09 |
| Spurs | 26/27 | De Zerbi (GW1–10) | 10 | 1.20 | 1.00 | 1.10 | 1.24 |
| Brentford | 24/25 | Frank | 38 | 1.47 | 1.74 | 1.50 | 1.61 |
