# Auditoría Táctica del Tottenham Hotspur: Por qué el Proyecto Thomas Frank Colapsó (y Qué Dicen Realmente los Datos sobre Roberto De Zerbi)

> **Investigación basada en datos · Arquitectura Medallion (Bronze/Silver/Gold en DuckDB)**  
> **Universo:** 1,701 jugadores de las 5 Grandes Ligas (FBref 2024/25, ≥ 450 min) · 190 pares de clubes Premier League · Datos reales FPL 2022/23–2026/27 (GW1–10 en 26/27) · 70 sistemas europeos evaluados.

---

## Índice de Contenidos

1. [Resumen Ejecutivo & Hallazgos Contraintuitivos](#1-resumen-ejecutivo--hallazgos-contraintuitivos)
2. [Por qué Thomas Frank era un Mal Fit (La Autopsia)](#2-por-qué-thomas-frank-era-un-mal-fit-la-autopsia)
3. [Contrafactual: Qué jugadores le hubieran funcionado a Frank en Tottenham](#3-contrafactual-qué-jugadores-le-hubieran-funcionado-a-frank-en-tottenham)
4. [Los Entrenadores que SÍ encajaban con la plantilla 24/25 (Suggested Manager Analysis)](#4-los-entrenadores-que-sí-encajaban-con-la-plantilla-2425-suggested-manager-analysis)
5. [Upgrades Reales: Qué jugadores hubieran mejorado al equipo](#5-upgrades-reales-qué-jugadores-hubieran-mejorado-al-equipo)
6. [Evaluación de los Fichajes Nuevos (Olas 2025/26 y 2026/27) sobre el molde 2024/25](#6-evaluación-de-los-fichajes-nuevos-olas-202526-y-202627-sobre-el-molde-202425)
7. [Consistencia Individual (BPS/IQR) y Splits Contextuales (25/26 vs. 26/27)](#7-consistencia-individual-bpsiqr-y-splits-contextuales-2526-vs-2627)
8. [Aislamiento del "Factor Lesiones" (2025/26): Táctica vs. Enfermería](#8-aislamiento-del-factor-lesiones-202526-táctica-vs-enfermería)
9. [Validación Out-of-Sample del Scouting k-NN en Europa (25/26–26/27)](#9-validación-out-of-sample-del-scouting-k-nn-en-europa-25262627)
10. [Operación Semanal: Tracker Vivo de la Era De Zerbi](#10-operación-semanal-tracker-vivo-de-la-era-de-zerbi)

---

## 1. Resumen Ejecutivo & Hallazgos Contraintuitivos

Cuando un equipo despide a un entrenador de posesión extrema (Ange Postecoglou) y apuesta por un técnico pragmático admirado por toda la Premier League (Thomas Frank), la narrativa cómoda es obvia: *“chocaron dos filosofías opuestas”*. Esta auditoría nació para comprobar si los datos respaldaban esa tesis — y **la evidencia obligó a corregir varias intuiciones iniciales**.

Los cinco hallazgos más afilados (incluidas las sorpresas que contradicen el sesgo de confirmación):

1. **El choque Frank ↔ Spurs NO fue global, fue quirúrgico (CB y FB).**  
   En el espacio ponderado por minutos de las 20 parejas posibles de la Premier League 2024/25, la distancia entre los centroides de Tottenham y Brentford es de **Euclidean Z = 1.674 (puesto #35/190)** y **PCA-2D = 0.928** (`cos Z = 0.651`). Dicho en lenguaje de campo: los Spurs no eran el polo opuesto absoluto del Brentford en ritmo colectivo. La fractura real apareció al bajar a nivel posicional: Frank encajaba en el delantero (`+0.254`) y mediocentros (`+0.208`), pero **chocaba frontalmente con los centrales (`-0.141`) y laterales (`-0.206`)**.

2. **El desplome ofensivo 2025/26 fue real y brutal a nivel de equipo — pero el modelo individual tiene límites honestos.**  
   En la cancha (FPL), el Tottenham de Thomas Frank cayó de **1.58 a 1.09 xG/PJ** y de **0.95 a 0.73 xA/PJ** (goles: **1.68 → 1.26**), mientras que el Brentford *sin Frank* sostuvo **1.59 xG/PJ**. Sin embargo, con rigor estadístico hay que señalar que la regresión predictiva Ridge *out-of-fold* obtuvo **`R² < 0`** y la caída individual de `BPS/90` entre plantillas no alcanzó significancia estadística clásica (`p = 0.316`). Es decir: el daño principal fue **sistémico y estructural en la generación colectiva de ocasiones**, no solo que cada jugador se volviera peor individualmente.

3. **Roberto De Zerbi no es el #1 de Europa para esta plantilla: es el #8/70.**  
   Si la hipótesis hubiera sido complaciente, De Zerbi habría salido líder indiscutido. El ranking de encaje posicional sobre los jugadores reales de 2024/25 coloca a **Bruno Génésio (Lille)**, **Luis Enrique (PSG)** y **Gian Piero Gasperini (Atalanta)** por delante. De Zerbi figura **#8** (fit global **`+0.150`**): muy por encima de Frank (**#33**, `+0.005`) y a un abismo de un extremo reactivo como José Bordalás / Getafe (**#69**, `-0.252`), pero con fricciones reales en laterales (`-0.078`) y extremos sin 1v1.

4. **La muestra 24/25 engañó con los jóvenes (y con las lesiones).**  
   **Lucas Bergvall** (1212 min) y **Mathys Tel** (911 min) aparecen en la mitad baja de *Talent Score* 24/25 (41.3% y 27.6%), pero eran apuestas jóvenes con contexto adverso y pocos minutos. Mientras tanto, **Micky van de Ven** — *vetado* por *dealbreaker* en el modelo de Frank (percentil de encaje **2.1%**) — terminó jugando **+2027 minutos más** en 25/26 tras recuperar salud física (y en FPL 24/25→25/26 su volumen de puntos globales pegó un salto drástico de **+72.7 pts** respecto a su año truncado por lesión). Un modelo serio **expone** esa tensión en vez de esconderla.

5. **En las primeras 10 jornadas de 2026/27, De Zerbi ya estabiliza la estructura defensiva y creativa — aunque el gol aún tarda en llegar.**  
   De 2024/25 (Postecoglou) → 2025/26 (Frank) → GW1–10 2026/27 (De Zerbi): la sangría defensiva se redujo de **1.71 → 1.50 → 1.10 GC/PJ**, la creación volvió a subir de **0.73 → 0.96 xA/PJ** y el ataque subió de **1.09 → 1.24 xG/PJ**. Aún falta muestra (10 partidos), pero la dirección táctica es coherente.

6. **El "Factor Lesiones" explica puntos, NO el desplome ofensivo ( con xG), y el motor k-NN se validó fuera de muestra ().**  
   En las 38 jornadas de 2025/26, la disponibilidad del núcleo 24/25 tuvo correlación nula con el xG generado (: ** vs.  xG/PJ** entre alta y baja disponibilidad), aunque sí costó casi medio punto por partido (, ). En paralelo, el colapso de Frank fue crítico en casa () y ante el Big 6 (, ), tendencia que De Zerbi ya revirtió en casa en 26/27 (, , ). Finalmente, más de 3 de cada 4 objetivos activos del motor k-NN 24/25 confirmaron su perfil en 25/26–26/27 ( De Zerbi ·  Frank).

---

## 2. Por qué Thomas Frank era un Mal Fit (La Autopsia)

### 2.1 La brecha geométrica en PCA/GMM: qué sí y qué no explica

Sobre los **1,701 jugadores de las 5 Grandes Ligas** (2024/25), el modelo de mezcla gaussiana (GMM) agrupa el universo en tres arquetipos principales:

- **Cluster 0 — Box Finisher / Penalty-Area Threat** (272 jugadores)
- **Cluster 1 — Associative Press-Resistant / De Zerbi Archetype** (582 jugadores)
- **Cluster 2 — Balanced Possession Contributor** (847 jugadores)

El Tottenham 24/25 aportó **5 jugadores clave** al *Cluster 1* (incluyendo **Pedro Porro, Destiny Udogie, Djed Spence, James Maddison y Wilson Odobert**). La distancia global ponderada entre Tottenham y Brentford fue **Euclidean Z = 1.674 (#35/190 pares PL)** y **PCA-2D = 0.928**. Esto desmonta la caricatura fácil: no eran dos galaxias distintas, sino dos plantillas que **solapaban en mediocampo y ataque** pero **divergían bruscamente en los perfiles de salida desde atrás**.

![Mapa Táctico PCA/GMM de las 5 Grandes Ligas 2024/25](figures/pca_gmm_tactical_map.png)

### 2.2 Autopsia predictiva (SHAP) y *Dealbreakers*

El modelo de explicación SHAP (`gold_predictive_shap`) confirma qué rasgos empujaron hacia arriba o hacia abajo el pronóstico de rendimiento bajo Thomas Frank: acciones de disparo/finalización (`npxg_per_90`, `sca_per_90`) y despejes (`clearances_per_90`) actuaron como amortiguadores positivos, mientras que la falta de volumen en despejes, duelos o definición penalizó a perfiles más asociativos.

![Autopsia SHAP de Thomas Frank](figures/lgbm_shap_frank_autopsy.png)

En el filtro de ***Dealbreakers*** (vetos duros por umbral de percentil en rasgos no negociables del sistema Frank), **3 futbolistas de la plantilla** activaron bandera roja directa:
- **Micky van de Ven (CB)** — percentil de fit **2.1%** (*veto por perfil aéreo/despejes muy alejado del molde Pinnock/Collins*).
- **Ben Davies (CB)** — percentil de fit **24.1%** (*alerta en métricas defensivas directas*).
- **Archie Gray (CM)** — percentil de fit **30.2%** (*alerta en participación progresiva y duelos en el salto a la élite*).

### 2.3 Validación real en FPL: el colapso de 2025/26

El contraste más contundente no viene de ningún algoritmo, sino del **marcador real de producción esperada (FPL)** antes, durante y después de Frank:

| Temporada | Equipo | Entrenador (era) | PJ | Pts/PJ | GF/PJ | GC/PJ | xG/PJ | xA/PJ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2022-2023 | Brentford | thomas_frank | 38 | 1.55 | 1.53 | 1.21 | 1.62 | 0.86 |
| 2022-2023 | Tottenham Hotspur | — | 38 | 1.58 | 1.84 | 1.66 | 1.44 | 0.85 |
| 2023-2024 | Brentford | thomas_frank | 38 | 1.03 | 1.47 | 1.71 | 1.57 | 1.04 |
| 2023-2024 | Tottenham Hotspur | — | 38 | 1.74 | 1.95 | 1.61 | 1.80 | 1.35 |
| 2024-2025 | Brentford | thomas_frank | 38 | 1.47 | 1.74 | 1.50 | 1.61 | 1.01 |
| 2024-2025 | Tottenham Hotspur | ange_postecoglou | 38 | 1.00 | 1.68 | 1.71 | 1.58 | 0.95 |
| 2025-2026 | Brentford | — | 38 | 1.39 | 1.45 | 1.37 | 1.59 | 0.95 |
| 2025-2026 | Tottenham Hotspur | thomas_frank | 38 | 1.08 | 1.26 | 1.50 | 1.09 | 0.73 |
| 2026-2027 | Brentford | — | 10 | 1.40 | 1.60 | 1.10 | 1.49 | 0.96 |
| 2026-2027 | Tottenham Hotspur | roberto_de_zerbi | 10 | 1.20 | 1.00 | 1.10 | 1.24 | 0.96 |

La lectura es inapelable: el Brentford **no se desplomó sin Frank** (de 1.61 a 1.59 xG/PJ). Quien se desplomó fue el Tottenham **con Frank** (1.58 → **1.09 xG/PJ**, una caída de **-0.49 xG por partido**, y **-0.22 xA/PJ**).

### 2.4 Casos de estudio individuales (y sus matices honestos)

| Jugador | Pos | Min 24/25 | Talento % | Frank Fit % | Flag | Veredicto | Δ Min 25/26 | Δ BPS/90 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pedro Porro | FB | 2610 | 92.2 | 89.2 | No | Intocable | +187 | +0.4 |
| Cristian Romero | CB | 1416 | 92.0 | 73.2 | No | Intocable | +453 | -0.9 |
| Son Heung-min | W_AM | 2110 | 87.9 | 62.6 | No | Intocable | -2106 | — |
| Dejan Kulusevski | W_AM | 2389 | 82.4 | 68.2 | No | Intocable | -2386 | — |
| Micky van de Ven | CB | 1015 | 61.5 | 2.1 | Sí | Activo Desperdiciado | +2027 | +0.4 |
| Ben Davies | CB | 1331 | 45.6 | 24.1 | Sí | Lastre Estructural | -1193 | +8.8 |
| Dominic Solanke | ST | 2201 | 43.2 | 43.2 | No | Lastre Estructural | -1202 | +0.3 |
| Lucas Bergvall | CM | 1212 | 41.3 | 62.0 | No | Soldado de Sistema | -245 | -0.8 |
| Mathys Tel | W_AM | 911 | 27.6 | 57.9 | No | Soldado de Sistema | +426 | +3.0 |
| Archie Gray | CM | 1751 | 2.1 | 30.2 | Sí | Lastre Estructural | -279 | +1.5 |

- **Son Heung-min y Dejan Kulusevski:** dos de los pilares de talento en 24/25 (percentiles **87.9%** y **82.4%**), pero prácticamente desaparecen de la rotación en 25/26 (**-2106** y **-2386 minutos** respectivamente).
- **Micky van de Ven:** la gran lección contra el dogmatismo estadístico. Aunque el molde de Frank lo penalizaba al percentil **2.1%**, su retorno físico le permitió sumar **+2027 minutos** y sostener su BPS/90 (`+0.4`). Su talento físico y velocidad de corrección siguieron siendo imprescindibles.
- **Lucas Bergvall y Mathys Tel:** perfiles jóvenes en plena adaptación en 24/25. Juzgarlos únicamente por su percentil de talento crudo de aquel año sería un error de scouting clásico.
- **Archie Gray:** el caso más crudo del dato (`2.1%` de talento y `30.2%` de fit en 24/25), reflejo de un futbolista de 18–19 años obligado a tapar huecos de emergencia fuera de su rol ideal.

![Cuadrantes 2D de Auditoría de Plantilla: Frank vs. De Zerbi](figures/squad_audit_quadrants_2d.png)

![Perfiles de Radar Táctico: Frank vs. De Zerbi](figures/tactical_radar_profiles.png)

---

## 3. Contrafactual: Qué jugadores le hubieran funcionado a Frank en Tottenham

Si la directiva hubiese decidido **sostener a Thomas Frank y adaptar la plantilla a él** (en lugar de despedirlo), el motor k-NN sobre las 5 Grandes Ligas 2024/25 identifica los perfiles exactos que cubrían sus carencias sin *dealbreakers*:

| Pos | Rank | Jugador | Club | Liga | Edad | Talento_Pct | Frank_Fit_Pct | Score_kNN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CB | 1 | Leo Skiri Østigård | Rennes | FRA-Ligue 1 | 24 | 85.9 | 95.0 | 91.4 |
| CB | 2 | Mickael Nade | Saint-Étienne | FRA-Ligue 1 | 25 | 84.4 | 98.9 | 89.2 |
| CB | 3 | Mohamed Abdelmoneim | Nice | FRA-Ligue 1 | 25 | 91.5 | 83.8 | 85.9 |
| CM | 1 | José Luis García Vayá | Valencia | ESP-La Liga | 25 | 92.4 | 97.9 | 88.7 |
| CM | 2 | Dani Ceballos | Real Madrid | ESP-La Liga | 27 | 98.6 | 93.6 | 84.4 |
| CM | 3 | Youri Tielemans | Aston Villa | ENG-Premier League | 27 | 86.0 | 91.2 | 83.7 |
| FB | 1 | Marcos Llorente | Atlético Madrid | ESP-La Liga | 29 | 79.2 | 72.0 | 82.6 |
| FB | 2 | Przemysław Frankowski | Lens | FRA-Ligue 1 | 29 | 95.8 | 81.9 | 81.6 |
| FB | 3 | Alessio Zerbin | Venezia | ITA-Serie A | 25 | 79.8 | 91.9 | 81.4 |
| ST | 1 | Alexander Sørloth | Atlético Madrid | ESP-La Liga | 28 | 90.9 | 100.0 | 87.5 |
| ST | 2 | Gonçalo Ramos | Paris S-G | FRA-Ligue 1 | 23 | 97.7 | 98.9 | 80.7 |
| ST | 3 | Serhou Guirassy | Dortmund | GER-Bundesliga | 28 | 83.0 | 89.8 | 79.5 |
| W_AM | 1 | Chidera Ejuke | Sevilla | ESP-La Liga | 26 | 81.6 | 90.2 | 88.6 |
| W_AM | 2 | Yankuba Minteh | Brighton | ENG-Premier League | 20 | 75.1 | 95.6 | 87.6 |
| W_AM | 3 | Jann-Fiete Arp | Holstein Kiel | GER-Bundesliga | 24 | 87.7 | 79.1 | 86.9 |

**¿Qué carencias tácticas resolvía este contrafactual?**
- **Centrales (`CB`):** perfiles dominantes en juego aéreo, duelos y despejes de área (como **Leo Skiri Østigård** o **Mickael Nade**), diseñados para proteger el bloque medio-bajo y el balón parado donde van de Ven y Davies quedaban expuestos según el molde Brentford.
- **Laterales (`FB`):** carrileros de recorrido físico, disciplina en retorno y centros de alto volumen (**Marcos Llorente**, **Przemysław Frankowski**), menos dependientes de la recepción interior que Udogie o Porro.
- **Mediocentros (`CM`):** distribuidores con pase vertical y lectura de segundas jugadas (**José Luis García Vayá**, **Dani Ceballos**, **Youri Tielemans**) para aliviar la falta de progresión estructurada.
- **Delantero (`ST`):** un nueve de referencia aérea y fijación de centrales (**Alexander Sørloth**, **Gonçalo Ramos**, **Serhou Guirassy**) capaz de convertir transiciones directas en remates de alto valor.
- **Extremos/Mediapuntas (`W_AM`):** amenaza vertical al espacio y desborde rápido (**Chidera Ejuke**, **Yankuba Minteh**).

---

## 4. Los Entrenadores que SÍ encajaban con la plantilla 24/25 (Suggested Manager Analysis)

Invertimos la pregunta: **en lugar de cambiar a 10 jugadores para encajar en un entrenador, ¿qué entrenadores europeos encajaban mejor con la plantilla real que ya tenía el Tottenham en 2024/25?**

La siguiente tabla muestra el **Top 10 de 70 sistemas europeos** con cobertura completa en las 5 líneas (`CB`, `FB`, `CM`, `W_AM`, `ST`), contrastados frente a **Thomas Frank (Brentford)** y el extremo reactivo **José Bordalás (Getafe)**:

| Rank | Entrenador | Club 24/25 | Liga | Fit Global | CB | FB | CM | W_AM | ST | Costo Trans. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Sebastian Hoeneß | Stuttgart | GER-Bundesliga | +0.172 | +0.096 | +0.199 | +0.082 | +0.106 | +0.158 | 0.08 |
| 2 | Vincenzo Italiano | Bologna | ITA-Serie A | +0.106 | +0.062 | +0.154 | +0.137 | -0.018 | -0.044 | 0.05 |
| 3 | Antonio Conte | Napoli | ITA-Serie A | +0.164 | +0.024 | +0.199 | +0.186 | +0.120 | -0.058 | 0.14 |
| 4 | Marco Baroni | Lazio | ITA-Serie A | +0.165 | +0.030 | +0.268 | +0.101 | +0.018 | +0.057 | 0.15 |
| 5 | Míchel | Girona | ESP-La Liga | +0.159 | +0.157 | +0.172 | +0.190 | +0.184 | -0.239 | 0.16 |
| 6 | Big-5 Club System | Valencia | ESP-La Liga | +0.091 | +0.127 | +0.105 | +0.171 | +0.003 | +0.355 | 0.11 |
| 7 | Xabi Alonso | Leverkusen | GER-Bundesliga | +0.126 | +0.013 | -0.004 | +0.005 | +0.157 | +0.069 | 0.15 |
| 8 | Roberto De Zerbi | Marseille | FRA-Ligue 1 | +0.150 | -0.017 | -0.078 | -0.002 | +0.141 | +0.681 | 0.18 |
| 9 | Luis Enrique | Paris S-G | FRA-Ligue 1 | +0.184 | +0.117 | +0.214 | -0.171 | +0.182 | -0.116 | 0.21 |
| 10 | Gian Piero Gasperini | Atalanta | ITA-Serie A | +0.181 | +0.080 | +0.198 | -0.173 | +0.193 | -0.029 | 0.21 |
| 33 | Thomas Frank | Brentford | ENG-Premier League | +0.005 | -0.141 | -0.206 | +0.208 | +0.101 | +0.254 | 0.30 |
| 69 | José Bordalás | Getafe | ESP-La Liga | -0.252 | -0.098 | -0.190 | -0.294 | -0.220 | -0.276 | 0.52 |

![Comparativa de Entrenadores Sugeridos vs. Frank, De Zerbi y Bordalás](figures/suggested_managers_table.png)

### ¿Qué lectura deja el caso Roberto De Zerbi (#8)?

1. **No era el #1 teórico, pero sí un salto de compatibilidad brutal respecto a Frank.**  
   De Zerbi mejora el fit global en **`+0.145`** puntos de coseno respecto a Frank y elimina el agujero negro en `CB` (`-0.141` → `-0.017`) y `FB` (`-0.206` → `-0.078`).
2. **Su perfil exige extremos con 1v1 real y un pivote de salida impecable.**  
   Como muestra la curva *rolling 5-match* y el estimador ***Empirical Bayes*** sobre las primeras 10 jornadas de 2026/27, el proceso de adaptación ya está en marcha: la defensa se comprimió de **`1.71` → `1.10` GC/PJ**, la creación volvió de **`0.73` → `0.96` xA/PJ** y el volumen ofensivo repuntó de **`1.09` → `1.24` xG/PJ**.

### Rendimiento real inicial bajo De Zerbi (GW1–10, 2026/27 — *Empirical Bayes Shrinkage*)

Para evitar sobre-reaccionar a muestras diminutas (ej. jugadores con menos de 100 minutos), el estimador *Empirical Bayes* encoge cada `BPS/90` y `xGI/90` hacia la media posicional según sus minutos jugados:

| Jugador | Pos | PJ | Min | BPS/90 Crudo | BPS/90 EB | xGI/90 EB | Def/90 EB | Muestra Peq. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| James Maddison | MID | 6 | 193 | 35.0 | 22.1 | 0.20 | 10.1 | Sí |
| Mohammed Kudus | MID | 9 | 534 | 24.8 | 21.1 | 0.33 | 8.8 | Sí |
| Luca Williams-Barnett | MID | 2 | 9 | 140.0 | 20.9 | 0.65 | 8.9 | Sí |
| Dejan Kulusevski | MID | 4 | 42 | 51.4 | 19.8 | 0.26 | 10.1 | Sí |
| Sávio Moreira de Oliveira | MID | 4 | 330 | 22.9 | 19.4 | 0.35 | 7.0 | Sí |
| Mateus Fernandes | MID | 10 | 513 | 21.1 | 19.1 | 0.25 | 10.3 | Sí |
| Conor Gallagher | MID | 8 | 316 | 21.4 | 18.7 | 0.38 | 10.8 | Sí |
| Mathys Tel | MID | 8 | 477 | 20.0 | 18.5 | 0.24 | 7.4 | Sí |
| Dominic Solanke-Mitchell | FWD | 10 | 487 | 16.8 | 17.8 | 0.40 | 6.4 | Sí |
| Andrew Robertson | DEF | 9 | 664 | 20.1 | 17.7 | 0.17 | 5.3 | No |
| Sandro Tonali | MID | 10 | 877 | 18.0 | 17.6 | 0.20 | 9.3 | No |
| Richarlison de Andrade | FWD | 1 | 67 | 8.1 | 17.4 | 0.34 | 5.9 | Sí |

![Curvas Rolling y Shrinkage Empirical Bayes bajo De Zerbi](figures/rolling_adaptation_and_shrinkage.png)

---

## 5. Upgrades Reales: Qué jugadores hubieran mejorado al equipo

Aplicando el filtro de **Roberto De Zerbi** sobre la plantilla base 2024/25 (4 banderas de veto duro en el plantel), el diagnóstico separa **el núcleo intocable**, los **activos mal ubicados** y las **piezas reemplazables**:

| Jugador | Pos | Min 24/25 | Talento % | DZ Fit % | Flag | Veredicto De Zerbi | Motivo del Veto / Fricción |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pedro Porro | FB | 2610 | 92.2 | 85.8 | No | Intocable | — |
| Cristian Romero | CB | 1416 | 92.0 | 87.3 | No | Intocable | — |
| Destiny Udogie | FB | 1924 | 89.8 | 94.6 | No | Intocable | — |
| Son Heung-min | W_AM | 2110 | 87.9 | 84.5 | Sí | Activo Desperdiciado | take_on_success_pct: Sin capacidad para fijar y superar rivales en 1v1 |
| Dejan Kulusevski | W_AM | 2389 | 82.4 | 86.6 | Sí | Activo Desperdiciado | take_on_success_pct: Sin capacidad para fijar y superar rivales en 1v1 |
| Djed Spence | FB | 1792 | 80.4 | 87.0 | No | Intocable | — |
| Rodrigo Bentancur | CM | 1645 | 67.5 | 70.8 | No | Intocable | — |
| Micky van de Ven | CB | 1015 | 61.5 | 74.8 | No | Intocable | — |
| Brennan Johnson | W_AM | 2177 | 55.0 | 45.0 | No | Activo Desperdiciado | — |
| Ben Davies | CB | 1331 | 45.6 | 62.1 | No | Soldado de Sistema | — |
| Kevin Danso | CB | 842 | 45.1 | 43.0 | No | Lastre Estructural | — |
| Dominic Solanke | ST | 2201 | 43.2 | 63.6 | No | Soldado de Sistema | — |
| Lucas Bergvall | CM | 1212 | 41.3 | 41.3 | No | Lastre Estructural | — |
| James Maddison | W_AM | 1809 | 38.1 | 60.5 | No | Soldado de Sistema | — |
| Radu Drăgușin | CB | 1252 | 37.4 | 45.4 | No | Lastre Estructural | — |
| Pape Matar Sarr | CM | 1913 | 35.6 | 45.8 | No | Lastre Estructural | — |
| Mathys Tel | W_AM | 911 | 27.6 | 18.2 | Sí | Lastre Estructural | take_on_success_pct: Sin capacidad para fijar y superar rivales en 1v1 |
| Wilson Odobert | W_AM | 850 | 21.5 | 60.3 | No | Soldado de Sistema | — |
| Yves Bissouma | CM | 1408 | 21.4 | 31.8 | No | Lastre Estructural | — |
| Archie Gray | CM | 1751 | 2.1 | 2.1 | Sí | Lastre Estructural | passes_into_final_third_per_90: Nula participación en la gestación posicional |

> **Advertencia de lectura (contexto antes que dogma):**  
> Los vetos de `take_on_success_pct` sobre **Son Heung-min** y **Dejan Kulusevski** reflejan que no son regateadores puros de banda en aislado, no que carezcan de impacto élite. Por su parte, **Lucas Bergvall** y **Mathys Tel** deben evaluarse con paciencia de desarrollo juvenil, nunca como descartes definitivos basados únicamente en 24/25.

### Fichajes k-NN que elevan el techo bajo De Zerbi sin destruir el ADN joven

| Pos | Rank | Jugador | Club | Liga | Edad | Talento_Pct | DZ_Fit_Pct | Score_kNN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CB | 1 | Lilian Brassier | Rennes | FRA-Ligue 1 | 24 | 98.4 | 95.0 | 106.7 |
| CB | 2 | Arthur Theate | Eint Frankfurt | GER-Bundesliga | 24 | 76.9 | 95.5 | 104.2 |
| CB | 3 | Facundo Medina | Lens | FRA-Ligue 1 | 25 | 85.7 | 95.2 | 101.7 |
| CM | 1 | Mattéo Guendouzi | Lazio | ITA-Serie A | 25 | 100.0 | 100.0 | 93.0 |
| CM | 2 | Adrian Bernabe | Parma | ITA-Serie A | 23 | 92.2 | 94.5 | 92.2 |
| CM | 3 | Fabián Ruiz Peña | Paris S-G | FRA-Ligue 1 | 28 | 97.4 | 96.0 | 88.9 |
| FB | 1 | Yan Couto | Dortmund | GER-Bundesliga | 22 | 96.7 | 98.2 | 107.6 |
| FB | 2 | Alphonso Davies | Bayern Munich | GER-Bundesliga | 23 | 97.3 | 97.3 | 99.2 |
| FB | 3 | Achraf Hakimi | Paris S-G | FRA-Ligue 1 | 25 | 97.6 | 98.5 | 98.4 |
| ST | 1 | Mika Biereth | Monaco | FRA-Ligue 1 | 21 | 96.6 | 97.7 | 85.8 |
| ST | 2 | Mateo Retegui | Atalanta | ITA-Serie A | 25 | 78.4 | 96.6 | 84.5 |
| ST | 3 | Yoane Wissa | Brentford | ENG-Premier League | 27 | 81.8 | 86.4 | 81.2 |
| W_AM | 1 | Luis Díaz | Liverpool | ENG-Premier League | 27 | 96.7 | 95.2 | 92.5 |
| W_AM | 2 | Lamine Yamal | Barcelona | ESP-La Liga | 17 | 93.3 | 98.5 | 91.6 |
| W_AM | 3 | Rafael Leão | Milan | ITA-Serie A | 25 | 96.0 | 94.6 | 91.0 |

La lógica de esta lista es coherente de principio a fin: **centrales zurdos/agresivos con primer pase (`CB`: Lilian Brassier, Arthur Theate, Facundo Medina)**, **laterales de alta asociación y ruptura (`FB`: Yan Couto, Alphonso Davies, Achraf Hakimi)**, **mediocentros resistentes a la presión (`CM`: Mattéo Guendouzi, Adrian Bernabé, Fabián Ruiz)** y **extremos que fijan y ganan el 1v1 (`W_AM`: Luis Díaz, Lamine Yamal, Rafael Leão)**.

---

## 6. Evaluación de los Fichajes Nuevos (Olas 2025/26 y 2026/27) sobre el molde 2024/25

Finalmente, sometemos las incorporaciones reales del Tottenham de ambas ventanas (**Ola 2025/26 — Era Frank** y **Ola 2026/27 — Era De Zerbi**) a la misma vara de medir: Los números de perfil táctico corresponden a la temporada base **2024/25** en sus clubes europeos anteriores (FBref, 267 columnas), contrastados contra sus minutos reales en **2025/26 (Era Frank)** y **2026/27 GW1–10 (Era De Zerbi, FPL con suavizado *Empirical Bayes*)**.

| Ola | Jugador | Club 24/25 | Pos | Talento % | Frank Fit % | DZ Fit % | Veto DZ | Min 25/26 | BPS 25/26 | Min 26/27 | EB BPS 26/27 | Veredicto |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2025/26 (Era Frank) | Mohammed Kudus | West Ham | W_AM | 73.9 | 56.9 | 75.7 | No | 1535 | 15.1 | 534 | 21.1 | Potencia el Núcleo (Fit Élite) |
| 2025/26 (Era Frank) | Conor Gallagher | Atlético Madrid | CM | 15.2 | 20.2 | 16.2 | Sí | 1183 | 16.1 | 316 | 18.7 | Fricción Táctica / Veto De Zerbi |
| 2025/26 (Era Frank) | João Palhinha | Bayern Munich | CM | 26.6 | 83.6 | 33.2 | No | 2192 | 21.3 | 0 | — | Fricción Táctica / Veto De Zerbi |
| 2025/26 (Era Frank) | Xavi Simons | RB Leipzig | CM | 64.6 | 7.8 | 67.0 | Sí | 1747 | 17.8 | 0 | — | Fricción Táctica / Veto De Zerbi |
| 2025/26 (Era Frank) | Randal Kolo Muani | Juventus | W_AM | 62.8 | 10.7 | 49.8 | No | 1655 | 8.2 | 0 | — | Encaje Intermedio / Rol Complementario |
| 2026/27 (Era De Zerbi) | Jan Paul van Hecke | Brighton | CB | 95.8 | 37.7 | 97.6 | No | 0 | — | 900 | 17.0 | Potencia el Núcleo (Fit Élite) |
| 2026/27 (Era De Zerbi) | Sandro Tonali | Newcastle Utd | CM | 46.3 | 57.2 | 42.8 | No | 0 | — | 877 | 17.6 | Fricción Táctica / Veto De Zerbi |
| 2026/27 (Era De Zerbi) | Andrew Robertson | Liverpool | FB | 91.9 | 37.4 | 94.0 | No | 0 | — | 664 | 17.7 | Potencia el Núcleo (Fit Élite) |
| 2026/27 (Era De Zerbi) | Omar Marmoush | Eint Frankfurt | W_AM | 100.0 | 42.0 | 88.5 | No | 0 | — | 653 | 16.6 | Potencia el Núcleo (Fit Élite) |
| 2026/27 (Era De Zerbi) | Mateus Fernandes | Southampton | CM | 64.8 | 89.8 | 63.2 | Sí | 0 | — | 513 | 19.1 | Fricción Táctica / Veto De Zerbi |
| 2026/27 (Era De Zerbi) | Sávio (Savinho) | Manchester City | W_AM | 97.9 | 78.2 | 99.6 | No | 0 | — | 330 | 19.4 | Potencia el Núcleo (Fit Élite) |
| 2026/27 (Era De Zerbi) | Marcos Senesi | Bournemouth | FB | 45.2 | 67.5 | 92.8 | No | 0 | — | 178 | 14.3 | Potencia el Núcleo (Fit Élite) |
| 2026/27 (Era De Zerbi) | Tosin Adarabioyo | Chelsea | CB | 71.6 | 40.3 | 43.5 | No | 0 | — | 75 | 15.4 | Fricción Táctica / Veto De Zerbi |
| 2026/27 (Era De Zerbi) | Mykhailo Mudryk | — | — | — | — | — | <NA> | 0 | — | 16 | 17.1 | Sin Datos Big-5 24/25 (< 600m o fuera Big-5) |
| 2026/27 (Era De Zerbi) | Luca Williams-Barnett | — | — | — | — | — | <NA> | 0 | — | 9 | 20.9 | Sin Datos Big-5 24/25 (< 600m o fuera Big-5) |

### Lecturas clave de las ventanas 2025/26 y 2026/27

- **Xavi Simons (Ola 25/26):** fichaje estrella de 1,747 min en 25/26 (`17.8` BPS/90, `0.36` xGI/90) con perfil creativo élite en 24/25; baja en GW1–10 de 26/27 (`0` min), pero pieza natural para el eje interior de De Zerbi.
- **João Palhinha (Ola 25/26):** el fichaje más puro de la era Frank (`2,192` min, `21.3` BPS/90 en 25/26) — perfil destructor/duelista que rindió bien en su año pero no encaja en un doble pivote posicional de salida corta.
- **Randal Kolo Muani (Ola 25/26):** `1,655` min en 25/26 pero rendimiento discreto en FPL (`8.2` BPS/90, `0.20` xGI/90), reflejando la desconexión ofensiva del sistema Frank.
- **Mohammed Kudus (Ola 25/26 → 26/27):** salto inmediato al cambiar de entrenador: pasó de `15.1` BPS/90 (`0.25` xGI/90) con Frank a **`21.1` EB BPS/90 (`0.33` EB xGI/90)** con De Zerbi.
- **Jan Paul van Hecke (Ola 26/27):** encaja como anillo al dedo en el molde de salida limpia de De Zerbi (`95.8%` Talento, **`97.6%` De Zerbi Fit**, `900/900` min en 26/27).
- **Sandro Tonali (Ola 26/27):** ofrece volumen y fiabilidad física (`877` min, `17.6` EB BPS/90), aunque su perfil 24/25 muestra fricción estilística bajo los pesos posicionales de De Zerbi (`42.8%`).
- **Mateus Fernandes (Ola 26/27):** gran hallazgo contraintuitivo: perfil vertical con `89.8%` Frank Fit y veto De Zerbi en 24/25, pero rindiendo a alto nivel en 26/27 (`19.1` EB BPS/90 y `10.3` Def/90).

La conclusión estratégica que atraviesa todo el informe es tan incómoda como útil: **ni el talento individual ni el prestigio del entrenador bastan por sí solos**. El éxito depende de que las líneas posicionales críticas (`CB`, `FB`, `CM` y extremos 1v1) coincidan con el ADN del sistema — exactamente la brecha que hundió a Thomas Frank en 2025/26 y el examen que Roberto De Zerbi está empezando a resolver en 2026/27.

---

## 7. Consistencia Individual (BPS/IQR) y Splits Contextuales (25/26 vs. 26/27)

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

## 8. Aislamiento del "Factor Lesiones" (2025/26): Táctica vs. Enfermería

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

## 9. Validación Out-of-Sample del Scouting k-NN en Europa (25/26–26/27)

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

## 10. Operación Semanal: Tracker Vivo de la Era De Zerbi

Después de cada jornada de Premier League, ejecuta el pipeline incremental para re-ingerir datos FPL, actualizar las tablas Gold de Fase 6 y regenerar este addendum y sus figuras:

```bash
# Desde /home/juan-pablo/.gemini/antigravity/scratch/spurs-tactical-audit
.venv/bin/spurs-audit update-dezerbi

# Regenerar figuras y addendum de Fase 6
.venv/bin/python -m src.reporting.evolution_addendum
```

> **Nota metodológica:** La muestra de Roberto De Zerbi (`n = 10 PJ`, especialmente `n = 2` frente al Big 6) es temprana y debe interpretarse como señal direccional hasta completar una vuelta entera (`n ≥ 19`).

---

_Reporte Maestro Unificado (Fases 1–6) compilado desde  · 9 figuras verificadas en ._
