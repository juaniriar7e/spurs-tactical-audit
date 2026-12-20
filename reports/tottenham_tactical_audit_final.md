# Auditoría Táctica del Tottenham Hotspur: Por qué el Proyecto Thomas Frank Colapsó (y Qué Dicen Realmente los Datos sobre Roberto De Zerbi)

> **Investigación basada en datos · Arquitectura Medallion (Bronze/Silver/Gold en DuckDB)**  
> **Universo:** 1,701 jugadores de las 5 Grandes Ligas (FBref 2024/25, ≥ 450 min) · 190 pares de clubes Premier League · Datos reales FPL 2022/23–2026/27 (GW1–10 en 26/27) · 70 sistemas europeos evaluados.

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

_Reporte compilado automáticamente desde `data/gold/tactical_audit.duckdb` mediante `src/reporting/final_article.py`._
